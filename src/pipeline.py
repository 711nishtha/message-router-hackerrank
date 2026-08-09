"""End-to-end orchestration: dataset -> media -> rules -> routing -> output.csv."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google.genai import types

from .bundle import UserBundle, build_user_bundle
from .config import (
    ADJUDICATION_DAILY_CAP,
    ADJUDICATOR_MODEL,
    CACHE_DIR,
    OUTPUT_CSV,
    PRIMARY_MODEL,
)
from .dataset import Dataset
from .media import assert_transcripts_present, load_cache, run_media_pass
from .normalize import NormalizationReport, check_register, normalize_all, write_output
from .prompts import build_system_prompt
from .quota import QuotaManager, call_with_retry
from .router import (
    RoutedMessage,
    adjudicate,
    apply_reputation_ceiling,
    load_routing_cache,
    make_client,
    route_user,
    save_routing_cache,
)

RUNS_DIR = CACHE_DIR.parent / "runs"


@dataclass
class RunOptions:
    limit: int | None = None
    only: list[str] = field(default_factory=list)
    users: list[str] = field(default_factory=list)
    no_cache: bool = False
    dry_run: bool = False
    refresh_media: bool = False
    skip_adjudication: bool = False
    output_path: Path = OUTPUT_CSV


def select_messages(ds: Dataset, opts: RunOptions) -> list[dict[str, str]]:
    rows = list(ds.messages)
    if opts.only:
        wanted = set(opts.only)
        rows = [m for m in rows if m["message_id"] in wanted]
    if opts.users:
        wanted = set(opts.users)
        rows = [m for m in rows if m["user_id"] in wanted]
    if opts.limit is not None:
        rows = rows[: opts.limit]
    return rows


def group_by_user(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    out: dict[str, list[dict[str, str]]] = {}
    for m in rows:
        out.setdefault(m["user_id"], []).append(m)
    for msgs in out.values():
        msgs.sort(key=lambda r: (r.get("created_at", ""), r.get("message_id", "")))
    return dict(sorted(out.items()))


def make_reason_fixer(client, quota: QuotaManager, enabled: bool = True):
    """A targeted single-reason re-ask that names the exact contradiction."""
    if not enabled:
        return None

    def fixer(routed: RoutedMessage, complaint: str) -> str | None:
        prompt = (
            "You wrote a one-sentence reason explaining a WhatsApp routing decision, "
            "but it is not valid.\n\n"
            f"Decision: {routed.action} / {routed.message_type}\n"
            f"Your reason: {routed.reason}\n"
            f"Problem: {complaint}\n\n"
            f"Signals that are TRUE for this row: "
            f"{sorted(k for k, v in (routed.signals or {}).items() if v is True)}\n\n"
            "Rewrite the reason. One sentence, 10-20 words, declarative, third person, "
            "describing the signal rather than the message content, no quotes, ending "
            "with a period. Cite only signals that are true. Reply with the sentence alone."
        )

        def invoke(model: str) -> Any:
            return client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0),
            )

        try:
            response, _ = call_with_retry(
                invoke, quota, PRIMARY_MODEL, label=f"reason-fix:{routed.message_id}"
            )
        except Exception:  # noqa: BLE001
            return None
        candidate = (response.text or "").strip().strip('"').split("\n")[0].strip()
        return candidate or None

    return fixer


def run(ds: Dataset, opts: RunOptions, verbose: bool = True) -> tuple[NormalizationReport, list[RoutedMessage]]:
    rows = select_messages(ds, opts)
    by_user = group_by_user(rows)
    quota = QuotaManager()

    if verbose:
        print(f"\nrouting {len(rows)} message(s) across {len(by_user)} user(s)")

    # ---------------------------------------------------------------- media
    needed_media = sorted({m["media_id"] for m in rows if m.get("media_id")}
                          | {s["media_id"] for s in ds.samples if s.get("media_id")})
    if opts.dry_run:
        cache_now = load_cache()
        missing = [m for m in needed_media if m not in cache_now]
        media_cache = cache_now
        if verbose and missing:
            print(f"  [dry-run] media not yet cached: {len(missing)} -> {missing}")
    else:
        media_cache = run_media_pass(ds, quota, needed_media, refresh=opts.refresh_media)
        assert_transcripts_present(ds, media_cache)

    # -------------------------------------------------------------- bundles
    bundles: list[UserBundle] = [
        build_user_bundle(ds, user_id, msgs, media_cache) for user_id, msgs in by_user.items()
    ]
    bundles_by_user = {b.user_id: b for b in bundles}
    system_prompt = build_system_prompt(ds, media_cache)

    routing_cache = {} if opts.no_cache else load_routing_cache()
    uncached = sum(
        1 for b in bundles
        if _needs_call(system_prompt, b, routing_cache, opts)
    )

    approx_tokens = (len(system_prompt) + sum(len(b.text) for b in bundles)) // 4
    if verbose:
        print(f"  system prompt ~{len(system_prompt)//4} tokens; "
              f"total prompt volume ~{approx_tokens} tokens")

    # ------------------------------------------------------------ pre-flight
    projection = {PRIMARY_MODEL: uncached}
    if not opts.skip_adjudication:
        projection[ADJUDICATOR_MODEL] = min(ADJUDICATION_DAILY_CAP, len(rows))
    if opts.dry_run:
        print("\n[dry-run] no API calls will be made.")
        print(quota.projection_report(projection))
        _dump_dry_run(system_prompt, bundles)
        return NormalizationReport(), []
    quota.preflight(projection)

    # --------------------------------------------------------------- routing
    client = make_client()
    routed: list[RoutedMessage] = []
    for i, bundle in enumerate(bundles, 1):
        if verbose:
            print(f"  [{i}/{len(bundles)}] {bundle.user_id} ({len(bundle.contexts)} msg)", end=" ", flush=True)
        results, made_call = route_user(
            client, quota, system_prompt, bundle, routing_cache,
            use_cache=not opts.no_cache,
        )
        routed.extend(results)
        if verbose:
            print("api" if made_call else "cached")
        if made_call and not opts.no_cache:
            save_routing_cache(routing_cache)

    # The reputation ceiling is an INVARIANT, not a stage: a widely reported
    # sender whose message carries no risk signal may never reach notify. Apply
    # it before adjudication so the adjudicator sees a capped starting point,
    # and again afterwards because the adjudicator is otherwise free to raise
    # an action straight back through the ceiling. Re-applying is idempotent.
    routed = apply_reputation_ceiling(routed, verbose=verbose)

    # ---------------------------------------------------------- adjudication
    if not opts.skip_adjudication:
        routed = adjudicate(client, quota, routed, bundles_by_user, verbose=verbose)
        routed = apply_reputation_ceiling(routed, verbose=verbose)

    # ----------------------------------------------------------- normalising
    fixer = make_reason_fixer(client, quota)
    report = normalize_all(ds, routed, reason_fixer=fixer)

    if len(rows) == len(ds.messages):
        write_output(ds, report, opts.output_path)
        if verbose:
            print(f"\nwrote {opts.output_path} ({len(report.rows)} rows)")
    elif verbose:
        print(f"\npartial run ({len(rows)} rows) -- output.csv not written")

    _write_run_artifacts(routed, report)
    return report, routed


def _needs_call(system_prompt: str, bundle: UserBundle, cache: dict[str, Any], opts: RunOptions) -> bool:
    from .router import _cache_key

    if opts.no_cache:
        return True
    return _cache_key(system_prompt, bundle.text, PRIMARY_MODEL) not in cache


def _dump_dry_run(system_prompt: str, bundles: list[UserBundle]) -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / "dry_run_system_prompt.txt").write_text(system_prompt, encoding="utf-8")
    combined = "\n\n".join(f"{'=' * 78}\n{b.user_id}\n{'=' * 78}\n{b.text}" for b in bundles)
    (RUNS_DIR / "dry_run_user_prompts.txt").write_text(combined, encoding="utf-8")
    print(f"  rendered prompts -> {RUNS_DIR / 'dry_run_system_prompt.txt'}")
    print(f"                      {RUNS_DIR / 'dry_run_user_prompts.txt'}")


def _write_run_artifacts(routed: list[RoutedMessage], report: NormalizationReport) -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / "decisions.json").write_text(
        json.dumps([r.to_dict() for r in routed], indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    lines = [
        "REGISTER FIXES", *report.register_fixes, "",
        "CONFIDENCE CLAMPS", *report.confidence_clamps, "",
        "EVIDENCE DROPPED", *report.evidence_dropped, "",
        "SEMANTIC RE-ASKS", *report.consistency_reasks,
    ]
    (RUNS_DIR / "normalization_report.txt").write_text("\n".join(lines), encoding="utf-8")


def print_summary(report: NormalizationReport, routed: list[RoutedMessage]) -> None:
    print("\n" + "=" * 72)
    print("RUN SUMMARY")
    print("=" * 72)
    actions = Counter(r["action"] for r in report.rows)
    types = Counter(r["message_type"] for r in report.rows)
    print(f"  action distribution : {dict(actions.most_common())}")
    print(f"  type distribution   : {dict(types.most_common())}")
    print(report.summary())

    overrides = [r for r in routed if r.source == "rule_override"]
    print(f"\n  rule overrides: {len(overrides)}")
    for rule, n in Counter(r.override_rule for r in overrides).most_common():
        print(f"    {rule}: {n}")

    adjudicated = [r for r in routed if r.adjudicated]
    print(f"\n  adjudicated rows: {len(adjudicated)}")
    for r in adjudicated:
        print(f"    {r.message_id}: -> {r.action}/{r.message_type} | {r.adjudicator_note[:90]}")

    lowest = sorted(report.rows, key=lambda r: float(r["confidence"]))[:10]
    print("\n  10 lowest-confidence rows:")
    for row in lowest:
        print(f"    {row['message_id']} {row['confidence']} {row['action']}/{row['message_type']}"
              f" ev={row['evidence_message_ids']}")
        print(f"       {row['reason']}")
    print("=" * 72)
