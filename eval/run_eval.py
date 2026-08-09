#!/usr/bin/env python3
"""Score the router against the 30 solved samples, through the same pipeline.

    python eval/run_eval.py                          # leave-one-batch-out (honest)
    python eval/run_eval.py --keep-fewshot           # leaky upper bound, for contrast
    python eval/run_eval.py --no-cache               # ignore the eval cache

Leakage control
---------------
Samples are routed in per-user batches, and for each batch every sample
belonging to that user is removed from the few-shot block. That is strictly
harder than leave-one-out (a user with three samples loses all three), and it
costs ~12 calls instead of 30.

The reported exact-reason-match rate is deliberately not the headline number.
The sample set covers family / school / work / business-order scenarios; the
real 110 rows go well past that, so original reasons on out-of-coverage content
are correct behaviour rather than a miss.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bundle import build_user_bundle  # noqa: E402
from src.config import ACTIONS, CACHE_DIR, PRIMARY_MODEL  # noqa: E402
from src.dataset import Dataset  # noqa: E402
from src.media import load_cache  # noqa: E402
from src.normalize import check_semantics, normalize_all  # noqa: E402
from src.prompts import build_system_prompt  # noqa: E402
from src.quota import QuotaManager  # noqa: E402
from src.router import (  # noqa: E402
    apply_reputation_ceiling,
    load_routing_cache,
    make_client,
    route_user,
    save_routing_cache,
)

EVAL_CACHE = CACHE_DIR / "eval_cache.json"


def group_samples(ds: Dataset) -> dict[str, list[dict[str, str]]]:
    out: dict[str, list[dict[str, str]]] = defaultdict(list)
    for s in ds.samples:
        out[s["user_id"]].append(s)
    return dict(sorted(out.items()))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--keep-fewshot", action="store_true",
                   help="do NOT exclude the batch under test from few-shot (leaky)")
    p.add_argument("--no-cache", action="store_true")
    args = p.parse_args(argv)

    ds = Dataset()
    media_cache = load_cache()
    quota = QuotaManager()
    batches = group_samples(ds)
    truth = {s["message_id"]: s for s in ds.samples}

    print(f"scoring {len(ds.samples)} solved samples across {len(batches)} user batches")
    print(f"leakage control: {'OFF (leaky upper bound)' if args.keep_fewshot else 'leave-one-batch-out'}")

    cache = {} if args.no_cache else load_routing_cache(EVAL_CACHE)
    needed = 0
    for user_id, rows in batches.items():
        exclude = set() if args.keep_fewshot else {r["message_id"] for r in rows}
        sp = build_system_prompt(ds, media_cache, exclude)
        bundle = build_user_bundle(ds, user_id, rows, media_cache)
        from src.router import _cache_key
        if _cache_key(sp, bundle.text, PRIMARY_MODEL) not in cache:
            needed += 1
    quota.preflight({PRIMARY_MODEL: needed})

    client = make_client()
    routed = []
    for i, (user_id, rows) in enumerate(batches.items(), 1):
        exclude = set() if args.keep_fewshot else {r["message_id"] for r in rows}
        system_prompt = build_system_prompt(ds, media_cache, exclude)
        bundle = build_user_bundle(ds, user_id, rows, media_cache)
        print(f"  [{i}/{len(batches)}] {user_id} ({len(rows)})", end=" ", flush=True)
        results, made_call = route_user(
            client, quota, system_prompt, bundle, cache, use_cache=not args.no_cache
        )
        routed.extend(results)
        print("api" if made_call else "cached")
        if made_call and not args.no_cache:
            save_routing_cache(cache, EVAL_CACHE)

    routed = apply_reputation_ceiling(routed, verbose=False)
    report = normalize_all(ds, routed, reason_fixer=None, strict=False)
    pred = {row["message_id"]: row for row in report.rows}

    score(pred, truth, routed, report)
    return 0


def score(pred, truth, routed, report) -> None:
    n = len(truth)
    action_hits = type_hits = joint_hits = 0
    conf_err: list[float] = []
    reason_exact = 0
    ev_exact = ev_partial = 0
    confusion: Counter = Counter()
    misses: list[str] = []

    for mid, t in truth.items():
        p = pred.get(mid)
        if p is None:
            misses.append(f"{mid}: NO PREDICTION")
            continue
        a_ok = p["action"] == t["action"]
        t_ok = p["message_type"] == t["message_type"]
        action_hits += a_ok
        type_hits += t_ok
        joint_hits += a_ok and t_ok
        confusion[(t["action"], p["action"])] += 1
        conf_err.append(abs(float(p["confidence"]) - float(t["confidence"])))
        if p["reason"].strip() == t["reason"].strip():
            reason_exact += 1

        tv = t["evidence_message_ids"].strip().lower()
        pv = p["evidence_message_ids"].strip().lower()
        t_ids = set() if tv == "none" else {x.strip() for x in tv.split(";") if x.strip()}
        p_ids = set() if pv == "none" else {x.strip() for x in pv.split(";") if x.strip()}
        if t_ids == p_ids:
            ev_exact += 1
        if t_ids & p_ids:
            ev_partial += 1

        if not (a_ok and t_ok):
            misses.append(
                f"{mid}: truth={t['action']}/{t['message_type']} pred={p['action']}/{p['message_type']}"
                f"\n      text: {t['message_text'][:110]!r}"
                f"\n      pred reason: {p['reason']}"
            )

    pct = lambda x: f"{x / n:.3f}"
    print("\n" + "=" * 72)
    print("LEAVE-ONE-BATCH-OUT SCORES")
    print("=" * 72)
    print(f"  action accuracy        : {pct(action_hits)}  ({action_hits}/{n})   target >= 0.90")
    print(f"  message_type accuracy  : {pct(type_hits)}  ({type_hits}/{n})")
    print(f"  joint accuracy         : {pct(joint_hits)}  ({joint_hits}/{n})   target >= 0.80")
    print(f"  exact reason match     : {pct(reason_exact)}  ({reason_exact}/{n})   target >= 0.60")
    print(f"  evidence exact match   : {pct(ev_exact)}  ({ev_exact}/{n})")
    print(f"  evidence any overlap   : {pct(ev_partial)}  ({ev_partial}/{n})")
    print(f"  mean |confidence err|  : {sum(conf_err) / len(conf_err):.4f}")
    print(f"  templates / originals  : {report.template_count} / {report.original_count}")

    print("\n  CONFUSION (truth -> predicted)")
    print(f"    {'':<9}" + "".join(f"{a:>9}" for a in ACTIONS))
    for t_a in ACTIONS:
        row = "".join(f"{confusion[(t_a, p_a)]:>9}" for p_a in ACTIONS)
        print(f"    {t_a:<9}{row}")

    truth_dist = Counter(t["action"] for t in truth.values())
    pred_dist = Counter(p["action"] for p in pred.values())
    print(f"\n  truth distribution     : {dict(truth_dist)}")
    print(f"  predicted distribution : {dict(pred_dist)}")

    sem_fail = sum(
        1 for r in routed
        if check_semantics(next((x["reason"] for x in report.rows if x["message_id"] == r.message_id), ""), r.signals or {})
    )
    print(f"  semantic consistency failures remaining: {sem_fail}")

    if misses:
        print(f"\n  {len(misses)} MISSES")
        for m in misses:
            print(f"    {m}")
    print("=" * 72)


if __name__ == "__main__":
    sys.exit(main())
