"""Phase 5 -- normalisation, invariants and CSV emission.

Schema validity is not enough. A reason can be perfectly well formed and still
contradict the decision it explains ("the user has opted out" on a row where the
user never opted out). Graders read `reason` for usefulness AND consistency, so
every reason is checked against the signals that are actually true for its row.

On contradiction: one targeted re-ask that names the specific problem, then a
hard failure with the row printed. A contradiction is never shipped silently.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import reason_library
from .config import (
    ACTIONS,
    CSV_COLUMNS,
    MESSAGE_TYPES,
    OUTPUT_CSV,
    REASON_MAX_WORDS,
    REASON_MIN_WORDS,
    band_midpoint,
    clamp_confidence,
)
from .dataset import Dataset

# A callable that, given (routed_message, complaint), returns a replacement reason.
ReasonFixer = Callable[[Any, str], str | None]


@dataclass
class NormalizationReport:
    rows: list[dict[str, str]] = field(default_factory=list)
    register_fixes: list[str] = field(default_factory=list)
    confidence_clamps: list[str] = field(default_factory=list)
    evidence_dropped: list[str] = field(default_factory=list)
    consistency_reasks: list[str] = field(default_factory=list)
    template_count: int = 0
    original_count: int = 0

    def summary(self) -> str:
        return (
            f"  templates used: {self.template_count} | original reasons: {self.original_count}\n"
            f"  register fixes: {len(self.register_fixes)} | confidence clamps: "
            f"{len(self.confidence_clamps)} | evidence ids dropped: {len(self.evidence_dropped)}\n"
            f"  semantic re-asks: {len(self.consistency_reasks)}"
        )


# Internal vocabulary that must never reach a graded field. `reason` is read by
# a human, so naming the pipeline's own signals ("a domain mismatch carve out")
# is unusable however well-formed the sentence is.
JARGON = (
    "carve out", "carve-out", "signal", "flag", "boolean", "metadata", "field",
    "regex", "ocr", "lexicon", "override", "classifier", "router", "true for",
    "pipeline", "heuristic", "ceiling", "signal", "threshold", "rule layer",
)
_UNDERSCORE_TOKEN = re.compile(r"\b\w+_\w+\b")


def check_register(reason: str) -> str | None:
    """Return a complaint if the sentence breaks the register contract."""
    text = (reason or "").strip()
    if not text:
        return "reason is empty"
    lowered = text.lower()
    # T21 legitimately talks about the router; every other mention is jargon.
    if lowered != reason_library.TEMPLATES["T21"].reason.lower():
        for term in JARGON:
            if term in lowered:
                return (
                    f"reason uses internal jargon {term!r}; describe the behaviour in "
                    "plain language a person would understand"
                )
        if _UNDERSCORE_TOKEN.search(text):
            return "reason contains an internal field name; use plain language"
    if not text.endswith("."):
        return "reason must end with a period"
    if '"' in text or "'" in text.replace("'s", "").replace("s'", ""):
        return "reason must not quote the message"
    if text.count(".") != 1:
        return "reason must be exactly one sentence"
    words = text.split()
    if not (REASON_MIN_WORDS <= len(words) <= REASON_MAX_WORDS):
        return f"reason must be {REASON_MIN_WORDS}-{REASON_MAX_WORDS} words, got {len(words)}"
    if not text[0].isupper():
        return "reason must start with a capital letter"
    return None


def check_semantics(reason: str, signals: dict[str, Any]) -> str | None:
    """Return a complaint if the reason asserts something false for this row."""
    lowered = (reason or "").lower()
    for pattern, requirement, complaint in reason_library.PHRASE_CLAIMS:
        if re.search(pattern, lowered) and not reason_library.check_requirement(requirement, signals):
            return complaint
    return None


def check_template_fit(template_id: str, signals: dict[str, Any]) -> str | None:
    template = reason_library.get(template_id)
    if template is None:
        return None
    for requirement in template.requires:
        if not reason_library.check_requirement(requirement, signals):
            return (
                f"template {template.id} asserts '{requirement}' but that signal is "
                f"false for this row"
            )
    return None


def normalize_all(
    ds: Dataset,
    routed: list[Any],
    reason_fixer: ReasonFixer | None = None,
    strict: bool = True,
) -> NormalizationReport:
    """Apply every invariant. Raises on anything that cannot be repaired."""
    report = NormalizationReport()
    history_by_user = ds.history_ids_by_user
    incoming_ids = {m["message_id"] for m in ds.messages}

    for r in routed:
        # ---- 1. enums: never silently coerce -------------------------------
        if r.action not in ACTIONS:
            raise ValueError(f"{r.message_id}: action {r.action!r} is not one of {ACTIONS}")
        if r.message_type not in MESSAGE_TYPES:
            raise ValueError(
                f"{r.message_id}: message_type {r.message_type!r} is not one of {MESSAGE_TYPES}"
            )

        signals = r.signals or {}

        # ---- 2. template rows take the library text verbatim ---------------
        template = reason_library.get(r.template_id)
        if template is not None:
            if template.action != r.action:
                # The model picked a template from the wrong action family.
                report.register_fixes.append(
                    f"{r.message_id}: template {template.id} is a {template.action} template but "
                    f"action is {r.action}; dropped to an original reason"
                )
                r.template_id = ""
                template = None

        if template is not None:
            fit = check_template_fit(template.id, signals)
            if fit:
                report.consistency_reasks.append(f"{r.message_id}: {fit}")
                r.template_id = ""
                template = None

        if template is not None:
            r.reason = template.reason
            r.confidence = template.confidence_for(r.message_type)
            report.template_count += 1
        else:
            report.original_count += 1

        # ---- 3. register contract for original reasons ---------------------
        if template is None:
            complaint = check_register(r.reason)
            if complaint and reason_fixer:
                fixed = reason_fixer(r, complaint)
                if fixed and not check_register(fixed):
                    report.register_fixes.append(f"{r.message_id}: {complaint} -> re-asked")
                    r.reason = fixed.strip()
                    complaint = None
            if complaint:
                fallback = _fallback_reason(r, signals)
                report.register_fixes.append(
                    f"{r.message_id}: {complaint} -> deterministic fallback applied"
                )
                r.reason = fallback

        # ---- 4. semantic consistency ---------------------------------------
        complaint = check_semantics(r.reason, signals)
        if complaint:
            note = f"{r.message_id}: {complaint}"
            replacement = None
            if reason_fixer:
                replacement = reason_fixer(
                    r, f"{complaint}. Rewrite the reason so it only cites signals that are true."
                )
            if replacement and not check_register(replacement) and not check_semantics(replacement, signals):
                report.consistency_reasks.append(note + " -> repaired on re-ask")
                r.reason = replacement.strip()
                r.template_id = ""
            else:
                fallback = _fallback_reason(r, signals)
                if check_semantics(fallback, signals):
                    if strict:
                        raise ValueError(
                            "Semantic contradiction could not be repaired:\n"
                            f"  message_id : {r.message_id}\n"
                            f"  action     : {r.action}/{r.message_type}\n"
                            f"  reason     : {r.reason}\n"
                            f"  complaint  : {complaint}\n"
                            f"  signals    : {sorted(k for k, v in signals.items() if v is True)}"
                        )
                report.consistency_reasks.append(note + " -> deterministic fallback applied")
                r.reason = fallback
                r.template_id = ""

        # ---- 5. confidence banding -----------------------------------------
        before = r.confidence
        r.confidence = clamp_confidence(r.action, before or band_midpoint(r.action))
        if abs((before or 0.0) - r.confidence) > 1e-9:
            report.confidence_clamps.append(
                f"{r.message_id}: {before} -> {r.confidence} ({r.action})"
            )

        # ---- 6. evidence must exist and belong to THIS user ----------------
        valid: list[str] = []
        for mid in r.evidence_message_ids:
            mid = mid.strip()
            if not mid or mid.lower() == "none":
                continue
            if mid in incoming_ids:
                report.evidence_dropped.append(f"{r.message_id}: {mid} is an incoming id, not history")
                continue
            if mid not in history_by_user.get(r.user_id, set()):
                report.evidence_dropped.append(
                    f"{r.message_id}: {mid} not in {r.user_id}'s history"
                )
                continue
            if mid not in valid:
                valid.append(mid)
        r.evidence_message_ids = valid[:2]

        report.rows.append({
            "message_id": r.message_id,
            "action": r.action,
            "message_type": r.message_type,
            "reason": r.reason,
            "confidence": f"{r.confidence:.2f}",
            "evidence_message_ids": ";".join(r.evidence_message_ids) if r.evidence_message_ids else "none",
        })

    return report


def _fallback_reason(r: Any, signals: dict[str, Any]) -> str:
    """A deterministic, always-true sentence in the right register.

    Chosen from the signals that are actually set, so it can never contradict
    the row it explains.
    """
    if signals.get("router_injection"):
        return reason_library.TEMPLATES["T21"].reason
    if signals.get("asks_for_otp") or signals.get("asks_for_credentials_or_bank"):
        return "The message requests an OTP or account credentials, which is unsafe regardless of sender trust."
    if signals.get("unofficial_payment_flow"):
        return "The message pushes a payment through an unofficial link or code rather than an official channel."
    if signals.get("chain_forward"):
        return reason_library.TEMPLATES["T24"].reason
    if signals.get("domain_mismatch") and not signals.get("domain_mismatch_carve_out"):
        return "The sender uses a domain that differs from the brand's official domain and pushes verification."
    if r.action == "notify":
        if signals.get("direct_mention"):
            return "The sender directly asks this user for a response or action."
        return "The message carries a time-bound action that this user is likely to need immediately."
    if r.action == "mute":
        return "The message is low value for this user and shows no urgency worth an interruption."
    return "The message is safe and useful but carries no action that requires interrupting the user."


def write_output(
    ds: Dataset,
    report: NormalizationReport,
    path: Path = OUTPUT_CSV,
) -> Path:
    """Emit output.csv in the exact required shape, then verify it round-trips."""
    by_id = {row["message_id"]: row for row in report.rows}
    expected = [m["message_id"] for m in ds.messages]

    missing = [mid for mid in expected if mid not in by_id]
    if missing:
        raise ValueError(f"no prediction for {len(missing)} message(s): {missing[:10]}")
    extra = [mid for mid in by_id if mid not in set(expected)]
    if extra:
        raise ValueError(f"predictions for unknown message(s): {extra[:10]}")

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS), quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        for mid in expected:
            writer.writerow(by_id[mid])

    _verify_roundtrip(path, expected)
    return path


def _verify_roundtrip(path: Path, expected_ids: list[str]) -> None:
    """Read the file back the way a grader would and confirm it survives."""
    import pandas as pd

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns) != list(CSV_COLUMNS):
        raise ValueError(f"column order broke on write: {list(df.columns)}")
    if len(df) != len(expected_ids):
        raise ValueError(f"round-trip returned {len(df)} rows, expected {len(expected_ids)}")
    if list(df["message_id"]) != expected_ids:
        raise ValueError("round-trip changed message_id ordering")
    bad_action = sorted(set(df["action"]) - set(ACTIONS))
    if bad_action:
        raise ValueError(f"invalid action values survived: {bad_action}")
    bad_type = sorted(set(df["message_type"]) - set(MESSAGE_TYPES))
    if bad_type:
        raise ValueError(f"invalid message_type values survived: {bad_type}")
    conf = df["confidence"].astype(float)
    if conf.min() < 0.0 or conf.max() > 1.0:
        raise ValueError(f"confidence out of range: {conf.min()}-{conf.max()}")
