#!/usr/bin/env python3
"""Fail loudly if any assumption baked into the pipeline stops holding.

The router encodes a number of facts about the dataset -- the confidence bands,
the evidence contract, the media inventory, the domain-mismatch carve-out. If a
swapped or regenerated test set breaks one of them, silently shipping 110
confidently wrong rows is the worst outcome. This script makes that loud.

    python scripts/assert_dataset_facts.py

Exit code 0 = every fact holds. Non-zero = at least one violation, listed.

Facts that describe the *distribution* of the solved samples are checked as
warnings when the file is clearly a different size, so the script stays useful
against a regenerated dataset rather than just refusing to run.
"""

from __future__ import annotations

import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CONFIDENCE_BANDS, CSV_COLUMNS, MESSAGE_TYPES  # noqa: E402
from src.dataset import Dataset, to_int  # noqa: E402

FAILURES: list[str] = []
WARNINGS: list[str] = []
CHECKS = 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}" + (f"  -- {detail}" if detail else ""))
        FAILURES.append(f"{label}: {detail}" if detail else label)


def warn(label: str, condition: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  WARN  {label}" + (f"  -- {detail}" if detail else ""))
        WARNINGS.append(f"{label}: {detail}" if detail else label)


def main() -> int:
    ds = Dataset()

    print("\n[1] messages.csv shape and composition")
    n = len(ds.messages)
    check("messages.csv parses to 110 rows (embedded newlines require a real CSV parser)",
          n == 110, f"got {n}")
    users = {m["user_id"] for m in ds.messages}
    check("32 distinct receiving users", len(users) == 32, f"got {len(users)}")
    conv = Counter(m["conversation_type"] for m in ds.messages)
    check("conversation mix 63 group / 30 business / 17 personal",
          (conv["group"], conv["business"], conv["personal"]) == (63, 30, 17), f"got {dict(conv)}")
    media = Counter(m["media_type"] or "text" for m in ds.messages)
    check("media mix 15 image / 8 voice / 87 text-only",
          (media["image"], media["voice"], media["text"]) == (15, 8, 87), f"got {dict(media)}")

    print("\n[2] media is decisive where text is absent")
    voice_rows = [m for m in ds.messages if m["media_type"] == "voice"]
    check("all voice rows have empty message_text (unroutable without transcription)",
          all(not m["message_text"].strip() for m in voice_rows),
          f"{sum(1 for m in voice_rows if m['message_text'].strip())} voice rows carry text")
    image_rows = [m for m in ds.messages if m["media_type"] == "image"]
    check("all image rows carry text as well as the image",
          all(m["message_text"].strip() for m in image_rows),
          f"{sum(1 for m in image_rows if not m['message_text'].strip())} image rows have no text")

    img_ids = {m["media_id"] for m in image_rows}
    vn_ids = {m["media_id"] for m in voice_rows}
    check("11 unique images referenced by messages.csv", len(img_ids) == 11, f"got {len(img_ids)}")
    check("8 unique voice notes referenced by messages.csv", len(vn_ids) == 8, f"got {len(vn_ids)}")
    reuse = Counter(m["media_id"] for m in ds.messages if m["media_id"])
    warn("img_008 reused across 3 messages; img_003 and img_010 across 2 each",
         reuse.get("img_008") == 3 and reuse.get("img_003") == 2 and reuse.get("img_010") == 2,
         f"got img_008={reuse.get('img_008')} img_003={reuse.get('img_003')} img_010={reuse.get('img_010')}")

    missing = [mid for mid in sorted(img_ids | vn_ids) if not ds.media_path_by_id.get(mid, Path("/nope")).exists()]
    check("every referenced media file exists on disk", not missing, f"missing: {missing}")

    print("\n[3] history and events")
    check("message_history.csv has 412 rows", len(ds.history) == 412, f"got {len(ds.history)}")
    check("history spans 40 users", len(ds.history_by_user) == 40, f"got {len(ds.history_by_user)}")
    per_user = [len(v) for v in ds.history_by_user.values()]
    warn("median history is 8 rows across all users", statistics.median(per_user) == 8,
         f"got {statistics.median(per_user)}")
    sub = [len(ds.history_by_user.get(u, [])) for u in users]
    warn("median history is 10 rows across the users in messages.csv",
         statistics.median(sub) == 10, f"got {statistics.median(sub)}")
    warn("max history per user is 32 rows", max(per_user) == 32, f"got {max(per_user)}")
    check("every history row has exactly one matching event row",
          len(ds.events) == len(ds.history)
          and {r["message_id"] for r in ds.history} == {r["message_id"] for r in ds.events},
          "history/event message_id sets differ")
    check("a user's whole history fits one prompt (max 32 rows) -- no retrieval store needed",
          max(per_user) <= 40, f"max {max(per_user)} rows would need chunking")

    print("\n[4] solved samples: label distribution and reason library")
    s = ds.samples
    warn("30 solved sample rows", len(s) == 30, f"got {len(s)}")
    labels = Counter(r["action"] for r in s)
    warn("sample balance 11 digest / 10 mute / 9 notify",
         (labels["digest"], labels["mute"], labels["notify"]) == (11, 10, 9), f"got {dict(labels)}")
    reasons = {r["reason"] for r in s}
    warn("24 unique reason strings across 30 rows (verbatim repeats)",
         len(reasons) == 24, f"got {len(reasons)}")
    check("every sample action is in the allowed enum",
          all(r["action"] in CONFIDENCE_BANDS for r in s))
    check("every sample message_type is in the allowed enum",
          all(r["message_type"] in MESSAGE_TYPES for r in s),
          str(sorted({r["message_type"] for r in s} - set(MESSAGE_TYPES))))

    print("\n[5] confidence banding (drives clamping in normalize.py)")
    by_action: dict[str, list[float]] = {}
    for r in s:
        by_action.setdefault(r["action"], []).append(float(r["confidence"]))
    for action, (lo, hi) in CONFIDENCE_BANDS.items():
        vals = by_action.get(action, [])
        check(f"{action} confidences fall inside {lo}-{hi}",
              bool(vals) and min(vals) >= lo and max(vals) <= hi,
              f"observed {min(vals) if vals else '-'}-{max(vals) if vals else '-'}")
    # NOTE: the bands are ordered but NOT disjoint. mute (0.81-0.87) and notify
    # (0.85-0.91) genuinely share the values 0.85 and 0.87 in the samples, so
    # confidence alone can never identify the action. Only digest vs mute are
    # value-disjoint. The pipeline only ever clamps INTO a band, never infers an
    # action from a confidence, so this is safe -- but assert what is true.
    mids = {a: statistics.mean(v) for a, v in by_action.items()}
    check("band midpoints are strictly ordered digest < mute < notify",
          mids.get("digest", 0) < mids.get("mute", 0) < mids.get("notify", 0), f"midpoints {mids}")
    dv, mv = set(by_action.get("digest", [])), set(by_action.get("mute", []))
    check("digest and mute never share a confidence value", not (dv & mv), f"shared {sorted(dv & mv)}")
    allv = [c for v in by_action.values() for c in v]
    check("every confidence lies in 0.78-0.91 with 2 decimals",
          all(0.78 <= c <= 0.91 and round(c, 2) == c for c in allv),
          f"range {min(allv)}-{max(allv)}")

    print("\n[6] evidence contract")
    hist_by_user = ds.history_ids_by_user
    all_hist = {r["message_id"] for r in ds.history}
    incoming = {m["message_id"] for m in ds.messages}
    card = Counter()
    cross_user, not_in_history, from_messages = [], [], []
    for r in s:
        raw = r["evidence_message_ids"].strip()
        if raw.lower() == "none":
            card[0] += 1
            continue
        ids = [x.strip() for x in raw.split(";") if x.strip()]
        card[len(ids)] += 1
        for mid in ids:
            if mid in incoming:
                from_messages.append((r["message_id"], mid))
            if mid not in all_hist:
                not_in_history.append((r["message_id"], mid))
            elif mid not in hist_by_user.get(r["user_id"], set()):
                cross_user.append((r["message_id"], mid))
    check("every sample evidence id exists in message_history.csv", not not_in_history, str(not_in_history[:5]))
    check("every sample evidence id belongs to the SAME user", not cross_user, str(cross_user[:5]))
    check("no sample evidence id is taken from messages.csv", not from_messages, str(from_messages[:5]))
    warn("evidence cardinality 25 single / 3 double / 2 none",
         (card[1], card[2], card[0]) == (25, 3, 2), f"got {dict(card)}")

    print("\n[7] business domain integrity")
    mismatches, empty_official, carve_out = [], [], []
    for b in ds.businesses:
        official = b["official_domain"].strip().lower()
        used = b["domain_used_by_sender"].strip().lower()
        if not official or not used:
            empty_official.append(b["business_id"])
            continue
        if official != used:
            mismatches.append(b["business_id"])
            if b["verified"] == "1" and to_int(b["user_reports_30d"]) < 10:
                carve_out.append(b["business_id"])
    # A naive `!=` over all 110 rows reports 27 mismatches, but 4 of those have
    # an empty official_domain (missing data, not a lookalike). Excluding them
    # leaves 23 genuine lookalike-domain senders.
    warn("23 lookalike-domain businesses once missing-domain rows are excluded",
         len(mismatches) == 23, f"got {len(mismatches)}")
    check("the verified+low-report carve-out selects exactly 2 businesses",
          len(carve_out) == 2, f"got {carve_out}")
    warn("the carve-out is business_092 and business_095",
         sorted(carve_out) == ["business_092", "business_095"], f"got {sorted(carve_out)}")
    check("businesses with a missing official_domain are not treated as mismatches",
          "business_032" in empty_official,
          "business_032 has an empty official_domain and must not be flagged as a lookalike")

    print("\n[8] output template contract")
    out_path = ds.root / "output.csv"
    header = out_path.read_text(encoding="utf-8").splitlines()[0].strip().lstrip("﻿")
    check("output.csv header matches the required column order",
          tuple(header.split(",")) == CSV_COLUMNS, f"got {header}")

    print("\n" + "=" * 72)
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} of {CHECKS} checks violated")
        for f in FAILURES:
            print(f"  - {f}")
    else:
        print(f"OK: all {CHECKS} checks passed"
              + (f" ({len(WARNINGS)} distribution warnings)" if WARNINGS else ""))
    if WARNINGS:
        print("\nWarnings (distribution facts -- expected to shift if the dataset is regenerated):")
        for w in WARNINGS:
            print(f"  - {w}")
    print("=" * 72)
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
