#!/usr/bin/env python3
"""Message Notification Router -- entry point.

    python code/main.py                     # route all 110 messages -> dataset/output.csv
    python code/main.py --dry-run           # render every prompt, make zero API calls
    python code/main.py --user u_011        # one user's batch
    python code/main.py --only msg_074      # one message
    python code/main.py --limit 20          # first 20 rows
    python code/main.py --refresh-media     # re-transcribe all media
    python code/main.py --no-cache          # ignore the routing cache

Requires GEMINI_API_KEY in the environment or in a .env file at the repo root.
With the committed caches present, a rerun makes zero API calls and reproduces
output.csv byte for byte.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import OUTPUT_CSV  # noqa: E402
from src.dataset import Dataset  # noqa: E402
from src.pipeline import RunOptions, print_summary, run  # noqa: E402
from src.quota import QuotaExhausted  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=None, help="route only the first N messages")
    p.add_argument("--only", action="append", default=[], metavar="msg_XXX",
                   help="route only this message id (repeatable)")
    p.add_argument("--user", action="append", default=[], dest="users", metavar="u_XXX",
                   help="route only this user's messages (repeatable)")
    p.add_argument("--no-cache", action="store_true", help="ignore the routing cache and re-call")
    p.add_argument("--dry-run", action="store_true",
                   help="render every prompt and print the projected quota cost; makes no API calls")
    p.add_argument("--refresh-media", action="store_true", help="re-process every media file")
    p.add_argument("--skip-adjudication", action="store_true",
                   help="do not escalate rule-vs-model disagreements")
    p.add_argument("--output", type=Path, default=OUTPUT_CSV, help="output CSV path")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    opts = RunOptions(
        limit=args.limit,
        only=args.only,
        users=args.users,
        no_cache=args.no_cache,
        dry_run=args.dry_run,
        refresh_media=args.refresh_media,
        skip_adjudication=args.skip_adjudication,
        output_path=args.output,
    )

    ds = Dataset()
    try:
        report, routed = run(ds, opts, verbose=not args.quiet)
    except QuotaExhausted as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 2

    if not args.dry_run and not args.quiet:
        print_summary(report, routed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
