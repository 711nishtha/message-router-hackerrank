#!/usr/bin/env python3
"""Append an entry to the mandatory AGENTS.md transcript log.

The log lives OUTSIDE the repo (AGENTS.md section 2) so it survives branch
switches and worktrees:

    macOS / Linux : $HOME/hackerrank_orchestrate_august26/log.txt
    Windows       : %USERPROFILE%\\hackerrank_orchestrate_august26\\log.txt

Always append-only, UTF-8, LF line endings. Never logs secrets: any value that
looks like an API key is redacted before writing.

Usage:
    python scripts/log_turn.py --body-file <path-to-utf8-text>

The body file holds the fully rendered entry (already in section 5 format).
Reading from a file avoids shell-quoting damage to multi-line content.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

LOG_DIRNAME = "hackerrank_orchestrate_august26"
LOG_FILENAME = "log.txt"

# Patterns that must never reach the transcript (AGENTS.md section 5.4).
SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),          # Google / Gemini API keys
    re.compile(r"\bAQ\.[A-Za-z0-9_\-]{20,}"),         # Google short-lived / OAuth-style keys
    re.compile(r"sk-[A-Za-z0-9_\-]{20,}"),            # OpenAI-style keys
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),        # GitHub tokens
    re.compile(r"ya29\.[A-Za-z0-9_\-]{20,}"),         # Google OAuth access tokens
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)\b(api[_-]?key|token|secret|password)\s*[=:]\s*\S+"),
    # Catch-all: any long unbroken high-entropy-looking token after a key-ish word.
    re.compile(r"(?i)\bgemini[_-]?api[_-]?key\b\S*\s*\S+"),
]


def log_path() -> Path:
    home = Path(os.path.expanduser("~"))
    return home / LOG_DIRNAME / LOG_FILENAME


def redact(text: str) -> str:
    for pattern in SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text


def git_branch(repo_root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def append(body: str) -> Path:
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    body = redact(body).replace("\r\n", "\n").rstrip("\n")
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(body + "\n\n")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body-file", required=True, help="UTF-8 file holding the rendered entry")
    parser.add_argument("--show-context", action="store_true", help="Print resolved context values and exit")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent

    if args.show_context:
        print(f"timestamp={now_iso()}")
        print(f"repo_root={repo_root}")
        print(f"branch={git_branch(repo_root)}")
        print(f"log_path={log_path()}")
        return 0

    body = Path(args.body_file).read_text(encoding="utf-8")
    path = append(body)
    print(f"appended {len(body)} chars to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
