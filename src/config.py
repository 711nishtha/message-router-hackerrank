"""Shared configuration, enums and invariants for the notification router."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Load the repo-root .env explicitly. A bare load_dotenv() resolves relative to
# the *calling file's* directory, so a script run from anywhere else silently
# gets no key at all.
try:  # python-dotenv is optional; a plain exported env var works just as well.
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
except ImportError:  # pragma: no cover
    pass

DATASET_DIR = REPO_ROOT / "dataset"
CACHE_DIR = REPO_ROOT / "cache"
MEDIA_DIR = DATASET_DIR / "media"
OUTPUT_CSV = DATASET_DIR / "output.csv"

# ---------------------------------------------------------------- output enums
ACTIONS = ("notify", "digest", "mute")

MESSAGE_TYPES = (
    "personal",
    "urgent",
    "event",
    "payment",
    "business_update",
    "promotion",
    "greeting",
    "forward",
    "spam",
    "scam",
    "unknown",
)

CSV_COLUMNS = (
    "message_id",
    "action",
    "message_type",
    "reason",
    "confidence",
    "evidence_message_ids",
)

# ------------------------------------------------------------ confidence bands
# Derived from the 30 solved rows in dataset/sample_messages.csv, which show
# zero overlap between actions:
#   notify 0.85-0.91 | mute 0.81-0.87 | digest 0.78-0.84
# Verified by scripts/assert_dataset_facts.py, which fails if this stops holding.
CONFIDENCE_BANDS = {
    "notify": (0.85, 0.91),
    "mute": (0.81, 0.87),
    "digest": (0.78, 0.84),
}


def band_midpoint(action: str) -> float:
    lo, hi = CONFIDENCE_BANDS[action]
    return round((lo + hi) / 2, 2)


def clamp_confidence(action: str, value: float) -> float:
    """Force a confidence into its action's observed band, rounded to 2dp."""
    lo, hi = CONFIDENCE_BANDS[action]
    return round(min(max(float(value), lo), hi), 2)


# ------------------------------------------------------------------- reason contract
REASON_MIN_WORDS = 10
REASON_MAX_WORDS = 20  # T24 in the sample library is 20 words; do not go tighter

# ------------------------------------------------------------------ model config
PRIMARY_MODEL = os.environ.get("ROUTER_PRIMARY_MODEL", "gemini-3.5-flash-lite")
FAILOVER_MODEL = os.environ.get("ROUTER_FAILOVER_MODEL", "gemini-3.1-flash-lite")
ADJUDICATOR_MODEL = os.environ.get("ROUTER_ADJUDICATOR_MODEL", "gemini-3.5-flash")
# Documented last-resort bulk fallback. The published id carries the -it suffix.
BULK_FALLBACK_MODEL = os.environ.get("ROUTER_BULK_MODEL", "gemma-4-31b-it")

# Free-tier request-per-day ceilings. Used by the pre-flight projection so a run
# never dies half way through and burns the daily budget for nothing.
MODEL_RPD = {
    PRIMARY_MODEL: 500,
    FAILOVER_MODEL: 500,
    ADJUDICATOR_MODEL: 20,
}
MODEL_RPM = {
    PRIMARY_MODEL: 12,   # headroom under the documented 15
    FAILOVER_MODEL: 12,
    ADJUDICATOR_MODEL: 4,  # headroom under the documented 5
}

MAX_CONCURRENCY = 4
ADJUDICATION_DAILY_CAP = 10

# History rows rendered per user before similarity-based truncation kicks in.
HISTORY_RENDER_CAP = 24
HISTORY_RECENT_KEEP = 14
HISTORY_SIMILAR_KEEP = 10
HISTORY_TEXT_TRUNCATE = 180


def api_key() -> str:
    """Read the Gemini key from the environment only (never from source)."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Put it in a .env file at the repo root "
            "(GEMINI_API_KEY=...) or export it in your shell. Never commit the key."
        )
    return key
