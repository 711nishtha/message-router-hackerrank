"""Loading and indexing of every participant-facing file in dataset/.

Nothing outside dataset/ is ever read (AGENTS.md section 6.3). All CSVs are parsed
with a real CSV parser because dataset/messages.csv contains embedded newlines
inside quoted fields -- naive line splitting yields 265 "rows" instead of 110.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Any

from .config import DATASET_DIR


def _read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV into dicts, preserving empty strings rather than NaN."""
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return [{k: (v if v is not None else "") for k, v in row.items()} for row in csv.DictReader(fh)]


def _to_int(value: str, default: int = 0) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def parse_ts(value: str) -> datetime | None:
    value = (value or "").strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def in_dnd_window(created_at: str, window: str) -> bool:
    """True when the message lands inside the user's quiet hours.

    Windows such as '22:00-07:00' wrap past midnight, so the wrapped case is
    tested as (t >= start or t < end) rather than a simple range check.
    """
    ts = parse_ts(created_at)
    window = (window or "").strip()
    if ts is None or "-" not in window:
        return False
    start_s, _, end_s = window.partition("-")
    try:
        start_h, start_m = (int(x) for x in start_s.split(":"))
        end_h, end_m = (int(x) for x in end_s.split(":"))
    except ValueError:
        return False
    now = ts.hour * 60 + ts.minute
    start = start_h * 60 + start_m
    end = end_h * 60 + end_m
    if start == end:
        return False
    if start < end:
        return start <= now < end
    return now >= start or now < end


@dataclass
class SenderPrior:
    """Aggregate of one sender's past traffic to one specific user."""

    sender_key: str
    total: int = 0
    forwards: int = 0
    high_forwards: int = 0
    opened: int = 0
    replied: int = 0
    dismissed: int = 0
    reported: int = 0
    message_ids: list[str] = field(default_factory=list)

    @property
    def is_first_contact(self) -> bool:
        return self.total == 0

    def render(self) -> str:
        if self.total == 0:
            return f"{self.sender_key}: no prior history with this user (first contact)"
        return (
            f"{self.sender_key}: {self.total} prior msg(s) | forwarded={self.forwards} "
            f"(>=5 hops: {self.high_forwards}) | opened={self.opened} replied={self.replied} "
            f"dismissed/muted={self.dismissed} reported={self.reported}"
        )


class Dataset:
    """Every dataset/ table, loaded once and indexed for fast per-user access."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root else DATASET_DIR
        self.messages = _read_csv(self.root / "messages.csv")
        self.samples = _read_csv(self.root / "sample_messages.csv")
        self.users = _read_csv(self.root / "users.csv")
        self.groups = _read_csv(self.root / "groups.csv")
        self.group_members = _read_csv(self.root / "group_members.csv")
        self.businesses = _read_csv(self.root / "business_accounts.csv")
        self.user_business = _read_csv(self.root / "user_business_history.csv")
        self.history = _read_csv(self.root / "message_history.csv")
        self.events = _read_csv(self.root / "message_events.csv")
        self.images = _read_csv(self.root / "images.csv")
        self.voice_notes = _read_csv(self.root / "voice_notes.csv")
        self.daily = _read_csv(self.root / "daily_notification_summary.csv")

    # ------------------------------------------------------------- lookups
    @cached_property
    def user_by_id(self) -> dict[str, dict[str, str]]:
        return {r["user_id"]: r for r in self.users}

    @cached_property
    def group_by_id(self) -> dict[str, dict[str, str]]:
        return {r["group_id"]: r for r in self.groups}

    @cached_property
    def business_by_id(self) -> dict[str, dict[str, str]]:
        return {r["business_id"]: r for r in self.businesses}

    @cached_property
    def membership(self) -> dict[tuple[str, str], dict[str, str]]:
        return {(r["group_id"], r["user_id"]): r for r in self.group_members}

    @cached_property
    def business_relation(self) -> dict[tuple[str, str], dict[str, str]]:
        return {(r["user_id"], r["business_id"]): r for r in self.user_business}

    @cached_property
    def event_by_message(self) -> dict[str, dict[str, str]]:
        return {r["message_id"]: r for r in self.events}

    @cached_property
    def history_by_user(self) -> dict[str, list[dict[str, str]]]:
        out: dict[str, list[dict[str, str]]] = {}
        for row in self.history:
            out.setdefault(row["user_id"], []).append(row)
        for rows in out.values():
            rows.sort(key=lambda r: (r.get("created_at", ""), r.get("message_id", "")), reverse=True)
        return out

    @cached_property
    def history_ids_by_user(self) -> dict[str, set[str]]:
        return {u: {r["message_id"] for r in rows} for u, rows in self.history_by_user.items()}

    @cached_property
    def messages_by_user(self) -> dict[str, list[dict[str, str]]]:
        out: dict[str, list[dict[str, str]]] = {}
        for row in self.messages:
            out.setdefault(row["user_id"], []).append(row)
        for rows in out.values():
            rows.sort(key=lambda r: (r.get("created_at", ""), r.get("message_id", "")))
        return out

    @cached_property
    def media_path_by_id(self) -> dict[str, Path]:
        paths: dict[str, Path] = {}
        for row in self.images:
            paths[row["image_id"]] = self.root / row["file_path"]
        for row in self.voice_notes:
            paths[row["voice_note_id"]] = self.root / row["file_path"]
        return paths

    @cached_property
    def daily_by_user(self) -> dict[str, list[dict[str, str]]]:
        out: dict[str, list[dict[str, str]]] = {}
        for row in self.daily:
            out.setdefault(row["user_id"], []).append(row)
        for rows in out.values():
            rows.sort(key=lambda r: r.get("date", ""))
        return out

    # -------------------------------------------------------- derived views
    def user_profile(self, user_id: str) -> dict[str, Any]:
        """Notification behaviour plus the derived rates the policy cares about."""
        row = self.user_by_id.get(user_id, {})
        opened = _to_int(row.get("messages_opened_30d"))
        replied = _to_int(row.get("messages_replied_30d"))
        dismissed = _to_int(row.get("notifications_dismissed_30d"))
        reported = _to_int(row.get("messages_reported_30d"))
        denom = opened + dismissed
        daily_rows = self.daily_by_user.get(user_id, [])
        sent = [_to_int(r["notifications_sent"]) for r in daily_rows]
        drop = [_to_int(r["notifications_dismissed"]) for r in daily_rows]
        return {
            "user_id": user_id,
            "do_not_disturb_window": row.get("do_not_disturb_window", ""),
            "messages_opened_30d": opened,
            "messages_replied_30d": replied,
            "notifications_dismissed_30d": dismissed,
            "messages_reported_30d": reported,
            "dismissal_rate": round(dismissed / denom, 3) if denom else 0.0,
            "report_rate": round(reported / denom, 3) if denom else 0.0,
            "daily_notifications_mean": round(sum(sent) / len(sent), 2) if sent else 0.0,
            "daily_dismissed_mean": round(sum(drop) / len(drop), 2) if drop else 0.0,
            "daily_days_covered": len(daily_rows),
        }

    def sender_prior(self, user_id: str, sender_key: str) -> SenderPrior:
        """How this user has historically reacted to one sender or business."""
        prior = SenderPrior(sender_key=sender_key)
        for row in self.history_by_user.get(user_id, []):
            if row.get("sender_user_id") != sender_key and row.get("business_id") != sender_key:
                continue
            prior.total += 1
            prior.message_ids.append(row["message_id"])
            fwd = _to_int(row.get("forwarded_count"))
            if fwd > 0:
                prior.forwards += 1
            if fwd >= 5:
                prior.high_forwards += 1
            ev = self.event_by_message.get(row["message_id"], {})
            prior.opened += _to_int(ev.get("message_opened"))
            prior.replied += _to_int(ev.get("message_replied"))
            prior.dismissed += _to_int(ev.get("notification_dismissed"))
            prior.reported += _to_int(ev.get("message_reported"))
        return prior

    @cached_property
    def sender_reputation(self) -> dict[str, dict[str, float]]:
        """Cross-user reputation for every sender in message_history.csv.

        Per-user history answers "has THIS user had trouble with this sender".
        It cannot answer "is this sender trouble for everyone", which is the
        stronger signal and the one that catches a pretexting opener: a first,
        deliberately harmless-looking message to someone who has never heard
        from the sender before. Aggregating across all 40 users in the history
        makes that visible.

        message_history.csv is participant-facing, so this aggregation is
        allowed. The same-user restriction belongs to `evidence_message_ids`
        selection, not to feature engineering, and is enforced separately in
        normalize.py.
        """
        agg: dict[str, dict[str, float]] = {}
        for row in self.history:
            key = row.get("sender_user_id") or row.get("business_id")
            if not key:
                continue
            ev = self.event_for(row["message_id"])
            rec = agg.setdefault(key, {
                "volume": 0, "reported": 0, "muted": 0,
                "dismissed": 0, "opened": 0, "replied": 0, "distinct_users": set(),  # type: ignore[dict-item]
            })
            rec["volume"] += 1
            rec["reported"] += ev["reported"]
            rec["muted"] += ev["muted"]
            rec["dismissed"] += ev["dismissed"]
            rec["opened"] += ev["opened"]
            rec["replied"] += ev["replied"]
            rec["distinct_users"].add(row["user_id"])  # type: ignore[union-attr]
        for rec in agg.values():
            volume = rec["volume"] or 1
            rec["distinct_users"] = len(rec["distinct_users"])  # type: ignore[arg-type]
            rec["report_rate"] = round(rec["reported"] / volume, 3)
            rec["mute_rate"] = round(rec["muted"] / volume, 3)
            rec["dismiss_rate"] = round(rec["dismissed"] / volume, 3)
        return agg

    def reputation_of(self, sender_key: str) -> dict[str, float]:
        return self.sender_reputation.get(sender_key, {
            "volume": 0, "reported": 0, "muted": 0, "dismissed": 0, "opened": 0,
            "replied": 0, "distinct_users": 0,
            "report_rate": 0.0, "mute_rate": 0.0, "dismiss_rate": 0.0,
        })

    def sender_key_of(self, message: dict[str, str]) -> str:
        return message.get("sender_user_id") or message.get("business_id") or "unknown_sender"

    def event_for(self, message_id: str) -> dict[str, int]:
        ev = self.event_by_message.get(message_id, {})
        return {
            "opened": _to_int(ev.get("message_opened")),
            "replied": _to_int(ev.get("message_replied")),
            "dismissed": _to_int(ev.get("notification_dismissed")),
            "muted": _to_int(ev.get("muted_after_message")),
            "reported": _to_int(ev.get("message_reported")),
            "reaction_time_minutes": _to_int(ev.get("reaction_time_minutes"), -1),
        }


def to_int(value: str, default: int = 0) -> int:
    """Public re-export so other modules share one integer coercion policy."""
    return _to_int(value, default)
