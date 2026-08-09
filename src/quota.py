"""Free-tier quota discipline.

The binding constraint on this build is requests-per-day, not latency or token
cost. gemini-3.5-flash-lite allows 500 RPD and gemini-3.5-flash only 20, so the
architecture batches by user (32 routing calls) rather than by message (110),
and the adjudicator is reserved for genuine rule-vs-model disagreements.

Three protections live here:

1. A spacing rate limiter (12 RPM against a documented 15) with bounded
   concurrency, so a burst never trips a per-minute limit.
2. A persistent daily counter in cache/quota.json that resets at UTC midnight,
   so counts survive process restarts within a day.
3. A PRE-FLIGHT projection. A run that dies at message 80 has spent the day's
   budget and produced nothing, so a run whose projected calls exceed the
   remaining allowance is refused before the first request.
"""

from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import (
    CACHE_DIR,
    FAILOVER_MODEL,
    MAX_CONCURRENCY,
    MODEL_RPD,
    MODEL_RPM,
    PRIMARY_MODEL,
)


class QuotaExhausted(RuntimeError):
    """Raised when no model has budget left to satisfy the request."""


def _utc_today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class RateLimiter:
    """Spacing limiter: guarantees >= 60/rpm seconds between acquisitions."""

    def __init__(self, rpm: int) -> None:
        self.interval = 60.0 / max(rpm, 1)
        self._lock = threading.Lock()
        self._next_at = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next_at - now)
            self._next_at = max(now, self._next_at) + self.interval
        if wait > 0:
            time.sleep(wait)


@dataclass
class QuotaManager:
    """Persistent per-model daily call accounting."""

    path: Path = field(default_factory=lambda: CACHE_DIR / "quota.json")
    rpd: dict[str, int] = field(default_factory=lambda: dict(MODEL_RPD))
    rpm: dict[str, int] = field(default_factory=lambda: dict(MODEL_RPM))
    _counts: dict[str, int] = field(default_factory=dict, init=False)
    _date: str = field(default_factory=_utc_today, init=False)
    _limiters: dict[str, RateLimiter] = field(default_factory=dict, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    semaphore: threading.Semaphore = field(
        default_factory=lambda: threading.Semaphore(MAX_CONCURRENCY), init=False
    )

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._load()

    # ------------------------------------------------------------- persistence
    def _load(self) -> None:
        if not self.path.exists():
            self._counts, self._date = {}, _utc_today()
            return
        try:
            blob = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            blob = {}
        stored_date = blob.get("date", "")
        if stored_date != _utc_today():
            self._counts, self._date = {}, _utc_today()
        else:
            self._counts = dict(blob.get("counts", {}))
            self._date = stored_date

    def _save(self) -> None:
        payload = {"date": self._date, "counts": self._counts, "updated": datetime.now(timezone.utc).isoformat()}
        self.path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    # ---------------------------------------------------------------- counting
    def used(self, model: str) -> int:
        with self._lock:
            if self._date != _utc_today():
                self._counts, self._date = {}, _utc_today()
            return self._counts.get(model, 0)

    def remaining(self, model: str) -> int:
        return max(0, self.rpd.get(model, 0) - self.used(model))

    def record(self, model: str, n: int = 1) -> None:
        with self._lock:
            if self._date != _utc_today():
                self._counts, self._date = {}, _utc_today()
            self._counts[model] = self._counts.get(model, 0) + n
            self._save()

    def limiter(self, model: str) -> RateLimiter:
        with self._lock:
            if model not in self._limiters:
                self._limiters[model] = RateLimiter(self.rpm.get(model, 10))
            return self._limiters[model]

    # --------------------------------------------------------------- preflight
    def projection_report(self, projection: dict[str, int]) -> str:
        lines = ["Projected API usage for this run:"]
        for model, n in projection.items():
            lines.append(
                f"  {model:<26} need {n:>4}  used {self.used(model):>4}/"
                f"{self.rpd.get(model, 0)}  remaining {self.remaining(model):>4}"
            )
        return "\n".join(lines)

    def preflight(self, projection: dict[str, int], allow_failover: bool = True) -> None:
        """Refuse to start a run that cannot finish inside today's allowance."""
        print(self.projection_report(projection))
        shortfalls = []
        for model, need in projection.items():
            available = self.remaining(model)
            if need <= available:
                continue
            if allow_failover and model == PRIMARY_MODEL:
                combined = available + self.remaining(FAILOVER_MODEL)
                if need <= combined:
                    print(
                        f"  NOTE: {model} alone is short by {need - available}; "
                        f"{FAILOVER_MODEL} covers the remainder."
                    )
                    continue
            shortfalls.append(f"{model}: need {need}, only {available} left today")
        if shortfalls:
            raise QuotaExhausted(
                "Refusing to start -- this run cannot finish inside today's free-tier quota:\n  "
                + "\n  ".join(shortfalls)
                + "\n\nQuota resets at UTC midnight. Use --dry-run to render prompts without spending,"
                "\nor --limit / --user to route a smaller slice."
            )
        print("  pre-flight OK\n")


def call_with_retry(
    fn: Callable[[str], Any],
    quota: QuotaManager,
    model: str,
    *,
    failover: str | None = FAILOVER_MODEL,
    max_attempts: int = 5,
    label: str = "",
) -> tuple[Any, str]:
    """Invoke `fn(model)` with rate limiting, backoff and automatic failover.

    Returns (result, model_actually_used). Raises QuotaExhausted when both the
    primary and the failover model are out of budget.
    """
    candidates = [model] + ([failover] if failover and failover != model else [])
    last_error: Exception | None = None

    for candidate in candidates:
        if quota.remaining(candidate) <= 0:
            print(f"    [quota] {candidate} exhausted for today, skipping")
            continue

        for attempt in range(max_attempts):
            quota.limiter(candidate).acquire()
            with quota.semaphore:
                try:
                    result = fn(candidate)
                    quota.record(candidate)
                    return result, candidate
                except Exception as exc:  # noqa: BLE001 - provider errors vary
                    last_error = exc
                    text = f"{type(exc).__name__}: {exc}"
                    transient = any(
                        marker in text
                        for marker in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500", "INTERNAL", "504")
                    )
                    # A 429 still consumed an attempt against the provider.
                    if "429" in text or "RESOURCE_EXHAUSTED" in text:
                        quota.record(candidate)
                    if not transient or attempt == max_attempts - 1:
                        break
                    delay = min(2 ** attempt + random.uniform(0, 0.5), 30)
                    print(f"    [retry] {label or candidate} attempt {attempt + 1} failed ({text[:90]}); "
                          f"sleeping {delay:.1f}s")
                    time.sleep(delay)
        print(f"    [failover] {candidate} did not succeed for {label or 'call'}")

    raise QuotaExhausted(
        f"All candidate models failed for {label or 'call'}. Last error: {last_error}"
    )
