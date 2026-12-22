"""
Lightweight in-memory sliding-window rate limiter with explicit cooldowns
and stale-entry eviction for authentication endpoints.

Protects POST /auth/login against repeated failed attempts (brute-force) and
POST /auth/register against account-creation bursts without external deps.
"""

from collections import deque
import math
import threading
import time
from typing import Deque, Dict, Tuple


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window limiter with per-key cooldown tracking and pruning."""

    def __init__(self, prune_interval_seconds: float = 60.0) -> None:
        self._lock = threading.Lock()
        self._events: Dict[str, Deque[float]] = {}
        self._windows: Dict[str, int] = {}
        self._cooldowns: Dict[str, float] = {}
        self._prune_interval = prune_interval_seconds
        self._last_prune = time.monotonic()

    def _prune_expired(self, now: float, force: bool = False) -> None:
        """Evict expired cooldowns and stale empty attempt buckets. Caller holds self._lock."""
        if not force and 0 <= (now - self._last_prune) < self._prune_interval:
            return
        self._last_prune = now

        expired_cooldowns = [k for k, until in self._cooldowns.items() if now >= until]
        for key in expired_cooldowns:
            self._cooldowns.pop(key, None)
            self._events.pop(key, None)
            self._windows.pop(key, None)

        stale_buckets = []
        for key, bucket in self._events.items():
            window = self._windows.get(key, 60)
            cutoff = now - window
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if not bucket and key not in self._cooldowns:
                stale_buckets.append(key)

        for key in stale_buckets:
            self._events.pop(key, None)
            self._windows.pop(key, None)

    def is_blocked(self, key: str) -> Tuple[bool, int]:
        """Return (blocked, retry_after_seconds) without recording an attempt."""
        now = time.monotonic()
        with self._lock:
            self._prune_expired(now)
            until = self._cooldowns.get(key)
            if until is None:
                return False, 0
            if now >= until:
                self._cooldowns.pop(key, None)
                self._events.pop(key, None)
                self._windows.pop(key, None)
                return False, 0
            return True, max(1, math.ceil(until - now))

    def record(
        self,
        key: str,
        max_attempts: int,
        window_seconds: int,
        cooldown_seconds: int = 0,
    ) -> Tuple[bool, int]:
        """
        Record an event (e.g., failed login) for `key`.

        Returns (allowed, retry_after_seconds). Once `max_attempts` events are
        recorded within `window_seconds`, a cooldown is activated for
        `cooldown_seconds` (defaulting to `window_seconds` if <= 0).
        """
        if max_attempts <= 0 or window_seconds <= 0:
            return True, 0

        now = time.monotonic()
        cutoff = now - window_seconds
        effective_cooldown = cooldown_seconds if cooldown_seconds > 0 else window_seconds

        with self._lock:
            self._prune_expired(now)
            until = self._cooldowns.get(key)
            if until is not None:
                if now < until:
                    return False, max(1, math.ceil(until - now))
                self._cooldowns.pop(key, None)
                self._events.pop(key, None)
                self._windows.pop(key, None)

            bucket = self._events.get(key)
            if bucket is None:
                bucket = deque()
                self._events[key] = bucket
            self._windows[key] = window_seconds

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            bucket.append(now)
            if len(bucket) >= max_attempts:
                self._cooldowns[key] = now + effective_cooldown
                return False, max(1, math.ceil(effective_cooldown))

            return True, 0

    def check(
        self,
        key: str,
        max_attempts: int,
        window_seconds: int,
        cooldown_seconds: int = 0,
    ) -> Tuple[bool, int]:
        """
        Check cooldown and record an attempt atomically (used for registration throttling).

        Returns (allowed, retry_after_seconds). When `allowed` is False,
        the caller should return HTTP 429 with `Retry-After`.
        """
        if max_attempts <= 0 or window_seconds <= 0:
            return True, 0

        now = time.monotonic()
        cutoff = now - window_seconds
        effective_cooldown = cooldown_seconds if cooldown_seconds > 0 else window_seconds

        with self._lock:
            self._prune_expired(now)
            until = self._cooldowns.get(key)
            if until is not None:
                if now < until:
                    return False, max(1, math.ceil(until - now))
                self._cooldowns.pop(key, None)
                self._events.pop(key, None)
                self._windows.pop(key, None)

            bucket = self._events.get(key)
            if bucket is None:
                bucket = deque()
                self._events[key] = bucket
            self._windows[key] = window_seconds

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= max_attempts:
                self._cooldowns[key] = now + effective_cooldown
                return False, max(1, math.ceil(effective_cooldown))

            bucket.append(now)
            return True, 0

    def clear_key(self, key: str) -> None:
        """Clear recorded attempts and cooldown for a single key (e.g., on successful login)."""
        with self._lock:
            self._events.pop(key, None)
            self._windows.pop(key, None)
            self._cooldowns.pop(key, None)

    def reset(self) -> None:
        """Clear all recorded rate-limit buckets and cooldowns (used by tests)."""
        with self._lock:
            self._events.clear()
            self._windows.clear()
            self._cooldowns.clear()
            self._last_prune = time.monotonic()


auth_rate_limiter = SlidingWindowRateLimiter()
