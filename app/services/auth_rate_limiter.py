"""
Lightweight in-memory sliding-window rate limiter for authentication endpoints.

Protects POST /auth/login and POST /auth/register against brute-force and
abuse bursts without introducing external infrastructure dependencies.
"""

from collections import defaultdict, deque
import math
import threading
import time
from typing import Deque, Dict, Tuple


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window counter keyed by arbitrary string identifiers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: Dict[str, Deque[float]] = defaultdict(deque)

    def check(
        self,
        key: str,
        max_attempts: int,
        window_seconds: int,
    ) -> Tuple[bool, int]:
        """
        Record an attempt for `key`.

        Returns (allowed, retry_after_seconds). When `allowed` is False,
        the request is NOT added to the window and `retry_after_seconds >= 1`.
        """
        if max_attempts <= 0 or window_seconds <= 0:
            return True, 0

        now = time.monotonic()
        cutoff = now - window_seconds

        with self._lock:
            bucket = self._events[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= max_attempts:
                retry_after = max(1, math.ceil(window_seconds - (now - bucket[0])))
                return False, retry_after

            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        """Clear all recorded rate-limit buckets (used by tests)."""
        with self._lock:
            self._events.clear()


auth_rate_limiter = SlidingWindowRateLimiter()
