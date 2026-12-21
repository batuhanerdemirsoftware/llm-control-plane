"""Token-bucket rate limits per API key and per tenant, and a concurrency cap per key.

The buckets live in each gateway process: with N replicas the effective limit is N times the configured one
(see ARCHITECTURE.md; budgets, which must hold across replicas, are enforced in PostgreSQL instead).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Bucket:
    """A token bucket refilled continuously."""

    capacity: float
    rate_per_s: float
    tokens: float
    updated: float

    def take(self, now: float) -> float:
        """Take one token; return 0 if taken, else the seconds until one is available."""
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate_per_s)
        self.updated = now
        if self.tokens >= 1:
            self.tokens -= 1
            return 0.0
        return (1 - self.tokens) / self.rate_per_s


class RateLimiter:
    """Requests-per-minute buckets keyed by a string ("key:abc", "tenant:x")."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, max_buckets: int = 100_000) -> None:
        self._clock = clock
        self._buckets: dict[str, Bucket] = {}
        self._max = max_buckets
        self._in_flight: dict[str, int] = {}

    def check(self, key: str, rpm: int) -> float:
        """0 if the request may proceed, else the seconds to wait (for Retry-After)."""
        now = self._clock()
        bucket = self._buckets.get(key)
        if bucket is None or bucket.capacity != rpm:
            if len(self._buckets) >= self._max:
                self._buckets.clear()
            bucket = Bucket(float(rpm), rpm / 60.0, float(rpm), now)
            self._buckets[key] = bucket
        return bucket.take(now)

    def peek(self, key: str, rpm: int) -> float:
        """Like `check`, without taking a token: 0 if a token is available, else the seconds to wait."""
        bucket = self._buckets.get(key)
        if bucket is None or bucket.capacity != rpm:
            return 0.0
        now = self._clock()
        tokens = min(bucket.capacity, bucket.tokens + (now - bucket.updated) * bucket.rate_per_s)
        return 0.0 if tokens >= 1 else (1 - tokens) / bucket.rate_per_s

    def acquire(self, key: str, limit: int) -> bool:
        """Start a request for this key if fewer than `limit` are in flight."""
        if self._in_flight.get(key, 0) >= limit:
            return False
        self._in_flight[key] = self._in_flight.get(key, 0) + 1
        return True

    def release(self, key: str) -> None:
        """A request of this key has finished."""
        left = self._in_flight.get(key, 1) - 1
        if left <= 0:
            self._in_flight.pop(key, None)
        else:
            self._in_flight[key] = left
