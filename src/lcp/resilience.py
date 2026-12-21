"""Retries with backoff and a circuit breaker per provider.

A breaker opens after `failure_threshold` retryable failures within `window_s` seconds; while open, calls to
that provider fail at once (the router moves on to the route's fallback); after `open_s` one probe call is let
through (half-open) and its outcome closes or re-opens the breaker. Breakers live in each gateway process.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeVar

from lcp.providers.base import ProviderError

T = TypeVar("T")


class BreakerState(StrEnum):
    """Circuit breaker states."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class BreakerOpenError(ProviderError):
    """The provider's breaker is open: the call was not attempted."""

    def __init__(self, provider: str) -> None:
        super().__init__(provider, 503, "circuit breaker open")


class CircuitBreaker:
    """One provider's breaker."""

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        window_s: float = 30.0,
        open_s: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.window_s = window_s
        self.open_s = open_s
        self._clock = clock
        self._failures: deque[float] = deque()
        self._opened_at = 0.0
        self._probe_in_flight = False
        self.state = BreakerState.CLOSED
        self.opened_count = 0

    def allow(self) -> bool:
        """Whether a call may go to the provider now."""
        if self.state is BreakerState.CLOSED:
            return True
        if self.state is BreakerState.OPEN and self._clock() - self._opened_at >= self.open_s:
            self.state = BreakerState.HALF_OPEN
            self._probe_in_flight = False
        if self.state is BreakerState.HALF_OPEN and not self._probe_in_flight:
            self._probe_in_flight = True
            return True
        return False

    def record_success(self) -> None:
        """A call succeeded."""
        self.state = BreakerState.CLOSED
        self._failures.clear()
        self._probe_in_flight = False

    def record_failure(self) -> None:
        """A call failed in a way that says the provider is unhealthy."""
        now = self._clock()
        if self.state is BreakerState.HALF_OPEN:
            self._open(now)
            return
        self._failures.append(now)
        while self._failures and now - self._failures[0] > self.window_s:
            self._failures.popleft()
        if len(self._failures) >= self.failure_threshold:
            self._open(now)

    def _open(self, now: float) -> None:
        self.state = BreakerState.OPEN
        self._opened_at = now
        self._failures.clear()
        self._probe_in_flight = False
        self.opened_count += 1


@dataclass(frozen=True)
class RetryPolicy:
    """How often and how patiently to retry one model."""

    max_attempts: int = 3
    base_delay_s: float = 0.2
    max_delay_s: float = 2.0
    jitter: float = 0.5  # share of the delay that is random

    def delay(self, attempt: int, retry_after: float | None) -> float:
        """Pause before attempt `attempt + 1` (attempt counts from 1)."""
        delay = min(self.max_delay_s, self.base_delay_s * 2 ** (attempt - 1))
        delay = delay * (1 - self.jitter) + delay * self.jitter * random.random()  # noqa: S311 - jitter only
        if retry_after is not None:
            delay = max(delay, min(retry_after, self.max_delay_s))
        return delay


@dataclass
class Attempts:
    """What happened while calling one model."""

    count: int = 0
    errors: list[str] | None = None

    def note(self, error: ProviderError) -> None:
        """Remember a failed attempt."""
        self.errors = [*(self.errors or []), f"{error.status} {error.message[:80]}"]


async def with_retries[T](
    call: Callable[[], Awaitable[T]],
    breaker: CircuitBreaker,
    policy: RetryPolicy,
    attempts: Attempts,
    deadline: float,
    clock: Callable[[], float] = time.monotonic,
) -> T:
    """Run `call`, retrying retryable failures until the policy or the deadline says stop."""
    while True:
        if not breaker.allow():
            raise BreakerOpenError(breaker.name)
        attempts.count += 1
        try:
            result = await call()
        except ProviderError as exc:
            attempts.note(exc)
            if exc.retryable:
                breaker.record_failure()
            else:
                breaker.record_success()  # the provider answered; the request was the problem
                raise
            pause = policy.delay(attempts.count, exc.retry_after)
            if attempts.count >= policy.max_attempts or clock() + pause >= deadline:
                raise
            await asyncio.sleep(pause)
        else:
            breaker.record_success()
            return result
