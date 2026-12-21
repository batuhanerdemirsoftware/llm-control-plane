"""Budgets per tenant, team and API key: daily or monthly, in USD or tokens, with soft and hard limits.

Before a call the gateway reserves the call's worst case (prompt estimate plus the output cap) on every budget
that applies, in one database round trip that locks each budget's usage row; a budget whose hard limit would be
crossed rejects the call with HTTP 429 `budget_exceeded` and nothing is reserved. After the call the reservation
is replaced by the actual cost. A soft limit reached means: alert once per period and route to the route's
cheaper `downgrade_to` model. Reservations expire after `reservation_ttl_s`, so a crashed gateway cannot hold
a budget forever. Periods are calendar days and months in UTC.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from lcp.store import BudgetRecord, Store

DEFAULT_OUTPUT_ESTIMATE = 512


def period_start(period: str, now: datetime) -> datetime:
    """Start of the UTC day or month containing `now`."""
    now = now.astimezone(UTC)
    if period == "day":
        return now.replace(hour=0, minute=0, second=0, microsecond=0)
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def period_end(period: str, start: datetime) -> datetime:
    """End (exclusive) of the period starting at `start`."""
    if period == "day":
        return start + timedelta(days=1)
    return (start.replace(day=28) + timedelta(days=4)).replace(day=1)


def applicable(budgets: list[BudgetRecord], team_id: str | None, key_id: str) -> list[BudgetRecord]:
    """The budgets that cover a request from this key."""
    out = []
    for b in budgets:
        if (
            b.scope == "tenant"
            or (b.scope == "team" and b.scope_id == team_id)
            or (b.scope == "key" and b.scope_id == key_id)
        ):
            out.append(b)
    return out


def amount(budget: BudgetRecord, cost: Decimal, tokens: int) -> Decimal:
    """What a call counts against this budget."""
    return cost if budget.metric == "usd" else Decimal(tokens)


@dataclass
class Reservation:
    """Budgets held for one request."""

    id: uuid.UUID
    budgets: list[BudgetRecord]
    periods: list[datetime]
    soft_hit: list[BudgetRecord] = field(default_factory=list)
    settled: bool = False


class BudgetExceededError(Exception):
    """A hard limit would be crossed."""

    def __init__(self, budget: BudgetRecord, used: Decimal | None) -> None:
        unit = "USD" if budget.metric == "usd" else "tokens"
        super().__init__(
            f"{budget.period}ly {unit} budget of {budget.scope} '{budget.scope_id}' is exhausted "
            f"(hard limit {budget.hard_limit} {unit})"
        )
        self.budget = budget
        self.used = used


class Budgets:
    """Reserve and settle budget amounts."""

    def __init__(self, store: Store, ttl_s: int) -> None:
        self.store = store
        self.ttl_s = ttl_s

    async def soft_limits_hit(self, budgets: list[BudgetRecord], now: datetime) -> list[BudgetRecord]:
        """Budgets whose settled usage has reached the soft limit."""
        with_soft = [b for b in budgets if b.soft_limit is not None]
        if not with_soft:
            return []
        used = await self.store.budget_used([(b.id, period_start(b.period, now)) for b in with_soft])
        return [b for b in with_soft if b.soft_limit is not None and used.get(b.id, Decimal(0)) >= b.soft_limit]

    async def reserve(self, budgets: list[BudgetRecord], cost: Decimal, tokens: int, now: datetime) -> Reservation:
        """Reserve the estimate on every budget, or raise `BudgetExceededError`."""
        reservation = Reservation(uuid.uuid4(), budgets, [period_start(b.period, now) for b in budgets])
        if not budgets:
            return reservation
        failed = await self.store.reserve(
            reservation.id,
            [b.id for b in budgets],
            reservation.periods,
            [amount(b, cost, tokens) for b in budgets],
            [b.hard_limit for b in budgets],
            self.ttl_s,
        )
        if failed:
            budget = budgets[failed - 1]
            used = await self.store.budget_used([(budget.id, reservation.periods[failed - 1])])
            raise BudgetExceededError(budget, used.get(budget.id))
        return reservation

    async def settle(self, reservation: Reservation, cost: Decimal, tokens: int) -> None:
        """Replace the reservation with the actual amounts (once)."""
        if reservation.settled or not reservation.budgets:
            reservation.settled = True
            return
        reservation.settled = True
        await self.store.settle(
            reservation.id,
            [b.id for b in reservation.budgets],
            reservation.periods,
            [amount(b, cost, tokens) for b in reservation.budgets],
        )


@dataclass(frozen=True)
class Forecast:
    """Where a budget is heading at the current burn rate."""

    used: Decimal
    rate_per_day: Decimal
    projected: Decimal
    exhausted_at: datetime | None


def forecast(
    used: Decimal, last_24h: Decimal, start: datetime, end: datetime, hard: Decimal | None, now: datetime
) -> Forecast:
    """Project the period's total from the last 24 hours' spend (or the period so far, if younger)."""
    elapsed_days = Decimal(max((now - start).total_seconds(), 60) / 86400)
    rate = last_24h if elapsed_days >= 1 else used / elapsed_days
    remaining_days = Decimal(max((end - now).total_seconds(), 0) / 86400)
    projected = used + rate * remaining_days
    exhausted = None
    if hard is not None and rate > 0:
        if used >= hard:
            exhausted = now
        else:
            days = (hard - used) / rate
            # compare in days first: a tiny rate gives a date past datetime's range
            exhausted = now + timedelta(days=float(days)) if days < remaining_days else None
    return Forecast(used, rate, projected, exhausted)
