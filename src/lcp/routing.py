"""Choose the models for a request and explain why.

Strategies:

* pinned   - the route's one model.
* cheapest - the cheapest model (estimated cost of this request) whose benchmark quality for the request's task
             reaches the route's `min_quality`; quality comes from the latest `lcp bench` run.
* fastest  - the model with the lowest median latency the gateway has observed recently (at least 20 calls),
             among those that reach `min_quality` when it is set.
* cascade  - try the models in order; move on when the answer fails a check (`lcp.cascade`).

Every strategy first drops models that cannot serve the request (provider disabled or not allowed for the tenant,
context too small, tools needed but not supported) and keeps the route's `fallback` list for provider failures.
The reasons end up in the request log, the response header `x-lcp-route-reason` and the admin UI.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from decimal import Decimal

from lcp.catalog import Catalog
from lcp.policy import CascadeConfig, Policy, Route, Strategy
from lcp.signals import Signals

EXPECTED_OUTPUT_TOKENS = 300
MIN_LATENCY_SAMPLES = 20


@dataclass(frozen=True)
class QualityScore:
    """A model's benchmark score for one task."""

    score: float
    ci_low: float
    ci_high: float
    n: int


class QualityBook:
    """Latest benchmark scores per (model, task)."""

    def __init__(self, scores: dict[tuple[str, str], QualityScore] | None = None) -> None:
        self.scores = scores or {}

    def get(self, model: str, task: str) -> QualityScore | None:
        """The score, if the model was benchmarked on the task."""
        return self.scores.get((model, task))


class LatencyBook:
    """Recent latencies observed per model (in this gateway process)."""

    def __init__(self, window: int = 200) -> None:
        self.window = window
        self.samples: dict[str, deque[float]] = {}

    def observe(self, model: str, latency_ms: float) -> None:
        """Record one successful call's latency."""
        self.samples.setdefault(model, deque(maxlen=self.window)).append(latency_ms)

    def p50(self, model: str) -> float | None:
        """Median latency, if there are enough samples."""
        values = self.samples.get(model)
        if not values or len(values) < MIN_LATENCY_SAMPLES:
            return None
        ordered = sorted(values)
        return ordered[len(ordered) // 2]


@dataclass
class Plan:
    """The models to try, in order, and the reasons."""

    strategy: str
    models: list[str]
    fallback: list[str]
    reasons: list[str] = field(default_factory=list)
    cascade: CascadeConfig | None = None
    downgraded: bool = False

    @property
    def summary(self) -> str:
        """One line for headers and the UI (before the call: the first model to try)."""
        return self.summary_for(self.models[0] if self.models else "nothing")

    def summary_for(self, model: str) -> str:
        """One line naming the model that answered and the last reasons."""
        return f"{model}: " + "; ".join(self.reasons[-2:]) if self.reasons else model

    def as_dict(self) -> dict[str, object]:
        """For the request log."""
        return {
            "strategy": self.strategy,
            "models": self.models,
            "fallback": self.fallback,
            "reasons": self.reasons,
            "downgraded": self.downgraded,
        }


def _money(value: Decimal | None) -> str:
    return "unpriced" if value is None else f"${value:.6f}"


class Router:
    """Builds a `Plan` from a route, the request's signals and what the gateway knows about models."""

    def __init__(self, catalog: Catalog, quality: QualityBook, latency: LatencyBook) -> None:
        self.catalog = catalog
        self.quality = quality
        self.latency = latency

    def usable(self, names: tuple[str, ...], policy: Policy, signals: Signals, reasons: list[str]) -> list[str]:
        """The models that can serve this request; the others are listed in `reasons`."""
        out = []
        for name in names:
            model = self.catalog.model(name)
            if model is None or not self.catalog.available(name):
                reasons.append(f"{name} skipped: provider not available")
            elif policy.allowed_providers and model.provider not in policy.allowed_providers:
                reasons.append(f"{name} skipped: provider {model.provider} not allowed for this tenant")
            elif model.context < signals.prompt_tokens:
                reasons.append(f"{name} skipped: context {model.context} < {signals.prompt_tokens} prompt tokens")
            elif signals.has_tools and not model.supports("tools"):
                reasons.append(f"{name} skipped: no tool support")
            elif name not in out:
                out.append(name)
        return out

    def estimate(self, name: str, signals: Signals, max_tokens: int | None) -> Decimal | None:
        """Estimated cost of this request on a model."""
        return self.catalog.cost(name, signals.prompt_tokens, max_tokens or EXPECTED_OUTPUT_TOKENS)

    def plan(
        self,
        route: Route,
        policy: Policy,
        signals: Signals,
        max_tokens: int | None,
        downgrade: str | None = None,
    ) -> Plan:
        """Decide."""
        reasons: list[str] = [f"task {signals.task} ({signals.task_reason})"]
        candidates = self.usable(route.models, policy, signals, reasons)
        fallback = [m for m in self.usable(route.fallback, policy, signals, reasons) if m not in candidates]
        plan = Plan(route.strategy.value, candidates, fallback, reasons)

        if downgrade is not None:
            target = self.usable((route.downgrade_to,), policy, signals, reasons) if route.downgrade_to else []
            if target:
                plan.models = target
                plan.fallback = [m for m in candidates + fallback if m != target[0]]
                plan.strategy = "downgrade"
                plan.downgraded = True
                reasons.append(f"soft budget limit reached ({downgrade}): downgraded to {target[0]}")
                return plan
            reasons.append("soft budget limit reached, but the route has no usable downgrade_to model")

        if not candidates:
            plan.models = fallback[:1]
            plan.fallback = fallback[1:]
            reasons.append("no route model can serve this request; using the fallback list")
            return plan

        if route.strategy is Strategy.PINNED:
            reasons.append(f"pinned to {candidates[0]}")
        elif route.strategy is Strategy.CASCADE:
            plan.cascade = route.cascade
            reasons.append(
                "cascade: " + " -> ".join(candidates) + f" (escalate on {', '.join(route.cascade.escalate_on)})"
            )
        elif route.strategy is Strategy.CHEAPEST:
            self._cheapest(plan, route, signals, max_tokens)
        elif route.strategy is Strategy.FASTEST:
            self._fastest(plan, route, signals)
        return plan

    def _meets_floor(self, name: str, route: Route, task: str) -> tuple[bool, str]:
        floor = route.quality_floor(task)
        if floor is None:
            return True, "no quality floor"
        score = self.quality.get(name, task)
        if score is None:
            return False, "not benchmarked"
        return (
            score.score >= floor,
            f"quality {score.score:.2f} (95% CI {score.ci_low:.2f}-{score.ci_high:.2f}, n={score.n})",
        )

    def _cheapest(self, plan: Plan, route: Route, signals: Signals, max_tokens: int | None) -> None:
        floor = route.quality_floor(signals.task)
        rows = []
        for name in plan.models:
            ok, why = self._meets_floor(name, route, signals.task)
            cost = self.estimate(name, signals, max_tokens)
            rows.append((name, ok, why, cost))
        qualified = sorted(
            (r for r in rows if r[1] and r[3] is not None), key=lambda r: (r[3], plan.models.index(r[0]))
        )
        if not qualified:
            plan.reasons.append(
                f"no model has benchmark quality >= {floor} for {signals.task} with a price; using route order"
            )
            return
        best = qualified[0]
        others = ", ".join(f"{n} {_money(c)} ({w})" for n, ok, w, c in rows if n != best[0])
        plan.models = [best[0]] + [r[0] for r in qualified[1:]] + [r[0] for r in rows if r not in qualified]
        floor_text = f">= {floor}" if floor is not None else "(no floor)"
        plan.reasons.append(
            f"cheapest with {signals.task} quality {floor_text}: {best[0]} est. {_money(best[3])}, {best[2]}"
            + (f"; others: {others}" if others else "")
        )

    def _fastest(self, plan: Plan, route: Route, signals: Signals) -> None:
        rows = []
        for name in plan.models:
            ok, why = self._meets_floor(name, route, signals.task)
            rows.append((name, ok, why, self.latency.p50(name)))
        measured = sorted((r for r in rows if r[1] and r[3] is not None), key=lambda r: r[3] or 0.0)
        if not measured:
            plan.reasons.append("no recent latency data for qualifying models; using route order")
            return
        best = measured[0]
        plan.models = [best[0]] + [r[0] for r in rows if r[0] != best[0]]
        plan.reasons.append(f"fastest: {best[0]} p50 {best[3]:.0f} ms over the last calls ({best[2]})")
