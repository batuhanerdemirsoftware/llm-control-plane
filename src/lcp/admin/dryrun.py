"""Policy dry-run: what a candidate policy would have done with last week's traffic, before it is activated.

The gateway does not store prompts, so the dry-run replays what it does store for every request: the route, the
routing signals (task, prompt tokens, schema, tools, language) and the guardrail findings. For each request it
plans the models under the current and the candidate policy with the same router the gateway uses, compares
the first planned models (not the model that served the request, which includes escalations, fallbacks and cache
hits), estimates the cost of both on the stored token counts, and maps each recorded finding to the candidate's
action for that rule.
It cannot know how a different model would have answered, so cascade escalations and output checks that
depend on the new answer are outside it; the screen says so.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from lcp.policy import Policy, resolve_route
from lcp.routing import Router
from lcp.signals import Signals

_FIELD = {"topic": "topics"}  # finding rule name -> policy field, where they differ


@dataclass
class DryRun:
    """The summary shown before activation."""

    requests: int = 0
    no_route: int = 0
    no_model: int = 0
    model_changes: Counter[tuple[str, str]] = field(default_factory=Counter)
    actual_cost: Decimal = Decimal(0)
    estimated_cost: Decimal = Decimal(0)
    estimated_current: Decimal = Decimal(0)
    guardrail_changes: Counter[tuple[str, str, str]] = field(default_factory=Counter)
    newly_blocked: int = 0
    no_longer_blocked: int = 0
    cache_changes: Counter[str] = field(default_factory=Counter)
    examples: list[dict[str, Any]] = field(default_factory=list)

    @property
    def changed(self) -> int:
        """Requests whose first model would change."""
        return sum(n for (old, new), n in self.model_changes.items() if old != new)


def _signals(stored: dict[str, Any], route_task: str) -> Signals:
    return Signals(
        task=route_task if route_task not in ("auto", "classifier") else str(stored.get("task", "chat")),
        task_reason="dry-run",
        prompt_tokens=int(stored.get("prompt_tokens", 0)),
        has_schema=bool(stored.get("has_schema")),
        has_tools=bool(stored.get("has_tools")),
        language=str(stored.get("language", "en")),
        turns=int(stored.get("turns", 1)),
    )


def dry_run(rows: list[dict[str, Any]], current: Policy, candidate: Policy, router: Router) -> DryRun:
    """Compare the candidate policy with the current one over the stored requests."""
    result = DryRun()
    for row in rows:
        if not row["route"] or not row["signals"]:
            continue  # rejected before routing (bad key, unknown route): unaffected by the policy's routes
        result.requests += 1
        resolved = resolve_route(candidate, row["route"])
        old_resolved = resolve_route(current, row["route"])
        if resolved is None:
            result.no_route += 1
            continue
        name, route = resolved
        signals = _signals(row["signals"], route.task)
        reasons: list[str] = []
        plan = router.plan(route, candidate, signals, route.optimize.max_output_tokens)
        reasons.extend(plan.reasons)
        new_model = next(iter(plan.models or plan.fallback), None)
        old_model = "-"
        if old_resolved is not None:
            old_route_obj = old_resolved[1]
            old_plan = router.plan(
                old_route_obj, current, _signals(row["signals"], old_route_obj.task),
                old_route_obj.optimize.max_output_tokens,
            )  # fmt: skip
            old_model = next(iter(old_plan.models or old_plan.fallback), None) or "-"
        if new_model is None:
            result.no_model += 1
            continue
        result.model_changes[(old_model, new_model)] += 1
        result.actual_cost += Decimal(row["cost_usd"] or 0)
        expected_output = int(row["completion_tokens"] or 0) or None
        estimate = router.catalog.cost(
            new_model, signals.prompt_tokens, expected_output or route.optimize.max_output_tokens or 300
        )
        result.estimated_cost += estimate or Decimal(0)
        if old_model != "-" and old_resolved is not None:
            old_cap = old_resolved[1].optimize.max_output_tokens
            current_estimate = router.catalog.cost(old_model, signals.prompt_tokens, expected_output or old_cap or 300)
            result.estimated_current += current_estimate or Decimal(0)
        old_route = old_resolved[1] if old_resolved else None
        old_cache = "on" if old_route and (old_route.cache.exact or old_route.cache.semantic) else "off"
        new_cache = "on" if route.cache.exact or route.cache.semantic else "off"
        if old_cache != new_cache:
            result.cache_changes[f"cache {old_cache} -> {new_cache}"] += 1
        guard = candidate.effective_guardrails(route)
        was_blocked = row["status"] == "blocked"
        now_blocked = False
        for finding in row["guardrails"] or []:
            rule, old_action = finding["rule"], finding["action"]
            new = getattr(guard, _FIELD.get(rule, rule), None)
            new_action = new.value if new is not None else old_action
            if rule == "injection" and guard.injection_threshold is not None:
                score = _score(finding.get("detail", ""))
                if score is not None and score < guard.injection_threshold:
                    new_action = "allow"
            if new_action != old_action:
                result.guardrail_changes[(rule, old_action, new_action)] += 1
            now_blocked = now_blocked or new_action == "block"
        if now_blocked and not was_blocked:
            result.newly_blocked += 1
        if was_blocked and not now_blocked:
            result.no_longer_blocked += 1
        if old_model != new_model and len(result.examples) < 8:
            result.examples.append(
                {"id": row["id"], "route": name, "from": old_model, "to": new_model, "reasons": reasons[-2:]}
            )
    return result


def _score(detail: str) -> float | None:
    """The injection score recorded in a finding's detail ("score 0.80: ...")."""
    if not detail.startswith("score "):
        return None
    try:
        return float(detail[6:].split(":", 1)[0])
    except ValueError:
        return None
