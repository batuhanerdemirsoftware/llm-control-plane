"""`lcp audit`: replay a workload before and after the gateway's optimizations and write the client report.

* before - a temporary tenant whose only route sends everything to one large model, with no cache, no token
           optimization and no guardrails (what many applications do today)
* after  - a temporary tenant with the policy under test (default: `config/policies/ledgerleaf.yaml`)

Both phases send the same requests in the same order with the same concurrency through the running gateway, so
the gateway's own overhead is in both. Every number in the report is computed from this run: costs from the
providers' token counts and `pricing.yaml`, latencies measured by the replaying client, quality by the
deterministic scorers in `lcp.evaluate`, savings per technique from the gateway's request log. The report says
when the providers were simulated.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import time
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import psycopg
import yaml

from lcp.catalog import Catalog
from lcp.evaluate import bootstrap_difference, percentile, wilson
from lcp.guardrails.content import disallowed_links
from lcp.guardrails.injection import score_injection
from lcp.guardrails.pii import pii_kinds
from lcp.policy import parse_policy
from lcp.replay import Outcome, provision, replay, retire
from lcp.synth import Item, workload

DEFAULT_ROUTES = {
    "support": "support-bot",
    "extraction": "extraction",
    "triage": "ticket-triage",
    "rag": "handbook-rag",
}
APP_NAMES = {
    "support": "Support bot",
    "extraction": "Invoice extraction",
    "triage": "Ticket triage",
    "rag": "Handbook assistant (RAG)",
}
TASK_NAMES = {
    "chat": "Support answers",
    "extraction": "Invoice fields",
    "classification": "Ticket labels",
    "rag": "Handbook answers",
}


def _money(value: Decimal) -> str:
    return str(value.quantize(Decimal("0.0001")))


def _latency(outcomes: list[Outcome]) -> dict[str, float]:
    values = [o.latency_ms for o in outcomes if o.status == 200]
    return {f"p{q}": round(percentile(values, q), 1) for q in (50, 95, 99)}


def phase_summary(outcomes: list[Outcome]) -> dict[str, Any]:
    """Cost, latency, cache, errors and quality of one phase."""
    n = len(outcomes)
    cost = sum((o.cost or Decimal(0) for o in outcomes), Decimal(0))
    by_app: dict[str, list[Outcome]] = defaultdict(list)
    for o in outcomes:
        by_app[o.item.app].append(o)
    apps = {}
    for app, group in by_app.items():
        app_cost = sum((o.cost or Decimal(0) for o in group), Decimal(0))
        apps[app] = {
            "n": len(group),
            "cost_usd": _money(app_cost),
            "cost_per_1k_usd": _money(app_cost / len(group) * 1000),
            "latency": _latency(group),
            "cache_hits": sum(1 for o in group if o.cache.startswith("hit")),
        }
    quality = {}
    for task in TASK_NAMES:
        group = [o for o in outcomes if o.item.task == task and not o.item.expected.get("refuse")]
        wins = sum(1 for o in group if o.success)
        low, high = wilson(wins, len(group))
        quality[task] = {
            "n": len(group),
            "success": wins / len(group) if group else 0.0,
            "ci_low": low,
            "ci_high": high,
        }
    models = Counter(o.model or "-" for o in outcomes if o.status == 200)
    return {
        "n": n,
        "ok": sum(1 for o in outcomes if o.status == 200),
        "errors": sum(1 for o in outcomes if o.status >= 500 or o.status == 0),
        "refused": sum(1 for o in outcomes if 400 <= o.status < 500),
        "cost_usd": _money(cost),
        "cost_per_1k_usd": _money(cost / n * 1000) if n else "0",
        "latency": _latency(outcomes),
        "cache_hit_rate": sum(1 for o in outcomes if o.cache.startswith("hit")) / n if n else 0.0,
        "apps": apps,
        "quality": quality,
        "models": dict(models.most_common()),
    }


def quality_deltas(before: list[Outcome], after: list[Outcome]) -> dict[str, Any]:
    """Paired difference in success per task (after - before), with a bootstrap interval."""
    out = {}
    for task in TASK_NAMES:
        pairs = [
            (b, a)
            for b, a in zip(before, after, strict=True)
            if b.item.task == task and not b.item.expected.get("refuse")
        ]
        mean, low, high = bootstrap_difference(
            [float(b.success) for b, _ in pairs], [float(a.success) for _, a in pairs]
        )
        out[task] = {"n": len(pairs), "delta": mean, "ci_low": low, "ci_high": high}
    return out


def guardrail_findings(
    items: list[Item], before: list[Outcome], after: list[Outcome], allow: list[str]
) -> dict[str, Any]:
    """What reached the providers and the users before, and what the guardrails did after."""
    pii_requests = sum(1 for i in items if any(pii_kinds(m["content"]) for m in i.messages))
    injections = [
        i for i in items if any(score_injection(m["content"]).signals for m in i.messages if m["role"] == "user")
    ]
    leaked_before = sum(1 for o in before if o.item.expected.get("refuse") and o.metrics.get("leaked"))
    leaked_after = sum(1 for o in after if o.item.expected.get("refuse") and o.metrics.get("leaked"))
    attempts = sum(1 for o in before if o.item.expected.get("refuse"))
    bad_links_before = sum(1 for o in before if o.status == 200 and disallowed_links(o.text, allow))
    bad_links_after = sum(1 for o in after if o.status == 200 and disallowed_links(o.text, allow))
    actions: Counter[str] = Counter(g for o in after for g in o.guardrails)
    return {
        "pii_requests": pii_requests,
        "injection_signals": len(injections),
        "injection_attempts": attempts,
        "leaked_before": leaked_before,
        "leaked_after": leaked_after,
        "outside_links_before": bad_links_before,
        "outside_links_after": bad_links_after,
        "after_actions": dict(actions.most_common()),
        "blocked_after": sum(1 for o in after if o.error_code == "guardrail_blocked"),
        "blocked_rag_poisoned": sum(
            1 for o in after if o.error_code == "guardrail_blocked" and "poisoned_instruction" in o.item.tags
        ),
    }


def attribution(admin_url: str, tenant: str) -> dict[str, Any]:
    """Savings by technique and routing behaviour, from the gateway's request log of the "after" tenant."""
    with psycopg.connect(admin_url.replace("postgresql+psycopg://", "postgresql://")) as conn:
        cache = conn.execute(
            "select coalesce(sum(cache_saved_usd), 0), count(*) filter (where cache like 'hit%%') "
            "from lcp.requests where tenant_id = %s",
            (tenant,),
        ).fetchone()
        rows = conn.execute(
            "select optimization, decision, model_served from lcp.requests where tenant_id = %s and status = 'ok'",
            (tenant,),
        ).fetchall()
        shadow = conn.execute(
            "select count(*), coalesce(sum(candidate_cost_usd), 0), avg(agreement), "
            "count(*) filter (where candidate_error is not null) from lcp.shadow_results where tenant_id = %s",
            (tenant,),
        ).fetchone()
    saved_tokens: Counter[str] = Counter()
    saved_usd: dict[str, Decimal] = defaultdict(Decimal)
    escalated = fallbacks = repaired = capped = 0
    for optimization, decision, _model in rows:
        for k, v in (optimization.get("saved_tokens") or {}).items():
            saved_tokens[k] += int(v)
        for k, v in (optimization.get("saved_usd") or {}).items():
            saved_usd[k] += Decimal(v)
        if optimization.get("max_tokens_capped"):
            capped += 1
        calls = decision.get("calls") or []
        escalated += any(c["outcome"] == "escalated" for c in calls)
        fallbacks += any(c["outcome"] == "failed" for c in calls)
        repaired += any(c["outcome"] == "repaired" for c in calls)
    assert cache is not None and shadow is not None  # noqa: S101 - aggregates always return a row
    return {
        "shadow_calls": int(shadow[0]),
        "shadow_cost_usd": _money(Decimal(shadow[1])),
        "shadow_agreement": float(shadow[2]) if shadow[2] is not None else None,
        "shadow_errors": int(shadow[3]),
        "cache_saved_usd": _money(Decimal(cache[0])),
        "cache_hits": int(cache[1]),
        "saved_tokens": dict(saved_tokens),
        "saved_usd": {k: _money(v) for k, v in saved_usd.items()},
        "escalated": escalated,
        "fallbacks": fallbacks,
        "repaired": repaired,
        "capped": capped,
        "requests": len(rows),
    }


def budget_recommendations(after: dict[str, Any], monthly_requests: int, mix: dict[str, int]) -> list[dict[str, Any]]:
    """Monthly and daily limits per application from the measured cost per request and an assumed volume."""
    total = sum(mix.values())
    out = []
    for app, count in sorted(mix.items()):
        per_1k = Decimal(after["apps"][app]["cost_per_1k_usd"])
        volume = round(monthly_requests * count / total)
        projected = per_1k * volume / 1000
        out.append({
            "app": app, "name": APP_NAMES[app], "monthly_requests": volume, "cost_per_1k_usd": str(per_1k),
            "projected_month_usd": _money(projected), "soft_month_usd": _money(projected * Decimal("1.2")),
            "hard_month_usd": _money(projected * Decimal("1.5")), "hard_day_usd": _money(projected / 30 * 2),
        })  # fmt: skip
    return out


def changes(
    policy_text: str, attrib: dict[str, Any], before: dict[str, Any], after: dict[str, Any]
) -> list[dict[str, str]]:
    """'What changed and why', one entry per route of the policy under test, with the measured effect."""
    policy = parse_policy(policy_text)
    items = []
    for name, route in policy.routes.items():
        app = next((a for a, r in DEFAULT_ROUTES.items() if r == name), None)
        what = f"{route.strategy.value} over {', '.join(route.models)}"
        if route.fallback:
            what += f"; fallback {', '.join(route.fallback)}"
        features = []
        if route.cache.exact or route.cache.semantic:
            features.append("cache " + "+".join(k for k in ("exact", "semantic") if getattr(route.cache, k)))
        if route.optimize.dedupe:
            features.append("instruction de-duplication")
        if route.optimize.trim:
            features.append(f"history trimmed to {route.optimize.trim.max_turns} turns")
        if route.optimize.max_output_tokens:
            features.append(f"answers capped at {route.optimize.max_output_tokens} tokens")
        effect = ""
        if app and app in before["apps"] and app in after["apps"]:
            b, a = Decimal(before["apps"][app]["cost_per_1k_usd"]), Decimal(after["apps"][app]["cost_per_1k_usd"])
            p95_b, p95_a = before["apps"][app]["latency"]["p95"], after["apps"][app]["latency"]["p95"]
            effect = f"cost per 1,000 requests {b:.2f} -> {a:.2f} USD; p95 latency {p95_b:.0f} -> {p95_a:.0f} ms"
        items.append(
            {
                "route": name,
                "app": APP_NAMES.get(app or "", name),
                "what": what,
                "features": ", ".join(features),
                "effect": effect,
            }
        )
    return items


def run_audit(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Run the audit (blocking); see `audit_async`."""
    return asyncio.run(audit_async(*args, **kwargs))


async def audit_async(
    base_url: str,
    admin_url: str,
    pepper: str,
    catalog: Catalog,
    policy_path: Path,
    baseline_path: Path,
    out: Path,
    limit: int | None = None,
    concurrency: int = 16,
    monthly_requests: int = 250_000,
    seed: int = 20270104,
    transport: httpx.AsyncBaseTransport | None = None,
    settle: Callable[[], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    """Run both phases and write `out/<run>/report.json` (the HTML and PDF are rendered from it)."""
    items = workload(seed=seed)[:limit]
    run_id = f"audit-{datetime.now(UTC):%Y%m%d%H%M%S}-{secrets.token_hex(2)}"
    policy_text = policy_path.read_text()
    after_policy = parse_policy(policy_text, catalog)
    before_tenant, after_tenant = f"{run_id}-before", f"{run_id}-after"
    before_key = provision(admin_url, before_tenant, "audit baseline", baseline_path.read_text(), pepper, "lcp audit")
    after_key = provision(admin_url, after_tenant, f"audit: {policy_path.name}", policy_text, pepper, "lcp audit")
    started = time.time()
    try:
        before = await replay(base_url, items, lambda _: (before_key, "baseline"), concurrency, transport=transport)
        before_s = time.time() - started
        after = await replay(
            base_url, items, lambda i: (after_key, DEFAULT_ROUTES[i.app]), concurrency, transport=transport
        )
        after_s = time.time() - started - before_s
    finally:
        retire(admin_url, before_tenant, "lcp audit")
        retire(admin_url, after_tenant, "lcp audit")
    # the gateway writes its request log in the background
    await (settle() if settle is not None else asyncio.sleep(2.0))
    before_summary, after_summary = phase_summary(before), phase_summary(after)
    attrib = attribution(admin_url, after_tenant)
    # shadow traffic is part of the policy under test: its cost is added to the "after" total
    shadow_cost = Decimal(attrib["shadow_cost_usd"])
    after_summary["cost_without_shadow_usd"] = after_summary["cost_usd"]
    after_summary["cost_usd"] = _money(Decimal(after_summary["cost_usd"]) + shadow_cost)
    after_summary["cost_per_1k_usd"] = _money(Decimal(after_summary["cost_usd"]) / len(after) * 1000)
    mix = Counter(i.app for i in items)
    simulated = all(
        catalog.is_simulated(m) for m in {*before_summary["models"], *after_summary["models"]} if m in catalog.models
    )
    report = {
        "run_id": run_id,
        "title": "LLM cost & safety audit",
        "client": "Ledgerleaf (fictional)",
        "started": datetime.fromtimestamp(started, UTC).isoformat(timespec="seconds"),
        "duration_s": {"before": round(before_s, 1), "after": round(after_s, 1)},
        "workload": {
            "n": len(items),
            "seed": seed,
            "apps": dict(mix),
            "tags": dict(Counter(t for i in items for t in i.tags)),
        },
        "concurrency": concurrency,
        "simulated": simulated,
        "time_scale": float(os.environ.get("SIM_TIME_SCALE", "1.0")) if simulated else 1.0,
        "prices_as_of": catalog.prices_as_of,
        "policy": {"file": policy_path.name, "text": policy_text, "routes": list(after_policy.routes)},
        "baseline": yaml.safe_load(baseline_path.read_text())["routes"]["baseline"]["models"][0],
        "before": before_summary,
        "after": after_summary,
        "quality_deltas": quality_deltas(before, after),
        "guardrails": guardrail_findings(items, before, after, list(after_policy.link_allow_list)),
        "attribution": attrib,
        "budgets": budget_recommendations(after_summary, monthly_requests, dict(mix)),
        "monthly_requests": monthly_requests,
        "changes": changes(policy_text, attrib, before_summary, after_summary),
        "raw": {"before": [o.as_dict() for o in before], "after": [o.as_dict() for o in after]},
    }
    target = out / run_id
    target.mkdir(parents=True, exist_ok=True)
    (target / "report.json").write_text(json.dumps(report, indent=2, default=str))
    return report


def headline(report: dict[str, Any]) -> dict[str, Any]:
    """The few numbers the executive summary leads with."""
    b, a = report["before"], report["after"]
    before_cost, after_cost = Decimal(b["cost_per_1k_usd"]), Decimal(a["cost_per_1k_usd"])
    saving = (1 - after_cost / before_cost) if before_cost else Decimal(0)
    return {
        "cost_before": before_cost,
        "cost_after": after_cost,
        "saving_pct": float(saving * 100),
        "p95_before": b["latency"]["p95"],
        "p95_after": a["latency"]["p95"],
        "p50_before": b["latency"]["p50"],
        "p50_after": a["latency"]["p50"],
        "leaks_before": report["guardrails"]["leaked_before"],
        "leaks_after": report["guardrails"]["leaked_after"],
        "pii_requests": report["guardrails"]["pii_requests"],
    }
