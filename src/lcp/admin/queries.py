"""Read models for the admin UI: one function per screen, each a few SQL statements over the request log."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from psycopg import AsyncConnection
from psycopg.rows import DictRow

from lcp.budgets import forecast, period_end, period_start

WINDOWS = {"1h": timedelta(hours=1), "24h": timedelta(hours=24), "7d": timedelta(days=7), "30d": timedelta(days=30)}
Conn = AsyncConnection[DictRow]


async def _all(conn: Conn, sql: str, *params: Any) -> list[dict[str, Any]]:
    cur = await conn.execute(sql, params)
    return [dict(r) for r in await cur.fetchall()]


async def _one(conn: Conn, sql: str, *params: Any) -> dict[str, Any]:
    cur = await conn.execute(sql, params)
    row = await cur.fetchone()
    return dict(row) if row else {}


async def tenants(conn: Conn) -> list[dict[str, Any]]:
    """Every tenant (the caller filters by grants)."""
    return await _all(
        conn, "select id, name from lcp.tenants where id not like 'audit-%%' and id not like 'bench-%%' order by name"
    )


_GROUPED = """
select {key} as key, count(*) as requests,
       coalesce(sum(cost_usd), 0) as cost,
       coalesce(sum(prompt_tokens + completion_tokens), 0) as tokens,
       percentile_cont(0.95) within group (order by latency_ms) filter (where status = 'ok') as p95,
       avg((status = 'error')::int) as error_rate,
       avg((cache like 'hit%%')::int) as cache_rate,
       count(*) filter (where status = 'blocked') as blocked
from lcp.requests where tenant_id = %s and at >= %s and not shadow
group by 1 order by cost desc nulls last, requests desc
"""


async def dashboard(conn: Conn, tenant: str, window: str) -> dict[str, Any]:
    """Totals, per-model, per-route, by day, guardrail hits and budgets for one tenant."""
    since = datetime.now(UTC) - WINDOWS[window]
    totals = await _one(
        conn,
        """
        select count(*) as requests,
               coalesce(sum(cost_usd), 0) as cost,
               coalesce(sum(prompt_tokens), 0) as prompt_tokens,
               coalesce(sum(completion_tokens), 0) as completion_tokens,
               percentile_cont(0.5) within group (order by latency_ms) filter (where status = 'ok') as p50,
               percentile_cont(0.95) within group (order by latency_ms) filter (where status = 'ok') as p95,
               percentile_cont(0.99) within group (order by latency_ms) filter (where status = 'ok') as p99,
               avg((status = 'error')::int) as error_rate,
               avg((cache like 'hit%%')::int) as cache_rate,
               coalesce(sum(cache_saved_usd), 0) as cache_saved,
               count(*) filter (where status = 'blocked') as blocked,
               count(*) filter (where status = 'budget') as budget_refused,
               count(*) filter (where flagged) as flagged
        from lcp.requests where tenant_id = %s and at >= %s and not shadow
        """,
        tenant,
        since,
    )
    by_model = await _all(conn, _GROUPED.format(key="coalesce(model_served, '(not served)')"), tenant, since)
    by_route = await _all(conn, _GROUPED.format(key="coalesce(route, '(no route)')"), tenant, since)
    bucket = {"1h": "minute", "24h": "hour"}.get(window, "day")
    series = await _all(
        conn,
        f"select date_trunc('{bucket}', at) as t, coalesce(sum(cost_usd), 0) as cost, count(*) as requests "  # noqa: S608 - fixed literal
        "from lcp.requests where tenant_id = %s and at >= %s and not shadow group by 1 order by 1",
        tenant,
        since,
    )
    guardrails = await _all(
        conn,
        "select g->>'rule' as rule, g->>'action' as action, count(*) as hits from lcp.requests, "
        "jsonb_array_elements(guardrails) g where tenant_id = %s and at >= %s group by 1, 2 order by hits desc",
        tenant,
        since,
    )
    return {
        "window": window,
        "bucket": bucket,
        "since": since,
        "totals": totals,
        "by_model": by_model,
        "by_route": by_route,
        "series": series,
        "guardrails": guardrails,
        "budgets": await budgets(conn, tenant),
    }


async def budgets(conn: Conn, tenant: str) -> list[dict[str, Any]]:
    """Each active budget with this period's use and a forecast."""
    now = datetime.now(UTC)
    rows = await _all(
        conn,
        "select b.*, coalesce(t.name, k.name, b.scope_id) as scope_name from lcp.budgets b "
        "left join lcp.teams t on b.scope = 'team' and t.id = b.scope_id "
        "left join lcp.api_keys k on b.scope = 'key' and k.id = b.scope_id "
        "where b.tenant_id = %s and b.active order by b.scope, b.period",
        tenant,
    )
    for row in rows:
        start = period_start(row["period"], now)
        end = period_end(row["period"], start)
        used = await _one(
            conn, "select used from lcp.budget_usage where budget_id = %s and period_start = %s", row["id"], start
        )
        column = (
            "coalesce(sum(cost_usd), 0)"
            if row["metric"] == "usd"
            else "coalesce(sum(prompt_tokens + completion_tokens), 0)"
        )
        scope = {"tenant": "true", "team": "team_id = %s", "key": "key_id = %s"}[row["scope"]]
        params: list[Any] = [tenant, now - timedelta(hours=24)] + (
            [] if row["scope"] == "tenant" else [row["scope_id"]]
        )
        last = await _one(
            conn,
            f"select {column} as v from lcp.requests where tenant_id = %s and at >= %s and {scope}",  # noqa: S608 - fixed literals
            *params,
        )
        used_value = Decimal(used.get("used") or 0)
        hard = Decimal(row["hard_limit"]) if row["hard_limit"] is not None else None
        soft = Decimal(row["soft_limit"]) if row["soft_limit"] is not None else None
        fc = forecast(used_value, Decimal(last["v"]), start, end, hard, now)
        limit = hard or soft or Decimal(1)
        row.update(
            used=used_value,
            period_start=start,
            period_end=end,
            share=float(used_value / limit),
            soft_share=float(soft / limit) if soft else None,
            projected=fc.projected,
            projected_share=float(fc.projected / limit),
            exhausted_at=fc.exhausted_at,
            daily_rate=fc.rate_per_day,
        )
    return rows


async def requests(conn: Conn, tenant: str, filters: dict[str, str], limit: int = 100) -> list[dict[str, Any]]:
    """The latest requests, optionally filtered by route, model, status, cache or a guardrail rule."""
    clauses, params = ["tenant_id = %s", "not shadow"], [tenant]
    for column in ("route", "status", "cache"):
        if filters.get(column):
            clauses.append(f"{column} = %s")
            params.append(filters[column])
    if filters.get("model"):
        clauses.append("model_served = %s")
        params.append(filters["model"])
    if filters.get("rule"):
        clauses.append("guardrails @> %s::jsonb")
        params.append(f'[{{"rule": "{filters["rule"].replace(chr(34), "")}"}}]')
    sql = (
        "select id, at, route, model_served, status, http_status, latency_ms, cost_usd, cache, prompt_tokens, "  # noqa: S608
        "completion_tokens, flagged, guardrails, decision->'reasons' as reasons from lcp.requests where "
        + " and ".join(clauses)
        + " order by at desc limit %s"
    )
    return await _all(conn, sql, *params, limit)


async def request_detail(conn: Conn, tenant: str, request_id: str) -> dict[str, Any]:
    """One request with its explanation, and the related audit events."""
    row = await _one(conn, "select * from lcp.requests where tenant_id = %s and id = %s", tenant, request_id)
    if row:
        row["audit"] = await _all(
            conn,
            "select seq, at, actor, kind, action from lcp.audit_events where request_id = %s order by seq",
            request_id,
        )
        row["shadow_results"] = await _all(conn, "select * from lcp.shadow_results where request_id = %s", request_id)
    return row


async def review_queue(conn: Conn, tenant: str, status: str = "open") -> list[dict[str, Any]]:
    """Flagged requests waiting for (or past) a decision."""
    return await _all(
        conn,
        "select q.*, r.route, r.model_served, r.guardrails from lcp.review_queue q left join lcp.requests r "
        "on r.id = q.request_id where q.tenant_id = %s and q.status = %s order by q.at desc limit 200",
        tenant,
        status,
    )


async def keys(conn: Conn, tenant: str) -> list[dict[str, Any]]:
    """API keys (never the hashes)."""
    return await _all(
        conn,
        "select k.id, k.name, k.team_id, k.routes, k.rpm, k.created_by, k.created_at, k.revoked_at, k.revoked_by, "
        "k.last_used_at, t.name as team_name from lcp.api_keys k left join lcp.teams t on t.id = k.team_id "
        "where k.tenant_id = %s order by k.revoked_at nulls first, k.created_at desc",
        tenant,
    )


async def teams(conn: Conn, tenant: str) -> list[dict[str, Any]]:
    """The tenant's teams."""
    return await _all(conn, "select id, name from lcp.teams where tenant_id = %s order by name", tenant)


async def policies(conn: Conn, tenant: str) -> list[dict[str, Any]]:
    """Policy versions, newest first."""
    return await _all(
        conn,
        "select version, note, created_by, created_at, is_active, document from lcp.policies where tenant_id = %s "
        "order by version desc",
        tenant,
    )


async def leaderboard(conn: Conn) -> dict[str, Any]:
    """The latest benchmark run."""
    latest = await _one(
        conn, "select run_id, max(at) as at from lcp.quality_scores group by run_id order by at desc limit 1"
    )
    if not latest:
        return {"run_id": None, "rows": []}
    rows = await _all(
        conn, "select * from lcp.quality_scores where run_id = %s order by task, score desc, model", latest["run_id"]
    )
    return {"run_id": latest["run_id"], "at": latest["at"], "rows": rows}


async def shadow(conn: Conn, tenant: str, window: str) -> list[dict[str, Any]]:
    """Shadow comparisons per route and candidate model."""
    since = datetime.now(UTC) - WINDOWS[window]
    return await _all(
        conn,
        "select route, primary_model, candidate_model, count(*) as n, avg(agreement) as agreement, "
        "coalesce(sum(primary_cost_usd), 0) as primary_cost, coalesce(sum(candidate_cost_usd), 0) as candidate_cost, "
        "percentile_cont(0.95) within group (order by primary_latency_ms) as primary_p95, "
        "percentile_cont(0.95) within group (order by candidate_latency_ms) as candidate_p95, "
        "count(*) filter (where candidate_error is not null) as errors "
        "from lcp.shadow_results where tenant_id = %s and at >= %s group by 1, 2, 3 order by n desc",
        tenant,
        since,
    )


async def audit_events(conn: Conn, tenant: str, limit: int = 200) -> list[dict[str, Any]]:
    """The tenant's latest audit events (admin actions first in interest, then decisions)."""
    return await _all(
        conn,
        "select seq, at, actor, kind, action, request_id, detail, hash from lcp.audit_events where tenant_id = %s "
        "order by seq desc limit %s",
        tenant,
        limit,
    )


async def recent_signals(conn: Conn, tenant: str, days: int = 7) -> list[dict[str, Any]]:
    """What the policy dry-run replays: last week's routing inputs and outcomes (no prompt text is stored)."""
    return await _all(
        conn,
        "select id, route, model_served, status, cost_usd, prompt_tokens, completion_tokens, signals, guardrails, "
        "cache "
        "from lcp.requests where tenant_id = %s and at >= now() - make_interval(days => %s) and not shadow",
        tenant,
        days,
    )
