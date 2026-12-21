"""The gateway's PostgreSQL access (role `lcp_gateway`), and a background writer for logs and audit events.

Reads on the hot path (keys, policies, budgets) are cached in memory for a few seconds by `lcp.state`; budget
reservations and cache lookups go to the database on every request.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

import structlog
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

log = structlog.get_logger(__name__)


def make_pool(url: str, min_size: int = 2, max_size: int = 20) -> AsyncConnectionPool[AsyncConnection[dict[str, Any]]]:
    """An async pool of dict-row connections (opened by the caller)."""
    conninfo = url.replace("postgresql+psycopg://", "postgresql://")
    return AsyncConnectionPool(
        conninfo,
        min_size=min_size,
        max_size=max_size,
        open=False,
        kwargs={"row_factory": dict_row, "autocommit": True},
        connection_class=AsyncConnection[dict[str, Any]],
    )


Pool = AsyncConnectionPool[AsyncConnection[dict[str, Any]]]


PENDING_TTL_S = 900  # an idempotency claim outlives any request (route timeouts are at most 600 s)


@dataclass(frozen=True)
class KeyRecord:
    """An API key as the gateway sees it."""

    id: str
    tenant_id: str
    team_id: str | None
    name: str
    secret_hash: str
    routes: tuple[str, ...] | None
    rpm: int | None
    revoked: bool
    tenant_rpm: int | None = None


@dataclass(frozen=True)
class BudgetRecord:
    """A budget definition."""

    id: int
    tenant_id: str
    scope: str
    scope_id: str
    period: str
    metric: str
    soft_limit: Decimal | None
    hard_limit: Decimal | None


@dataclass(frozen=True)
class CacheEntry:
    """A cached answer."""

    id: int
    response: dict[str, Any]
    model: str
    cost_usd: Decimal
    similarity: float


class Store:
    """Queries of the data plane."""

    def __init__(self, pool: Pool) -> None:
        self.pool = pool

    async def key(self, key_id: str) -> KeyRecord | None:
        """An API key by id."""
        async with self.pool.connection() as conn:
            row = await (
                await conn.execute(
                    "select k.id, k.tenant_id, k.team_id, k.name, k.secret_hash, k.routes, k.rpm, k.revoked_at, "
                    "t.rpm as tenant_rpm from lcp.api_keys k join lcp.tenants t on t.id = k.tenant_id where k.id = %s",
                    (key_id,),
                )
            ).fetchone()
        if row is None:
            return None
        return KeyRecord(
            row["id"], row["tenant_id"], row["team_id"], row["name"], row["secret_hash"],
            tuple(row["routes"]) if row["routes"] is not None else None, row["rpm"], row["revoked_at"] is not None,
            row["tenant_rpm"],
        )  # fmt: skip

    async def active_policy(self, tenant_id: str) -> tuple[int, str] | None:
        """(version, YAML) of the tenant's active policy."""
        async with self.pool.connection() as conn:
            row = await (
                await conn.execute(
                    "select version, document from lcp.policies where tenant_id = %s and is_active", (tenant_id,)
                )
            ).fetchone()
        return (row["version"], row["document"]) if row else None

    async def budgets(self, tenant_id: str) -> list[BudgetRecord]:
        """The tenant's active budgets."""
        async with self.pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "select id, tenant_id, scope, scope_id, period, metric, soft_limit, hard_limit "
                    "from lcp.budgets where tenant_id = %s and active order by id",
                    (tenant_id,),
                )
            ).fetchall()
        return [BudgetRecord(**r) for r in rows]

    async def budget_used(self, pairs: Sequence[tuple[int, datetime]]) -> dict[int, Decimal]:
        """Settled usage of each (budget, period start)."""
        if not pairs:
            return {}
        async with self.pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "select u.budget_id, u.used from lcp.budget_usage u "
                    "join unnest(%s::int[], %s::timestamptz[]) as p(b, s) "
                    "on u.budget_id = p.b and u.period_start = p.s",
                    ([p[0] for p in pairs], [p[1] for p in pairs]),
                )
            ).fetchall()
        return {r["budget_id"]: Decimal(r["used"]) for r in rows}

    async def reserve(
        self,
        reservation: uuid.UUID,
        ids: list[int],
        periods: list[datetime],
        amounts: list[Decimal],
        ttl_s: int,
    ) -> int:
        """Reserve on all budgets or none; 0, or the 1-based index of the budget that is exhausted."""
        async with self.pool.connection() as conn, conn.transaction():
            row = await (
                await conn.execute(
                    "select lcp.reserve_budgets(%s, %s::int[], %s::timestamptz[], %s::numeric[], %s) as r",
                    (reservation, ids, periods, amounts, ttl_s),
                )
            ).fetchone()
        return int(row["r"]) if row else 0

    async def settle(
        self, reservation: uuid.UUID, ids: list[int], periods: list[datetime], actual: list[Decimal]
    ) -> None:
        """Replace a reservation with the actual amounts."""
        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute(
                "select lcp.settle_budgets(%s, %s::int[], %s::timestamptz[], %s::numeric[])",
                (reservation, ids, periods, actual),
            )

    async def alert_once(self, budget_id: int, period: datetime, kind: str) -> bool:
        """Record a budget alert; True only the first time in the period."""
        async with self.pool.connection() as conn:
            row = await (
                await conn.execute(
                    "insert into lcp.budget_alerts (budget_id, period_start, kind) values (%s, %s, %s) "
                    "on conflict do nothing returning budget_id",
                    (budget_id, period, kind),
                )
            ).fetchone()
        return row is not None

    # ---------------------------------------------------------------------------------- cache
    async def cache_exact(self, tenant: str, scope: str, context: str, prompt: str) -> CacheEntry | None:
        """An unexpired entry with exactly this prompt."""
        async with self.pool.connection() as conn:
            row = await (
                await conn.execute(
                    "select id, response, model, cost_usd from lcp.cache_entries "
                    "where tenant_id = %s and scope_key = %s "
                    "and context_hash = %s and prompt_hash = %s and expires_at > now() order by id desc limit 1",
                    (tenant, scope, context, prompt),
                )
            ).fetchone()
        return CacheEntry(row["id"], row["response"], row["model"], Decimal(row["cost_usd"]), 1.0) if row else None

    async def cache_semantic(
        self, tenant: str, scope: str, context: str, vector: str, meaning: str, threshold: float
    ) -> CacheEntry | None:
        """The nearest unexpired entry with the same context and content words, if similar enough."""
        async with self.pool.connection() as conn:
            row = await (
                await conn.execute(
                    "select id, response, model, cost_usd, 1 - (embedding <=> %s::vector) as similarity "
                    "from lcp.cache_entries where tenant_id = %s and scope_key = %s and context_hash = %s "
                    "and meaning_key = %s and expires_at > now() and embedding is not null "
                    "order by embedding <=> %s::vector limit 1",
                    (vector, tenant, scope, context, meaning, vector),
                )
            ).fetchone()
        if row is None or float(row["similarity"]) < threshold:
            return None
        return CacheEntry(row["id"], row["response"], row["model"], Decimal(row["cost_usd"]), float(row["similarity"]))

    async def cache_put(
        self,
        tenant: str,
        scope: str,
        context: str,
        prompt: str,
        vector: str | None,
        meaning: str | None,
        response: dict[str, Any],
        model: str,
        cost: Decimal,
        ttl_s: int,
        request_id: uuid.UUID,
    ) -> None:
        """Store an answer."""
        async with self.pool.connection() as conn:
            await conn.execute(
                "insert into lcp.cache_entries (tenant_id, scope_key, context_hash, prompt_hash, embedding, "
                "meaning_key, response, model, cost_usd, expires_at, source_request) "
                "values (%s, %s, %s, %s, %s::vector, %s, %s, %s, %s, now() + make_interval(secs => %s), %s)",
                (tenant, scope, context, prompt, vector, meaning, Jsonb(response), model, cost, ttl_s, request_id),
            )

    async def cache_prune(self) -> int:
        """Delete expired entries."""
        async with self.pool.connection() as conn:
            cur = await conn.execute("delete from lcp.cache_entries where expires_at < now()")
            return cur.rowcount

    # ---------------------------------------------------------------------------- idempotency
    async def idem_begin(self, tenant: str, key: str, request_hash: str, ttl_s: int) -> dict[str, Any] | None:
        """Claim a key; None if claimed now, else the existing row (state, request_hash, response...).

        A claim expires after PENDING_TTL_S (longer than any request may run), so a gateway that dies mid-request
        does not leave the key answering 409 for a day; `idem_finish` extends a finished key to `ttl_s`.
        """
        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute(
                "delete from lcp.idempotency where tenant_id = %s and key = %s and expires_at < now()", (tenant, key)
            )
            row = await (
                await conn.execute(
                    "insert into lcp.idempotency (tenant_id, key, request_hash, state, expires_at) "
                    "values (%s, %s, %s, 'pending', now() + make_interval(secs => %s)) "
                    "on conflict do nothing returning key",
                    (tenant, key, request_hash, min(ttl_s, PENDING_TTL_S)),
                )
            ).fetchone()
            if row is not None:
                return None
            existing = await (
                await conn.execute(
                    "select state, request_hash, status_code, response from lcp.idempotency "
                    "where tenant_id = %s and key = %s",
                    (tenant, key),
                )
            ).fetchone()
        return existing or {"state": "pending", "request_hash": request_hash}

    async def idem_finish(
        self, tenant: str, key: str, status_code: int, response: dict[str, Any], ttl_s: int = 86_400
    ) -> None:
        """Store the response for replays, kept for `ttl_s`."""
        async with self.pool.connection() as conn:
            await conn.execute(
                "update lcp.idempotency set state = 'done', status_code = %s, response = %s, "
                "expires_at = now() + make_interval(secs => %s) where tenant_id = %s and key = %s",
                (status_code, Jsonb(response), ttl_s, tenant, key),
            )

    async def idem_abort(self, tenant: str, key: str) -> None:
        """Release a key after a failure that the caller may retry."""
        async with self.pool.connection() as conn:
            await conn.execute(
                "delete from lcp.idempotency where tenant_id = %s and key = %s and state = 'pending'", (tenant, key)
            )

    # -------------------------------------------------------------------------------- quality
    async def quality_scores(self) -> list[dict[str, Any]]:
        """The latest benchmark score of every (model, task)."""
        async with self.pool.connection() as conn:
            return await (
                await conn.execute(
                    "select distinct on (model, task) model, task, score, ci_low, ci_high, n, run_id, simulated "
                    "from lcp.quality_scores order by model, task, at desc"
                )
            ).fetchall()


_REQUEST_COLUMNS = (
    "id", "at", "tenant_id", "team_id", "key_id", "route", "strategy", "task", "model_requested", "model_served",
    "provider", "status", "http_status", "error", "latency_ms", "ttft_ms", "prompt_tokens", "completion_tokens",
    "cost_usd", "cache", "cache_saved_usd", "stream", "flagged", "shadow", "signals", "decision", "guardrails",
    "optimization", "trace_id",
)  # fmt: skip
_JSON_COLUMNS = {"signals", "decision", "guardrails", "optimization"}
_SHADOW_COLUMNS = (
    "tenant_id", "route", "request_id", "primary_model", "candidate_model", "task", "primary_cost_usd",
    "candidate_cost_usd", "primary_latency_ms", "candidate_latency_ms", "agreement", "candidate_error",
)  # fmt: skip


class Writer:
    """Batches request logs, audit events, review items and shadow results, and writes them in the background.

    Audit events keep their order: they are inserted one by one inside one transaction per batch, and the
    database trigger chains them. Items still queued when the process is killed are lost (README, Limitations);
    a normal shutdown flushes the queue.
    """

    def __init__(self, pool: Pool, interval_s: float = 0.5, batch: int = 500, max_queue: int = 50_000) -> None:
        self.pool = pool
        self.interval_s = interval_s
        self.batch = batch
        self.queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(max_queue)
        self.dropped = 0
        self.failed = 0
        self._task: asyncio.Task[None] | None = None

    def put(self, kind: str, item: dict[str, Any]) -> None:
        """Queue an item; drop it (and count) if the queue is full rather than block a request."""
        try:
            self.queue.put_nowait((kind, item))
        except asyncio.QueueFull:
            self.dropped += 1

    def start(self) -> None:
        """Start the background loop."""
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        """Stop the loop and write what is left."""
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        await self.flush()

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self.interval_s)
            try:
                await self.flush()
            except Exception:  # keep the loop alive; the items of a failed batch are logged as lost
                log.exception("writer.flush_failed")

    async def flush(self) -> int:
        """Write everything queued now."""
        written = 0
        while not self.queue.empty():
            items: list[tuple[str, dict[str, Any]]] = []
            while not self.queue.empty() and len(items) < self.batch:
                items.append(self.queue.get_nowait())
            try:
                await self._write(items)
            except Exception:
                # one bad item must not take the rest of the batch with it: write them one by one
                log.exception("writer.batch_failed", items=len(items))
                for item in items:
                    try:
                        await self._write([item])
                    except Exception:
                        self.failed += 1
                        log.exception("writer.item_failed", kind=item[0])
            written += len(items)
        return written

    async def _write(self, items: list[tuple[str, dict[str, Any]]]) -> None:
        requests = [i for k, i in items if k == "request"]
        audits = [i for k, i in items if k == "audit"]
        reviews = [i for k, i in items if k == "review"]
        shadows = [i for k, i in items if k == "shadow"]
        touched = {i["key_id"] for k, i in items if k == "touch"}
        hits = Counter(i["entry_id"] for k, i in items if k == "cache_hit")
        async with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            if requests:
                cols = ", ".join(_REQUEST_COLUMNS)
                marks = ", ".join(["%s"] * len(_REQUEST_COLUMNS))
                await cur.executemany(
                    f"insert into lcp.requests ({cols}) values ({marks}) on conflict do nothing",  # noqa: S608 - fixed column list
                    [
                        tuple(Jsonb(r.get(c)) if c in _JSON_COLUMNS else r.get(c) for c in _REQUEST_COLUMNS)
                        for r in requests
                    ],
                )
            for event in audits:
                await cur.execute(
                    "insert into lcp.audit_events (tenant_id, actor, kind, action, request_id, detail) "
                    "values (%s, %s, %s, %s, %s, %s)",
                    (event.get("tenant_id"), event["actor"], event["kind"], event["action"], event.get("request_id"),
                     Jsonb(event.get("detail", {}))),
                )  # fmt: skip
            if reviews:
                await cur.executemany(
                    "insert into lcp.review_queue (request_id, tenant_id, rules) values (%s, %s, %s)",
                    [(r["request_id"], r["tenant_id"], r["rules"]) for r in reviews],
                )
            if shadows:
                await cur.executemany(
                    f"insert into lcp.shadow_results ({', '.join(_SHADOW_COLUMNS)}) "  # noqa: S608 - fixed column list
                    f"values ({', '.join(['%s'] * len(_SHADOW_COLUMNS))})",
                    [tuple(s.get(c) for c in _SHADOW_COLUMNS) for s in shadows],
                )
            if touched:
                await cur.execute("update lcp.api_keys set last_used_at = now() where id = any(%s)", (sorted(touched),))
            if hits:  # one update per entry and batch: hot entries would otherwise serialize requests on a row lock
                await cur.executemany(
                    "update lcp.cache_entries set hits = hits + %s where id = %s",
                    [(n, i) for i, n in sorted(hits.items())],
                )


def dumps(value: Any) -> str:
    """Compact JSON for logs."""
    return json.dumps(value, separators=(",", ":"), default=str)
