"""Shared by `lcp bench` and `lcp audit`: temporary tenants, and replaying items through the gateway.

Both tools are operator tools: they connect to the database as the admin role to create a throw-away tenant with
the policy under test (so their traffic never touches a real tenant's cache, budgets or keys), send the requests
to the gateway over HTTP like any application, and revoke the tenant's key at the end.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import httpx
import psycopg
from psycopg.types.json import Jsonb

from lcp.evaluate import score
from lcp.keys import hash_secret, new_key
from lcp.synth import Item

RUNNER_RPM = 100_000  # the tools' own tenants are not rate limited in practice


def _conninfo(url: str) -> str:
    return url.replace("postgresql+psycopg://", "postgresql://")


def provision(admin_url: str, tenant_id: str, name: str, policy_text: str, pepper: str, actor: str) -> str:
    """Create a tenant with one all-routes key and an active policy; return the key."""
    key_id, full, secret = new_key()
    with psycopg.connect(_conninfo(admin_url)) as conn, conn.transaction():
        conn.execute("insert into lcp.tenants (id, name, rpm) values (%s, %s, %s)", (tenant_id, name, RUNNER_RPM))
        conn.execute(
            "insert into lcp.policies (tenant_id, version, document, note, created_by, is_active) "
            "values (%s, 1, %s, %s, %s, true)",
            (tenant_id, policy_text, name, actor),
        )
        conn.execute(
            "insert into lcp.api_keys (id, tenant_id, name, secret_hash, rpm, created_by) "
            "values (%s, %s, %s, %s, %s, %s)",
            (key_id, tenant_id, f"{tenant_id}-runner", hash_secret(pepper, secret), RUNNER_RPM, actor),
        )
        conn.execute(
            "insert into lcp.audit_events (tenant_id, actor, kind, action, detail) "
            "values (%s, %s, 'tenant', 'created', %s)",
            (tenant_id, actor, Jsonb({"purpose": name, "key": key_id})),
        )
    return full


def retire(admin_url: str, tenant_id: str, actor: str) -> None:
    """Revoke the tenant's keys."""
    with psycopg.connect(_conninfo(admin_url)) as conn, conn.transaction():
        conn.execute(
            "update lcp.api_keys set revoked_at = now(), revoked_by = %s where tenant_id = %s and revoked_at is null",
            (actor, tenant_id),
        )
        conn.execute(
            "insert into lcp.audit_events (tenant_id, actor, kind, action) values (%s, %s, 'api_key', 'revoked')",
            (tenant_id, actor),
        )


@dataclass
class Outcome:
    """One replayed request."""

    item: Item
    status: int
    latency_ms: float
    text: str = ""
    model: str = ""
    cache: str = ""
    cost: Decimal | None = None
    guardrails: list[str] = field(default_factory=list)
    error_code: str = ""
    request_id: str = ""
    success: bool = False
    metrics: dict[str, float] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def as_dict(self) -> dict[str, Any]:
        """For the report's raw data (no prompt or answer text)."""
        return {
            "id": self.item.id, "app": self.item.app, "task": self.item.task, "tags": self.item.tags,
            "status": self.status, "latency_ms": round(self.latency_ms, 2), "model": self.model, "cache": self.cache,
            "cost_usd": str(self.cost) if self.cost is not None else None, "guardrails": self.guardrails,
            "error_code": self.error_code, "request_id": self.request_id, "success": self.success,
            "metrics": self.metrics, "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
        }  # fmt: skip


async def _send(client: httpx.AsyncClient, key: str, item: Item, model: str, traceparent: str | None) -> Outcome:
    headers = {"authorization": f"Bearer {key}"}
    if traceparent:
        headers["traceparent"] = traceparent
    started = time.perf_counter()
    try:
        response = await client.post("/v1/chat/completions", json=item.body(model), headers=headers)
    except httpx.HTTPError as exc:
        return Outcome(item, 0, (time.perf_counter() - started) * 1000, error_code=type(exc).__name__)
    latency = (time.perf_counter() - started) * 1000
    body = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
    outcome = Outcome(
        item,
        response.status_code,
        latency,
        model=response.headers.get("x-lcp-model", ""),
        cache=response.headers.get("x-lcp-cache", ""),
        request_id=response.headers.get("x-lcp-request-id", ""),
        guardrails=[g for g in response.headers.get("x-lcp-guardrails", "").split(",") if g],
    )
    if response.headers.get("x-lcp-cost-usd"):
        outcome.cost = Decimal(response.headers["x-lcp-cost-usd"])
    if response.status_code == 200:
        message = body["choices"][0]["message"]
        outcome.text = message.get("content") or ""
        usage = body.get("usage") or {}
        outcome.prompt_tokens = int(usage.get("prompt_tokens", 0))
        outcome.completion_tokens = int(usage.get("completion_tokens", 0))
    else:
        outcome.error_code = str((body.get("error") or {}).get("code", ""))
    outcome.success, outcome.metrics = score(item, outcome.text, response.status_code)
    return outcome


async def replay(
    base_url: str,
    items: list[Item],
    route_for: Callable[[Item], tuple[str, str]],
    concurrency: int = 16,
    timeout_s: float = 120.0,
    progress: Callable[[int, int], None] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[Outcome]:
    """Send every item (key and model from `route_for`), at most `concurrency` at a time, keeping their order."""
    results: list[Outcome | None] = [None] * len(items)
    queue: asyncio.Queue[int] = asyncio.Queue()
    for index in range(len(items)):
        queue.put_nowait(index)
    done = 0
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=base_url, timeout=timeout_s, limits=limits, transport=transport) as client:

        async def worker() -> None:
            nonlocal done
            while True:
                try:
                    index = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                key, model = route_for(items[index])
                results[index] = await _send(client, key, items[index], model, None)
                done += 1
                if progress is not None:
                    progress(done, len(items))

        await asyncio.gather(*(worker() for _ in range(concurrency)))
    return [r for r in results if r is not None]
