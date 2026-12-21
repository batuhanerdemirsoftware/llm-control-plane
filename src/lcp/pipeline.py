"""The request pipeline of `/v1/chat/completions` and `/v1/embeddings`.

    route -> idempotency -> input guardrails -> token optimization -> limits -> signals -> budgets (soft: downgrade,
    hard: refuse) -> plan -> cache -> models (retries, breaker, fallback, cascade, schema repair) -> output
    guardrails -> settle budget -> cache store -> log, audit, review queue, shadow

Every request, including refused ones, leaves one row in `lcp.requests` (metrics and decisions, never prompt
text) and one `policy_decision` event in the hash-chained audit log.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import structlog
from fastapi.responses import JSONResponse, Response, StreamingResponse
from opentelemetry import propagate

from lcp import openai_api as api
from lcp.budgets import DEFAULT_OUTPUT_ESTIMATE, BudgetExceededError, Reservation, applicable, period_start
from lcp.cascade import escalation_reason
from lcp.chat import ChatMessage, ChatRequest, ChatResult, Delta, Usage
from lcp.embeddings import embed, meaning_key, to_pgvector
from lcp.guardrails.engine import (
    Finding,
    GuardrailBlockedError,
    InputOutcome,
    OutputGuard,
    StreamGuard,
    check_input,
    check_output,
    schema_errors,
)
from lcp.policy import Action, Escalation, Policy, Route, resolve_route
from lcp.providers.base import ProviderError
from lcp.resilience import Attempts, BreakerOpenError, BreakerState, RetryPolicy, with_retries
from lcp.routing import Plan
from lcp.scoring import agreement
from lcp.signals import Signals, compute_signals
from lcp.state import GatewayState
from lcp.store import KeyRecord
from lcp.telemetry import tracer
from lcp.tokenopt import optimize
from lcp.tokens import count_tokens

log = structlog.get_logger(__name__)
_tracer = tracer("lcp.gateway")
WITHHELD = "The answer was withheld by the gateway's output policy."


@dataclass
class Ctx:
    """One request in flight."""

    id: uuid.UUID
    key: KeyRecord
    policy_version: int
    policy: Policy
    at: datetime
    started: float
    trace_id: str | None
    rec: dict[str, Any] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    provider_s: float = 0.0
    reservation: Reservation | None = None

    @property
    def tenant(self) -> str:
        """The key's tenant."""
        return self.key.tenant_id

    @property
    def request_id(self) -> str:
        """The OpenAI-style id."""
        return f"chatcmpl-{self.id.hex}"


@dataclass
class Call:
    """One model's part in serving a request."""

    model: str
    provider: str
    attempts: int = 0
    errors: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    cost: Decimal | None = None
    usage: Usage = field(default_factory=Usage)
    outcome: str = ""  # answered | failed | escalated | repaired

    def as_dict(self) -> dict[str, Any]:
        """For the request log."""
        return {
            "model": self.model,
            "provider": self.provider,
            "attempts": self.attempts,
            "errors": self.errors,
            "latency_ms": round(self.latency_ms, 1),
            "cost_usd": str(self.cost) if self.cost is not None else None,
            "prompt_tokens": self.usage.prompt_tokens,
            "completion_tokens": self.usage.completion_tokens,
            "outcome": self.outcome,
        }


@dataclass
class Served:
    """The answer and every call it took."""

    result: ChatResult
    model: str
    calls: list[Call]

    @property
    def cost(self) -> Decimal | None:
        """Total cost; None if any call was to an unpriced model."""
        costs = [c.cost for c in self.calls if c.attempts]
        if any(c is None for c in costs):
            return None
        return sum((c for c in costs if c is not None), Decimal(0))

    @property
    def priced_cost(self) -> Decimal:
        """The cost of the priced calls (what budgets are charged even when one call is unpriced)."""
        return sum((c.cost for c in self.calls if c.attempts and c.cost is not None), Decimal(0))

    @property
    def usage(self) -> Usage:
        """Tokens of all calls."""
        return Usage(sum(c.usage.prompt_tokens for c in self.calls), sum(c.usage.completion_tokens for c in self.calls))

    @property
    def provider(self) -> str:
        """Provider of the model that answered."""
        return next((c.provider for c in self.calls if c.model == self.model), "")


class NoModelError(Exception):
    """Every model of the plan failed."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("; ".join(errors[-3:]))
        self.errors = errors


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _ascii(text: str, limit: int = 300) -> str:
    return text.encode("ascii", "replace").decode()[:limit]


def _cache_record(text: str, usage: Usage) -> dict[str, Any]:
    return {
        "text": text,
        "finish_reason": "stop",
        "usage": {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens},
    }


def _strongest_action(findings: list[Finding]) -> str:
    order = [Action.BLOCK, Action.FLAG, Action.REDACT, Action.MASK]
    for action in order:
        if any(f.action is action for f in findings):
            return action.value
    return "allow"


class Pipeline:
    """Serves chat and embedding requests for authenticated keys."""

    def __init__(self, state: GatewayState) -> None:
        self.state = state

    # ------------------------------------------------------------------------------ bookkeeping
    def new_ctx(self, key: KeyRecord, policy_version: int, policy: Policy, trace_id: str | None) -> Ctx:
        """Start a request."""
        ctx = Ctx(uuid.uuid4(), key, policy_version, policy, datetime.now(UTC), time.perf_counter(), trace_id)
        ctx.rec = {
            "id": ctx.id, "at": ctx.at, "tenant_id": key.tenant_id, "team_id": key.team_id, "key_id": key.id,
            "status": "ok", "http_status": 200, "cache": "off", "prompt_tokens": 0, "completion_tokens": 0,
            "cache_saved_usd": Decimal(0), "stream": False,
            "flagged": False, "shadow": False, "signals": {}, "decision": {}, "guardrails": [], "optimization": {},
            "trace_id": trace_id,
        }  # fmt: skip
        return ctx

    def finish(self, ctx: Ctx, status: str, http_status: int, error: str | None = None) -> None:
        """Log the request, append the audit event, queue a review item, update metrics."""
        rec = ctx.rec
        elapsed = time.perf_counter() - ctx.started
        rec.update(status=status, http_status=http_status, error=_ascii(error, 500) if error else None)
        rec["latency_ms"] = round(elapsed * 1000, 2)
        rec["guardrails"] = [f.as_dict() for f in ctx.findings]
        rec["flagged"] = any(f.action is Action.FLAG for f in ctx.findings)
        writer, metrics = self.state.writer, self.state.metrics
        writer.put("request", rec)
        writer.put("touch", {"key_id": ctx.key.id})
        writer.put(
            "audit",
            {
                "tenant_id": ctx.tenant,
                "actor": f"key:{ctx.key.id}",
                "kind": "policy_decision",
                "action": "refused" if status in ("blocked", "budget") else _strongest_action(ctx.findings),
                "request_id": ctx.id,
                "detail": {
                    "policy_version": ctx.policy_version,
                    "route": rec.get("route"),
                    "model": rec.get("model_served"),
                    "status": status,
                    "cache": rec.get("cache"),
                    "guardrails": rec["guardrails"],
                    "budget": rec["decision"].get("budget"),
                },
            },
        )
        if rec["flagged"]:
            rules = sorted({f.rule for f in ctx.findings if f.action is Action.FLAG})
            writer.put("review", {"request_id": ctx.id, "tenant_id": ctx.tenant, "rules": rules})
        labels = (
            ctx.tenant,
            str(rec.get("route") or "-"),
            str(rec.get("model_served") or "-"),
            status,
            str(rec["cache"]),
        )
        metrics.requests.labels(*labels).inc()
        metrics.latency.labels(ctx.tenant, str(rec.get("route") or "-"), str(rec["cache"])).observe(elapsed)
        metrics.overhead.observe(max(0.0, elapsed - ctx.provider_s))
        for f in ctx.findings:
            metrics.guardrails.labels(ctx.tenant, f.rule, f.action.value).inc()
        if rec.get("model_served"):
            model = str(rec["model_served"])
            metrics.tokens.labels(ctx.tenant, model, "prompt").inc(int(rec.get("prompt_tokens") or 0))
            metrics.tokens.labels(ctx.tenant, model, "completion").inc(int(rec.get("completion_tokens") or 0))
            if rec.get("cost_usd") is not None:
                metrics.cost.labels(ctx.tenant, model).inc(float(rec["cost_usd"]))
        metrics.writer_dropped.set(writer.dropped)

    def _headers(self, ctx: Ctx) -> dict[str, str]:
        rec = ctx.rec
        headers = {
            "x-lcp-request-id": str(ctx.id),
            "x-lcp-route": str(rec.get("route") or ""),
            "x-lcp-model": str(rec.get("model_served") or ""),
            "x-lcp-cache": str(rec.get("cache")),
            "x-lcp-route-reason": _ascii(str(rec["decision"].get("summary", ""))),
        }
        if rec.get("cost_usd") is not None:
            headers["x-lcp-cost-usd"] = f"{rec['cost_usd']:.8f}"
        if rec["flagged"]:
            headers["x-lcp-flagged"] = "true"
        if ctx.findings:
            headers["x-lcp-guardrails"] = ",".join(dict.fromkeys(f"{f.rule}:{f.action.value}" for f in ctx.findings))
        return headers

    # ------------------------------------------------------------------------------- chat
    async def chat(self, ctx: Ctx, body: api.ChatCompletionBody, idempotency_key: str | None) -> Response:
        """Serve one chat completion (complete or streamed)."""
        state = self.state
        request = body.to_request(state.settings.max_messages)
        resolved = resolve_route(ctx.policy, body.model)
        ctx.rec.update(model_requested=body.model, stream=request.stream)
        if resolved is None:
            raise api.APIError(404, f"model or route {body.model!r} does not exist for this tenant", "model_not_found")
        route_name, route = resolved
        ctx.rec.update(route=route_name, strategy=route.strategy.value)
        if ctx.key.routes is not None and route_name not in ctx.key.routes:
            raise api.APIError(
                403, f"this API key may not use route {route_name!r}", "route_not_allowed", "permission_error"
            )

        if idempotency_key and not request.stream:
            replay = await self._idempotency_begin(ctx, idempotency_key, body)
            if replay is not None:
                return replay
        try:
            response = await self._chat(ctx, route_name, route, request)
        except api.APIError as exc:
            if idempotency_key and not request.stream:
                await state.store.idem_abort(ctx.tenant, idempotency_key)
            exc.headers.setdefault("x-lcp-request-id", str(ctx.id))
            if ctx.findings:
                exc.headers["x-lcp-guardrails"] = ",".join(
                    dict.fromkeys(f"{f.rule}:{f.action.value}" for f in ctx.findings)
                )
            raise
        except BaseException:
            if idempotency_key and not request.stream:
                await state.store.idem_abort(ctx.tenant, idempotency_key)
            raise
        if idempotency_key and not request.stream and isinstance(response, JSONResponse):
            if response.status_code < 500:
                await state.store.idem_finish(
                    ctx.tenant, idempotency_key, response.status_code, json.loads(bytes(response.body))
                )
            else:
                await state.store.idem_abort(ctx.tenant, idempotency_key)
        return response

    async def _idempotency_begin(self, ctx: Ctx, key: str, body: api.ChatCompletionBody) -> Response | None:
        if len(key) > 200:
            raise api.APIError(400, "Idempotency-Key is longer than 200 characters", "invalid_idempotency_key")
        request_hash = _hash(body.model_dump(mode="json"))
        existing = await self.state.store.idem_begin(ctx.tenant, key, request_hash, 86_400)
        if existing is None:
            return None
        if existing["request_hash"] != request_hash:
            raise api.APIError(
                422, "Idempotency-Key was already used with a different request", "idempotency_key_reused"
            )
        if existing["state"] != "done":
            raise api.APIError(
                409, "a request with this Idempotency-Key is still in progress", "idempotency_in_progress"
            )
        return JSONResponse(
            existing["response"], status_code=existing["status_code"], headers={"idempotent-replayed": "true"}
        )

    def _context_hash(self, ctx: Ctx, route_name: str, request: ChatRequest) -> str:
        return _hash([route_name, ctx.policy_version, request.system, request.params_hash()])

    async def _chat(self, ctx: Ctx, route_name: str, route: Route, request: ChatRequest) -> Response:
        state = self.state
        policy = ctx.policy
        rules = policy.effective_guardrails(route)

        with _tracer.start_as_current_span("guardrails.input"):
            try:
                inputs = check_input(request, policy, rules)
            except GuardrailBlockedError as exc:
                ctx.findings.append(exc.finding)
                self.finish(ctx, "blocked", 400, str(exc))
                raise api.APIError(
                    400, f"blocked by the gateway's input policy ({exc.finding.rule})", "guardrail_blocked"
                ) from exc
        ctx.findings.extend(inputs.findings)

        optimized, report = optimize(inputs.request, route.optimize)
        ctx.rec["optimization"] = {"saved_tokens": report.saved_tokens, "max_tokens_capped": report.max_tokens_after}
        signals = compute_signals(optimized, route.task, state.classifier)
        ctx.rec["signals"] = {
            **signals.as_dict(),
            "pii": inputs.contains_pii,
            "injection_score": inputs.injection.score,
        }
        ctx.rec["task"] = signals.task
        if signals.prompt_tokens > route.max_input_tokens:
            self.finish(ctx, "rejected", 413, "prompt too long")
            raise api.APIError(
                413,
                f"prompt has about {signals.prompt_tokens} tokens; this route allows {route.max_input_tokens}",
                "context_length_exceeded",
            )

        await state.refresh_quality()
        budgets = applicable(await state.tenant_budgets(ctx.tenant), ctx.key.team_id, ctx.key.id)
        soft = await state.budgets.soft_limits_hit(budgets, ctx.at)
        downgrade = None
        if soft:
            b = soft[0]
            downgrade = f"{b.period}ly {b.metric} budget of {b.scope} {b.scope_id}"
            for budget in soft:
                if await state.store.alert_once(budget.id, period_start(budget.period, ctx.at), "soft"):
                    state.writer.put("audit", {"tenant_id": ctx.tenant, "actor": "gateway", "kind": "budget_alert",
                                               "action": "soft_limit", "detail": {"budget_id": budget.id}})  # fmt: skip
        with _tracer.start_as_current_span("routing") as span:
            plan = state.router.plan(route, policy, signals, optimized.max_tokens, downgrade)
            span.set_attribute("lcp.route", route_name)
            span.set_attribute("lcp.models", ",".join(plan.models))
        ctx.rec["decision"] = {**plan.as_dict(), "summary": plan.summary}
        if not plan.models:
            self.finish(ctx, "error", 503, "no model available")
            raise api.APIError(503, "no model of this route is available", "no_model_available", "server_error")

        repair = optimized.json_schema is not None and route.optimize.enforce_schema
        cost_estimate, token_estimate = self._estimate(plan, signals, optimized, repair)
        try:
            with _tracer.start_as_current_span("budget.reserve"):
                ctx.reservation = await state.budgets.reserve(budgets, cost_estimate, token_estimate, ctx.at)
        except BudgetExceededError as exc:
            ctx.rec["decision"]["budget"] = {"refused_by": exc.budget.id}
            state.metrics.budget_blocks.labels(ctx.tenant).inc()
            if await state.store.alert_once(exc.budget.id, period_start(exc.budget.period, ctx.at), "hard"):
                state.writer.put("audit", {"tenant_id": ctx.tenant, "actor": "gateway", "kind": "budget_alert",
                                           "action": "hard_limit", "detail": {"budget_id": exc.budget.id}})  # fmt: skip
            self.finish(ctx, "budget", 429, str(exc))
            raise api.APIError(429, str(exc), "budget_exceeded", "insufficient_quota") from exc
        ctx.rec["decision"]["budget"] = {
            "reserved_usd": str(cost_estimate), "reserved_tokens": token_estimate,
            "soft_limit": downgrade, "budgets": [b.id for b in budgets],
        }  # fmt: skip

        cacheable, why_not = self._cacheable(route, optimized, inputs)
        ctx.rec["cache"] = "miss" if cacheable else ("off" if why_not == "disabled" else "skip")
        if not cacheable and why_not != "disabled":
            ctx.rec["decision"]["cache_skip"] = why_not
        context_hash = self._context_hash(ctx, route_name, optimized)
        scope = ctx.key.id if route.cache.scope == "key" else "*"
        prompt_hash = _hash([[m.role, m.content, m.name, m.tool_call_id] for m in optimized.conversation])

        try:
            if cacheable:
                hit = await self._cache_lookup(ctx, route, optimized, scope, context_hash, prompt_hash)
                if hit is not None:
                    return await self._serve_cached(ctx, hit, request, inputs, rules)
            if request.stream:
                return await self._stream(ctx, route_name, route, plan, optimized, inputs, signals,
                                          (cacheable, scope, context_hash, prompt_hash))  # fmt: skip
            served = await self._serve(ctx, route, plan, optimized, signals)
        except NoModelError as exc:
            await self._settle(ctx, None)
            self.finish(ctx, "error", 502, str(exc))
            raise api.APIError(
                502,
                "every model of this route failed; see x-lcp-request-id in the admin UI",
                "provider_unavailable",
                "server_error",
            ) from exc
        except BaseException:
            await self._settle(ctx, None)
            raise

        result = served.result
        withheld = False
        try:
            with _tracer.start_as_current_span("guardrails.output"):
                outcome = check_output(result.text, policy, rules, request.system, inputs, optimized.json_schema)
            final_text = outcome.text
            ctx.findings.extend(outcome.findings)
        except GuardrailBlockedError as exc:
            ctx.findings.append(exc.finding)
            final_text, withheld, outcome = WITHHELD, True, None

        self._record_served(ctx, served, report.saved_tokens)
        ctx.rec["decision"]["summary"] = plan.summary_for(served.model)
        await self._settle(ctx, served)
        final = replace(result, text=final_text, finish_reason="content_filter" if withheld else result.finish_reason)
        if withheld:
            final.tool_calls = []
        else:
            final.tool_calls = [replace(tc, arguments=inputs.vault.unmask(tc.arguments)) for tc in result.tool_calls]
        final.usage = served.usage

        if (
            cacheable
            and outcome is not None
            and outcome.clean
            and not withheld
            and result.finish_reason == "stop"
            and not result.tool_calls
        ):
            vector = to_pgvector(embed(optimized.last_user, state.settings.embed_dim)) if route.cache.semantic else None
            response = _cache_record(final_text, final.usage)
            meaning = meaning_key(optimized.last_user) if route.cache.semantic else None
            await state.store.cache_put(ctx.tenant, scope, context_hash, prompt_hash, vector, meaning, response,
                                        served.model, served.cost or Decimal(0), route.cache.ttl_s, ctx.id)  # fmt: skip

        body = api.completion_body(ctx.request_id, served.model, final)
        self.finish(ctx, "ok", 200)
        self._maybe_shadow(ctx, route_name, route, optimized, served, signals, outcome is not None and not withheld)
        return JSONResponse(body, headers=self._headers(ctx))

    def _estimate(self, plan: Plan, signals: Signals, request: ChatRequest, repair: bool) -> tuple[Decimal, int]:
        """Worst-case cost and tokens of serving this plan.

        Every cascade step plus the dearest fallback, or the dearest of the first model and its fallbacks; plus one
        schema-repair call when the route repairs. The output is the request's cap, or DEFAULT_OUTPUT_ESTIMATE when
        neither the client nor the route caps it.
        """
        output = request.max_tokens or DEFAULT_OUTPUT_ESTIMATE
        catalog = self.state.catalog

        def cost_of(model: str) -> Decimal:
            return catalog.cost(model, signals.prompt_tokens, output) or Decimal(0)

        one_call = signals.prompt_tokens + output
        dearest = max((cost_of(m) for m in [*plan.models, *plan.fallback]), default=Decimal(0))
        if plan.cascade is not None:
            cost = sum((cost_of(m) for m in plan.models), Decimal(0)) + max(
                (cost_of(m) for m in plan.fallback), default=Decimal(0)
            )
            calls = len(plan.models) + (1 if plan.fallback else 0)
        else:
            cost = max((cost_of(m) for m in [*plan.models[:1], *plan.fallback]), default=Decimal(0))
            calls = 1
        if repair:
            cost, calls = cost + dearest, calls + 1
        return cost, one_call * calls

    def _cacheable(self, route: Route, request: ChatRequest, inputs: InputOutcome) -> tuple[bool, str]:
        if not (route.cache.exact or route.cache.semantic):
            return False, "disabled"
        if request.tools or any(m.tool_calls or m.role == "tool" for m in request.messages):
            return False, "tool use"
        if inputs.contains_pii:
            return False, "PII in the request"
        if inputs.contains_secrets:
            return False, "secret in the request"
        if inputs.injection.signals:
            return False, "injection signals"
        if inputs.findings:
            return False, "guardrail findings"
        if request.temperature is not None and request.temperature > route.cache.max_temperature:
            return False, f"temperature {request.temperature} > {route.cache.max_temperature}"
        return True, ""

    async def _cache_lookup(
        self, ctx: Ctx, route: Route, request: ChatRequest, scope: str, context_hash: str, prompt_hash: str
    ) -> dict[str, Any] | None:
        store, metrics = self.state.store, self.state.metrics
        with _tracer.start_as_current_span("cache.lookup") as span:
            entry = await store.cache_exact(ctx.tenant, scope, context_hash, prompt_hash) if route.cache.exact else None
            kind = "hit_exact"
            single_turn = sum(1 for m in request.conversation) == 1
            if entry is None and route.cache.semantic and single_turn:
                vector = to_pgvector(embed(request.last_user, self.state.settings.embed_dim))
                meaning = meaning_key(request.last_user)
                entry = await store.cache_semantic(
                    ctx.tenant, scope, context_hash, vector, meaning, route.cache.threshold
                )
                kind = "hit_semantic"
            span.set_attribute("lcp.cache", kind if entry else "miss")
        metrics.cache.labels(ctx.tenant, kind if entry else "miss").inc()
        if entry is None:
            return None
        self.state.writer.put("cache_hit", {"entry_id": entry.id})
        ctx.rec["cache"] = kind
        ctx.rec["cache_saved_usd"] = entry.cost_usd
        ctx.rec["decision"]["cache_similarity"] = round(entry.similarity, 4)
        return {**entry.response, "model": entry.model}

    async def _serve_cached(
        self, ctx: Ctx, hit: dict[str, Any], request: ChatRequest, inputs: InputOutcome, rules: Any
    ) -> Response:
        """Answer from the cache (output guardrails still run, in case the policy changed)."""
        usage = Usage(int(hit["usage"]["prompt_tokens"]), int(hit["usage"]["completion_tokens"]))
        text = hit["text"]
        try:
            outcome = check_output(text, ctx.policy, rules, request.system, inputs, request.json_schema)
            text = outcome.text
            ctx.findings.extend(outcome.findings)
            finish = "stop"
        except GuardrailBlockedError as exc:
            ctx.findings.append(exc.finding)
            text, finish = WITHHELD, "content_filter"
        ctx.rec.update(
            model_served=hit["model"], provider="cache", prompt_tokens=0, completion_tokens=0, cost_usd=Decimal(0)
        )
        await self._settle(ctx, None, zero=True)
        self.finish(ctx, "ok", 200)
        result = ChatResult(text=text, finish_reason=finish, usage=usage)
        headers = self._headers(ctx)
        if not request.stream:
            return JSONResponse(api.completion_body(ctx.request_id, hit["model"], result), headers=headers)

        async def replay() -> AsyncIterator[bytes]:
            created = int(time.time())
            yield api.chunk(ctx.request_id, hit["model"], created, {"role": "assistant", "content": ""})
            for i in range(0, len(text), 24):
                yield api.chunk(ctx.request_id, hit["model"], created, {"content": text[i : i + 24]})
            yield api.chunk(ctx.request_id, hit["model"], created, {}, finish)
            yield api.usage_chunk(ctx.request_id, hit["model"], created, usage)
            yield b"data: [DONE]\n\n"

        return StreamingResponse(replay(), media_type="text/event-stream", headers=headers)

    def _record_served(self, ctx: Ctx, served: Served, saved: dict[str, int]) -> None:
        usage = served.usage
        cost = served.cost
        ctx.rec.update(
            model_served=served.model,
            provider=served.provider,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cost_usd=cost,
        )
        ctx.rec["decision"]["calls"] = [c.as_dict() for c in served.calls]
        if len([c for c in served.calls if c.outcome != "escalated"]) > 1 or any(
            c.outcome == "failed" for c in served.calls
        ):
            self.state.metrics.fallbacks.labels(str(ctx.rec.get("route"))).inc()
        model = self.state.catalog.model(served.model)
        if model is not None and model.price is not None and saved:
            ctx.rec["optimization"]["saved_usd"] = {
                k: str((model.price.input * v / Decimal(1_000_000)).quantize(Decimal("0.00000001")))
                for k, v in saved.items()
            }

    async def _settle(self, ctx: Ctx, served: Served | None, zero: bool = False) -> None:
        if ctx.reservation is None or ctx.reservation.settled:
            return
        cost = Decimal(0)
        tokens = 0
        if served is not None:
            cost = served.priced_cost
            tokens = served.usage.total
        try:
            await self.state.budgets.settle(ctx.reservation, cost, tokens)
        except Exception:
            log.exception("budget.settle_failed", request_id=str(ctx.id))

    # ------------------------------------------------------------------------- model calls
    def _trace_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        propagate.inject(headers)
        return headers

    async def _call(
        self, ctx: Ctx, name: str, request: ChatRequest, route: Route, deadline: float
    ) -> tuple[ChatResult, Call]:
        """Call one model with retries; raises ProviderError when it fails."""
        state = self.state
        model = state.catalog.models[name]
        call = Call(name, model.provider)
        adapter = state.registry.adapter(model.provider)
        breaker = state.registry.breaker(model.provider)
        attempts = Attempts()
        policy = RetryPolicy(max_attempts=route.retries + 1, base_delay_s=state.settings.retry_base_delay_s)
        started = time.perf_counter()
        with _tracer.start_as_current_span("provider.call") as span:
            span.set_attribute("lcp.model", name)
            span.set_attribute("lcp.provider", model.provider)
            try:
                result = await with_retries(
                    lambda: adapter.chat(model, request, max(0.1, deadline - time.monotonic()), self._trace_headers()),
                    breaker, policy, attempts, deadline,
                )  # fmt: skip
            except ProviderError as exc:
                status = "breaker_open" if isinstance(exc, BreakerOpenError) else str(exc.status)
                state.metrics.provider_errors.labels(model.provider, status).inc()
                call.outcome = "failed"
                raise
            finally:
                elapsed = time.perf_counter() - started
                ctx.provider_s += elapsed
                call.attempts = attempts.count
                call.errors = attempts.errors or []
                call.latency_ms = elapsed * 1000
                state.metrics.breaker.labels(model.provider).set(1 if breaker.state is BreakerState.OPEN else 0)
                span.set_attribute("lcp.attempts", attempts.count)
        call.usage = result.usage
        call.cost = state.catalog.cost(name, result.usage.prompt_tokens, result.usage.completion_tokens)
        call.outcome = "answered"
        state.latency.observe(name, call.latency_ms)
        return result, call

    async def _serve(self, ctx: Ctx, route: Route, plan: Plan, request: ChatRequest, signals: Signals) -> Served:
        """Run the plan: cascade, or the first model with fallbacks; repair invalid JSON once."""
        deadline = time.monotonic() + route.timeout_s
        calls: list[Call] = []
        errors: list[str] = []
        if plan.cascade is not None:
            wants_logprobs = Escalation.LOW_CONFIDENCE in plan.cascade.escalate_on
            cascade_request = replace(request, logprobs=request.logprobs or wants_logprobs)
            chain = [*plan.models, *plan.fallback]
            last_answer: tuple[ChatResult, str] | None = None
            for index, name in enumerate(chain):
                try:
                    result, call = await self._call(ctx, name, cascade_request, route, deadline)
                except ProviderError as exc:
                    calls.append(
                        Call(name, exc.provider, outcome="failed", errors=[f"{exc.status} {exc.message[:80]}"])
                    )
                    errors.append(f"{name}: {exc.status}")
                    continue
                calls.append(call)
                last_answer = (result, name)
                reason = escalation_reason(result, request, signals.task, plan.cascade)
                if reason is None or index == len(chain) - 1:
                    return Served(result, name, calls)
                call.outcome = "escalated"
                plan.reasons.append(f"{name} answer escalated: {reason}")
                ctx.rec["decision"]["reasons"] = plan.reasons
                ctx.rec["decision"]["summary"] = plan.summary
            if last_answer is not None:
                return Served(last_answer[0], last_answer[1], calls)
            raise NoModelError(errors)

        chain = list(dict.fromkeys([*plan.models[:1], *plan.fallback, *plan.models[1:]]))
        for name in chain:
            try:
                result, call = await self._call(ctx, name, request, route, deadline)
            except ProviderError as exc:
                calls.append(Call(name, exc.provider, outcome="failed", errors=[f"{exc.status} {exc.message[:80]}"]))
                errors.append(f"{name}: {exc.status}")
                if name != chain[-1]:
                    plan.reasons.append(f"{name} failed ({exc.status}); falling back")
                    ctx.rec["decision"]["reasons"] = plan.reasons
                    ctx.rec["decision"]["summary"] = plan.summary
                continue
            calls.append(call)
            if request.json_schema is not None and route.optimize.enforce_schema and not result.tool_calls:
                problem = schema_errors(result.text, request.json_schema)
                if problem:
                    repaired = await self._repair(ctx, name, request, route, deadline, result, problem, calls)
                    if repaired is not None:
                        result = repaired
            return Served(result, name, calls)
        raise NoModelError(errors)

    async def _repair(
        self, ctx: Ctx, name: str, request: ChatRequest, route: Route, deadline: float,
        result: ChatResult, problem: str, calls: list[Call],
    ) -> ChatResult | None:  # fmt: skip
        """One more call asking the same model to fix its JSON."""
        fix = request.with_messages(
            (*request.messages, ChatMessage("assistant", result.text),
             ChatMessage("user", f"Your answer was not valid ({problem}). Reply with the corrected JSON only."))
        )  # fmt: skip
        try:
            repaired, call = await self._call(ctx, name, fix, route, deadline)
        except ProviderError:
            return None
        call.outcome = "repaired"
        calls.append(call)
        ctx.rec["decision"].setdefault("reasons", []).append(f"schema repair on {name}: {problem}")
        return repaired

    # ------------------------------------------------------------------------------ streaming
    async def _open_stream(
        self, ctx: Ctx, plan: Plan, request: ChatRequest, route: Route
    ) -> tuple[str, Delta, AsyncIterator[Delta], list[Call], float]:
        """Start streaming from the first model that produces a first delta (fallback before the first byte)."""
        state = self.state
        deadline = time.monotonic() + route.timeout_s
        chain = list(dict.fromkeys([*plan.models[:1], *plan.fallback, *plan.models[1:]]))
        if plan.cascade is not None:
            plan.reasons.append("streaming: the cascade's checks need the whole answer, so its first model streams")
        calls: list[Call] = []
        errors: list[str] = []
        for name in chain:
            model = state.catalog.models[name]
            breaker = state.registry.breaker(model.provider)
            call = Call(name, model.provider)
            calls.append(call)
            if not breaker.allow():
                call.outcome, call.errors = "failed", ["circuit breaker open"]
                errors.append(f"{name}: breaker open")
                continue
            started = time.perf_counter()
            iterator = (
                state.registry.adapter(model.provider)
                .stream(model, request, max(0.1, deadline - time.monotonic()), self._trace_headers())
                .__aiter__()
            )
            call.attempts = 1
            try:
                first = await asyncio.wait_for(iterator.__anext__(), timeout=max(0.1, deadline - time.monotonic()))
            except (ProviderError, TimeoutError, StopAsyncIteration) as exc:
                status = exc.status if isinstance(exc, ProviderError) else 504
                if not isinstance(exc, ProviderError) or exc.retryable:
                    breaker.record_failure()
                call.outcome, call.errors = "failed", [f"{status}"]
                errors.append(f"{name}: {status}")
                ctx.provider_s += time.perf_counter() - started
                plan.reasons.append(f"{name} failed before the first token ({status}); falling back")
                continue
            breaker.record_success()
            call.outcome = "answered"
            return name, first, iterator, calls, started
        raise NoModelError(errors)

    async def _stream(
        self, ctx: Ctx, route_name: str, route: Route, plan: Plan, request: ChatRequest, inputs: InputOutcome,
        signals: Signals, cache: tuple[bool, str, str, str],
    ) -> Response:  # fmt: skip
        state = self.state
        rules = ctx.policy.effective_guardrails(route)
        name, first, iterator, calls, started = await self._open_stream(ctx, plan, request, route)
        ctx.rec["decision"].update(reasons=plan.reasons, summary=plan.summary)
        ctx.rec["model_served"] = name
        ctx.rec["provider"] = calls[-1].provider
        guard = StreamGuard(OutputGuard(ctx.policy, rules, request.system, inputs))
        created = int(time.time())
        cacheable, scope, context_hash, prompt_hash = cache
        headers = self._headers(ctx)

        async def events() -> AsyncIterator[bytes]:
            usage: Usage | None = None
            finish = "stop"
            text_parts: list[str] = []
            raw_parts: list[str] = []
            tool_calls = []
            ttft: float | None = None
            withheld = False
            completed = False
            try:
                yield api.chunk(ctx.request_id, name, created, {"role": "assistant", "content": ""})
                delta: Delta | None = first
                while delta is not None:
                    if delta.text:
                        raw_parts.append(delta.text)
                        out = guard.feed(delta.text)
                        if out:
                            ttft = ttft if ttft is not None else time.perf_counter() - ctx.started
                            text_parts.append(out)
                            yield api.chunk(ctx.request_id, name, created, {"content": out})
                    if delta.tool_call is not None:
                        tc = replace(delta.tool_call, arguments=inputs.vault.unmask(delta.tool_call.arguments))
                        tool_calls.append(tc)
                        yield api.chunk(ctx.request_id, name, created, {"tool_calls": [{"index": len(tool_calls) - 1,
                                        **api.tool_calls_json([tc])[0]}]})  # fmt: skip
                    if delta.usage is not None:
                        usage = delta.usage
                    if delta.finish_reason is not None:
                        finish = delta.finish_reason
                    delta = await anext(iterator, None)
                rest, _valid = guard.finish(request.json_schema)
                if rest:
                    text_parts.append(rest)
                    yield api.chunk(ctx.request_id, name, created, {"content": rest})
                completed = True
            except GuardrailBlockedError as exc:
                ctx.findings.append(exc.finding)
                withheld, finish = True, "content_filter"
                yield api.chunk(ctx.request_id, name, created, {"content": "\n[" + WITHHELD + "]"})
            except ProviderError as exc:
                finish = "error"
                ctx.rec["error"] = f"stream broke: {exc.status}"
                yield api.error_chunk(
                    api.APIError(502, "the provider's stream broke off", "provider_stream_error", "server_error")
                )
            finally:
                elapsed = time.perf_counter() - started
                ctx.provider_s += elapsed
                call = calls[-1]
                call.latency_ms = elapsed * 1000
                raw = "".join(raw_parts)
                call.usage = usage or Usage(request.prompt_tokens(), count_tokens(raw))
                call.cost = state.catalog.cost(name, call.usage.prompt_tokens, call.usage.completion_tokens)
                served = Served(ChatResult(raw, finish), name, calls)
                ctx.findings.extend(f for f in guard.guard.findings if f not in ctx.findings)
                self._record_served(ctx, served, {})
                ctx.rec["ttft_ms"] = round(ttft * 1000, 2) if ttft is not None else None
                await self._settle(ctx, served)
                if completed:
                    state.latency.observe(name, call.latency_ms)
                status = "ok" if completed or withheld else "error"
                self.finish(ctx, status, 200, ctx.rec.get("error"))
            if completed and not withheld:
                yield api.chunk(ctx.request_id, name, created, {}, finish)
                if (
                    cacheable
                    and not guard.guard.findings
                    and not guard.guard.contains_pii
                    and finish == "stop"
                    and not tool_calls
                ):
                    text = "".join(text_parts)
                    vector = (
                        to_pgvector(embed(request.last_user, state.settings.embed_dim))
                        if route.cache.semantic
                        else None
                    )
                    response = _cache_record(text, call.usage)
                    meaning = meaning_key(request.last_user) if route.cache.semantic else None
                    await state.store.cache_put(ctx.tenant, scope, context_hash, prompt_hash, vector, meaning,
                                                response, name, call.cost or Decimal(0), route.cache.ttl_s,
                                                ctx.id)  # fmt: skip
                self._maybe_shadow(ctx, route_name, route, request, served, signals, True)
            elif withheld:
                yield api.chunk(ctx.request_id, name, created, {}, finish)
            yield api.usage_chunk(ctx.request_id, name, created, call.usage)
            yield b"data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream", headers=headers)

    # --------------------------------------------------------------------------------- shadow
    def _maybe_shadow(
        self,
        ctx: Ctx,
        route_name: str,
        route: Route,
        request: ChatRequest,
        served: Served,
        signals: Signals,
        clean: bool,
    ) -> None:
        shadow = route.shadow
        if shadow is None or not clean or ctx.rec["flagged"] or ctx.rec["decision"].get("downgraded"):
            return
        if shadow.model == served.model or not self.state.catalog.available(shadow.model):
            return
        if random.random() >= shadow.sample:  # noqa: S311 - sampling, not security
            return
        ctx.rec["shadow"] = True
        self.state.spawn(self._shadow(ctx, route_name, route, request, served, signals))

    async def _shadow(
        self, ctx: Ctx, route_name: str, route: Route, request: ChatRequest, served: Served, signals: Signals
    ) -> None:
        """Call the candidate model off the request path and record the comparison."""
        state = self.state
        assert route.shadow is not None  # noqa: S101 - checked by the caller
        if state.shadow_slots.locked():
            return
        async with state.shadow_slots:
            candidate = route.shadow.model
            record: dict[str, Any] = {
                "tenant_id": ctx.tenant, "route": route_name, "request_id": ctx.id, "primary_model": served.model,
                "candidate_model": candidate, "task": signals.task, "primary_cost_usd": served.cost,
                "primary_latency_ms": sum(c.latency_ms for c in served.calls),
            }  # fmt: skip
            # shadow spend is reserved like a request, against the tenant's own budgets (never a team's or key's):
            # a shadow call that would cross a hard limit is skipped, not charged afterwards
            budgets = [b for b in await state.tenant_budgets(ctx.tenant) if b.scope == "tenant"]
            output = request.max_tokens or DEFAULT_OUTPUT_ESTIMATE
            estimate = state.catalog.cost(candidate, signals.prompt_tokens, output) or Decimal(0)
            try:
                reservation = await state.budgets.reserve(budgets, estimate, signals.prompt_tokens + output, ctx.at)
            except BudgetExceededError:
                return
            served_call: Call | None = None
            try:
                result, served_call = await self._call(
                    ctx, candidate, replace(request, stream=False), route, time.monotonic() + route.timeout_s
                )
            except ProviderError as exc:
                record["candidate_error"] = f"{exc.status} {exc.message[:80]}"
            else:
                record.update(candidate_cost_usd=served_call.cost, candidate_latency_ms=served_call.latency_ms,
                              agreement=agreement(served.result.text, result.text, signals.task))  # fmt: skip
            finally:
                cost = served_call.cost if served_call is not None and served_call.cost is not None else Decimal(0)
                used = served_call.usage.total if served_call is not None else 0
                await state.budgets.settle(reservation, cost, used)
            state.writer.put("shadow", record)

    # ----------------------------------------------------------------------------- embeddings
    async def embeddings(self, ctx: Ctx, body: api.EmbeddingsBody) -> Response:
        """Serve `/v1/embeddings` for the models in the tenant's `embedding_models`."""
        state = self.state
        texts = body.texts()
        ctx.rec.update(model_requested=body.model, route=f"embed:{body.model}", strategy="pinned", task="embedding")
        if body.model not in ctx.policy.embedding_models or not state.catalog.available(body.model):
            raise api.APIError(
                404, f"embedding model {body.model!r} is not available for this tenant", "model_not_found"
            )
        rules = ctx.policy.guardrails
        request = ChatRequest(messages=tuple(ChatMessage("user", t) for t in texts))
        try:
            inputs = check_input(request, ctx.policy, rules)
        except GuardrailBlockedError as exc:
            ctx.findings.append(exc.finding)
            self.finish(ctx, "blocked", 400, str(exc))
            raise api.APIError(
                400, f"blocked by the gateway's input policy ({exc.finding.rule})", "guardrail_blocked"
            ) from exc
        ctx.findings.extend(inputs.findings)
        texts = [m.content for m in inputs.request.messages]
        model = state.catalog.models[body.model]
        tokens = sum(count_tokens(t) for t in texts)
        estimate = state.catalog.cost(body.model, tokens, 0) or Decimal(0)
        budgets = applicable(await state.tenant_budgets(ctx.tenant), ctx.key.team_id, ctx.key.id)
        try:
            ctx.reservation = await state.budgets.reserve(budgets, estimate, tokens, ctx.at)
        except BudgetExceededError as exc:
            self.finish(ctx, "budget", 429, str(exc))
            raise api.APIError(429, str(exc), "budget_exceeded", "insufficient_quota") from exc
        adapter = state.registry.adapter(model.provider)
        attempts = Attempts()
        started = time.perf_counter()
        try:
            result = await with_retries(
                lambda: adapter.embed(model, texts, 30.0, self._trace_headers()),
                state.registry.breaker(model.provider), RetryPolicy(max_attempts=3), attempts, time.monotonic() + 30,
            )  # fmt: skip
        except ProviderError as exc:
            await self._settle(ctx, None)
            self.finish(ctx, "error", 502, str(exc))
            raise api.APIError(502, "the embedding provider failed", "provider_unavailable", "server_error") from exc
        finally:
            ctx.provider_s += time.perf_counter() - started
        used = result.prompt_tokens or tokens
        cost = state.catalog.cost(body.model, used, 0)
        if ctx.reservation is not None:
            await state.budgets.settle(ctx.reservation, cost or Decimal(0), used)
        ctx.rec.update(model_served=body.model, provider=model.provider, prompt_tokens=used, cost_usd=cost)
        self.finish(ctx, "ok", 200)
        data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(result.vectors)]
        return JSONResponse(
            {
                "object": "list",
                "data": data,
                "model": body.model,
                "usage": {"prompt_tokens": used, "total_tokens": used},
            },
            headers=self._headers(ctx),
        )
