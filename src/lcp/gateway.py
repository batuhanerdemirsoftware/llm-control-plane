"""The data plane: an OpenAI-compatible HTTP API in front of the providers.

    POST /v1/chat/completions   chat (JSON or SSE stream)
    POST /v1/embeddings         embeddings
    GET  /v1/models             the routes and models this key may use
    GET  /healthz, /readyz      liveness, readiness (database reachable)
    GET  /metrics               Prometheus metrics (bearer METRICS_TOKEN)

Authentication: `Authorization: Bearer lcp_<id>_<secret>` (or `x-api-key`). Errors use the OpenAI error shape.
"""

from __future__ import annotations

import hmac
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from opentelemetry import context as otel_context
from opentelemetry import propagate
from prometheus_client import generate_latest
from pydantic import ValidationError

from lcp import openai_api as api
from lcp.catalog import Catalog, load_catalog
from lcp.keys import load_or_create_secret, parse_key, resolve_pepper, verify_secret
from lcp.logging import configure_logging
from lcp.pipeline import Ctx, Pipeline
from lcp.settings import Settings
from lcp.signals import default_classifier
from lcp.state import GatewayState
from lcp.store import KeyRecord, Store, Writer, make_pool
from lcp.telemetry import current_trace_id, init_tracing, tracer

log = structlog.get_logger(__name__)
_tracer = tracer("lcp.gateway")


async def _release_after(chunks: Any, state: GatewayState, slot: str) -> AsyncIterator[Any]:
    """Pass a stream's chunks through and release its concurrency slot when it ends, fails or is cancelled."""
    try:
        async for chunk in chunks:
            yield chunk
    finally:
        state.limiter.release(slot)


async def read_limited(request: Request, limit: int) -> bytes:
    """The request body, refusing more than `limit` bytes even without a Content-Length."""
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise api.APIError(413, f"request body is larger than {limit} bytes", "request_too_large")
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise api.APIError(413, f"request body is larger than {limit} bytes", "request_too_large")
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(
    settings: Settings | None = None,
    catalog: Catalog | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Build the gateway app; tests may pass a catalog and an HTTP client (for example to the simulator in-process)."""
    settings = settings or Settings()
    configure_logging(settings.log_level, settings.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        init_tracing(settings.otel_service_name)
        pool = make_pool(settings.database_url)
        await pool.open(wait=True, timeout=30)
        writer = Writer(pool, settings.log_flush_interval_s, settings.log_batch_size)
        writer.start()
        client = http_client or httpx.AsyncClient(
            limits=httpx.Limits(max_connections=1000, max_keepalive_connections=200), timeout=httpx.Timeout(60.0)
        )
        state = GatewayState(
            settings=settings,
            catalog=catalog or load_catalog(settings.catalog_path, settings.pricing_path),
            store=Store(pool),
            writer=writer,
            client=client,
            pepper=resolve_pepper(settings.key_pepper, settings.keys_dir),
            classifier=default_classifier(),
        )
        app.state.lcp = state
        app.state.pipeline = Pipeline(state)
        app.state.metrics_token = load_or_create_secret(settings.keys_dir / "metrics-token")
        log.info("gateway.started", providers=sorted(state.registry.adapters), prices_as_of=state.catalog.prices_as_of)
        try:
            yield
        finally:
            for task in list(state.background):
                task.cancel()
            await writer.stop()
            if http_client is None:
                await client.aclose()
            await pool.close()

    app = FastAPI(title="LLM Control Plane gateway", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.exception_handler(api.APIError)
    async def api_error(_: Request, exc: api.APIError) -> JSONResponse:
        return JSONResponse(exc.body(), status_code=exc.status, headers=exc.headers)

    async def authenticate(request: Request) -> KeyRecord:
        state: GatewayState = request.app.state.lcp
        header = request.headers.get("authorization", "")
        token = header[7:].strip() if header.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
        # failed authentications per client address are limited before any lookup, so guessing key ids costs
        # neither database queries nor memory (behind a proxy this is the proxy's address: limit there too)
        client = f"auth-fail:{request.client.host if request.client else '-'}"
        failures_rpm = state.settings.auth_failures_per_minute
        if wait := state.limiter.peek(client, failures_rpm):
            raise api.APIError(429, "too many failed authentications from this address", "rate_limit_exceeded",
                               "rate_limit_error", {"retry-after": str(max(1, round(wait)))})  # fmt: skip
        parsed = parse_key(token)
        key = await state.key(parsed[0]) if parsed is not None else None
        if parsed is None or key is None or key.revoked or not verify_secret(state.pepper, parsed[1], key.secret_hash):
            state.limiter.check(client, failures_rpm)
            if parsed is None:
                raise api.APIError(401, "missing or malformed API key", "invalid_api_key", "authentication_error")
            raise api.APIError(401, "invalid or revoked API key", "invalid_api_key", "authentication_error")
        return key

    def rate_limit(state: GatewayState, key: KeyRecord) -> None:
        wait = state.limiter.check(f"key:{key.id}", key.rpm or state.settings.default_rpm)
        if not wait:
            wait = state.limiter.check(f"tenant:{key.tenant_id}", key.tenant_rpm or state.settings.tenant_rpm)
        if wait:
            state.metrics.requests.labels(key.tenant_id, "-", "-", "rate_limited", "off").inc()
            raise api.APIError(429, "rate limit reached for this API key or tenant", "rate_limit_exceeded",
                               "rate_limit_error", {"retry-after": str(max(1, round(wait)))})  # fmt: skip

    async def handle(
        request: Request,
        parse: Callable[[bytes], api.ChatCompletionBody | api.EmbeddingsBody],
        serve: Callable[[Pipeline, Ctx, Any], Awaitable[Response]],
    ) -> Response:
        state: GatewayState = request.app.state.lcp
        token = otel_context.attach(propagate.extract(dict(request.headers)))
        try:
            with _tracer.start_as_current_span("gateway.request") as span:
                key = await authenticate(request)
                span.set_attribute("lcp.tenant", key.tenant_id)
                rate_limit(state, key)
                slot = f"key:{key.id}"
                if not state.limiter.acquire(slot, state.settings.max_concurrent_per_key):
                    raise api.APIError(
                        429, "too many concurrent requests for this API key", "concurrency_limit", "rate_limit_error",
                        {"retry-after": "1"},
                    )  # fmt: skip
                try:
                    raw = await read_limited(request, state.settings.max_body_bytes)
                    try:
                        body = parse(raw)
                    except ValidationError as exc:
                        first = exc.errors()[0]
                        where = ".".join(str(p) for p in first["loc"])
                        raise api.APIError(400, f"{where}: {first['msg']}", "invalid_request") from exc
                    active = await state.policy(key.tenant_id)
                    if active is None:
                        raise api.APIError(503, "this tenant has no valid active policy", "no_policy", "server_error")
                    pipeline: Pipeline = request.app.state.pipeline
                    ctx = pipeline.new_ctx(key, active.version, active.policy, current_trace_id())
                    response = await serve(pipeline, ctx, body)
                    if isinstance(response, StreamingResponse):
                        # a stream holds its slot until its last chunk, not until the handler returns
                        response.body_iterator = _release_after(response.body_iterator, state, slot)
                        slot = ""
                    return response
                finally:
                    if slot:
                        state.limiter.release(slot)
        finally:
            otel_context.detach(token)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        idem = request.headers.get("idempotency-key")

        async def serve(pipeline: Pipeline, ctx: Ctx, body: api.ChatCompletionBody) -> Response:
            return await pipeline.chat(ctx, body, idem)

        return await handle(request, api.ChatCompletionBody.model_validate_json, serve)

    @app.post("/v1/embeddings")
    async def embeddings(request: Request) -> Response:
        async def serve(pipeline: Pipeline, ctx: Ctx, body: api.EmbeddingsBody) -> Response:
            return await pipeline.embeddings(ctx, body)

        return await handle(request, api.EmbeddingsBody.model_validate_json, serve)

    @app.get("/v1/models")
    async def models(request: Request) -> JSONResponse:
        state: GatewayState = request.app.state.lcp
        key = await authenticate(request)
        active = await state.policy(key.tenant_id)
        if active is None:
            raise api.APIError(503, "this tenant has no valid active policy", "no_policy", "server_error")
        names = [r for r in active.policy.routes if key.routes is None or r in key.routes]
        names += [
            m for m in (*active.policy.allowed_models, *active.policy.embedding_models) if state.catalog.available(m)
        ]
        created = int(time.time())
        return JSONResponse(
            {
                "object": "list",
                "data": [{"id": n, "object": "model", "created": created, "owned_by": key.tenant_id} for n in names],
            }
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request) -> JSONResponse:
        state: GatewayState = request.app.state.lcp
        try:
            async with state.store.pool.connection() as conn:
                await conn.execute("select 1")
        except Exception:
            return JSONResponse({"status": "database unavailable"}, status_code=503)
        return JSONResponse({"status": "ready"})

    @app.get("/metrics")
    async def metrics(request: Request) -> Response:
        expected: str = request.app.state.metrics_token
        supplied = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(supplied.encode(), expected.encode()):
            return PlainTextResponse("unauthorized", status_code=401)
        state: GatewayState = request.app.state.lcp
        return Response(generate_latest(state.metrics.registry), media_type="text/plain; version=0.0.4")

    return app
