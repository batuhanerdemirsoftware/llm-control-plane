"""The simulator's HTTP API: each simulated provider speaks its own wire format under `/<provider>/`.

=============  ====================================================================================
dialect        endpoints (prefixed with /<provider>)
=============  ====================================================================================
openai         POST /v1/chat/completions (SSE with ``stream``), POST /v1/embeddings, GET /v1/models
anthropic      POST /v1/messages (SSE events with ``stream``)
gemini         POST /v1beta/models/<model>:generateContent, :streamGenerateContent?alt=sse,
               :embedContent, :batchEmbedContents
ollama         POST /api/chat (NDJSON stream by default), POST /api/embed, GET /api/tags
=============  ====================================================================================

Only the parts of each format the gateway's adapters use are reproduced. Credentials are checked the way each
provider expects them (bearer token, ``x-api-key``, ``x-goog-api-key``; none for Ollama), so an adapter that
sends them wrongly fails here too.
"""

from __future__ import annotations

import hmac
import json
import math
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from opentelemetry import propagate, trace

from simprov.config import SimModel
from simprov.engine import Engine, Failure, Fault, Reply
from simprov.solver import Message, Problem, Tool
from simprov.text import count_tokens

SCHEMA_MARKER = "Respond with JSON only, matching this JSON Schema:"


def _flatten(content: Any) -> str:
    """Text of a message content given as a string or as a list of typed parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out: list[str] = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict):
                if "text" in part:
                    out.append(str(part["text"]))
                elif part.get("type") == "tool_result":
                    out.append(_flatten(part.get("content")))
                elif "functionResponse" in part:
                    out.append(json.dumps(part["functionResponse"].get("response", {})))
        return "\n".join(out)
    return str(content)


def _schema_from_system(system: str) -> tuple[str, dict[str, Any] | None]:
    """Adapters for providers without a schema field put the schema in the system prompt."""
    if SCHEMA_MARKER not in system:
        return system, None
    head, _, tail = system.partition(SCHEMA_MARKER)
    try:
        schema, _end = json.JSONDecoder().raw_decode(tail.strip())
    except ValueError:
        return system, None
    return head.strip(), schema if isinstance(schema, dict) else None


class SimError(Exception):
    """A failure to report in the provider's own error format."""

    def __init__(self, failure: Failure) -> None:
        super().__init__(failure.kind)
        self.failure = failure


def create_app(engine: Engine, api_key: str, admin_token: str) -> FastAPI:
    """Build the simulator app."""
    app = FastAPI(title="simprov", docs_url=None, redoc_url=None, openapi_url=None)
    tracer = trace.get_tracer("simprov")

    @app.middleware("http")
    async def traced(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        """Join the caller's trace, so app -> gateway -> provider shows as one trace."""
        parent = propagate.extract(dict(request.headers))
        name = f"simulated {request.method} {request.url.path}"
        with tracer.start_as_current_span(name, context=parent, kind=trace.SpanKind.SERVER) as span:
            span.set_attribute("simulated", True)
            response = await call_next(request)
            span.set_attribute("http.status_code", response.status_code)
            return response

    def provider_model(provider: str, name: str, dialect: str) -> SimModel:
        if engine.config.dialect_of(provider) != dialect:
            raise HTTPException(404, "no such provider")
        model = engine.model(provider, name)
        if model is None:
            raise HTTPException(404, f"model {name!r} not found")
        return model

    def check_key(supplied: str | None) -> None:
        if not supplied or not hmac.compare_digest(supplied.encode(), api_key.encode()):
            raise HTTPException(401, "invalid api key")

    def check_admin(request: Request) -> None:
        supplied = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not admin_token or not hmac.compare_digest(supplied.encode(), admin_token.encode()):
            raise HTTPException(401, "admin token required")

    async def run(model: SimModel, problem: Problem, max_tokens: int | None) -> Reply:
        failure = engine.roll_failure(model)
        if failure is not None:
            if failure.status == 0:
                await engine.hang()
            raise SimError(failure)
        return engine.plan(problem, max_tokens)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    # ------------------------------------------------------------------ admin: faults and stats
    @app.get("/_sim/stats")
    async def stats(request: Request) -> dict[str, Any]:
        check_admin(request)
        return {**asdict(engine.stats), "faults": {k: asdict(v) for k, v in engine.faults.items()}}

    @app.post("/_sim/faults")
    async def set_faults(request: Request) -> dict[str, Any]:
        """Body: {"<provider or model>": {"error_rate": 1.0, "status": 503, "latency_multiplier": 1.0}} or {}."""
        check_admin(request)
        body = await request.json()
        engine.faults = {key: Fault(**value) for key, value in body.items()}
        return {k: asdict(v) for k, v in engine.faults.items()}

    @app.post("/_sim/reset")
    async def reset(request: Request) -> dict[str, str]:
        check_admin(request)
        engine.faults = {}
        engine.stats.calls.clear()
        engine.stats.failures.clear()
        return {"status": "reset"}

    # ------------------------------------------------------------------------------- openai
    def openai_error(failure: Failure) -> JSONResponse:
        kind = "rate_limit_exceeded" if failure.status == 429 else "server_error"
        headers = {"retry-after": "1"} if failure.status == 429 else {}
        body = {"error": {"message": f"simulated {failure.kind}", "type": kind, "code": kind}}
        return JSONResponse(body, status_code=failure.status, headers=headers)

    def openai_problem(model: SimModel, body: dict[str, Any]) -> Problem:
        system_parts: list[str] = []
        messages: list[Message] = []
        for m in body.get("messages", []):
            role = m.get("role", "user")
            text = _flatten(m.get("content"))
            if role in ("system", "developer"):
                system_parts.append(text)
            else:
                messages.append(Message(role, text))
        schema = None
        fmt = body.get("response_format") or {}
        if fmt.get("type") == "json_schema":
            schema = fmt.get("json_schema", {}).get("schema")
        tools = tuple(
            Tool(t["function"]["name"], t["function"].get("description", ""), t["function"].get("parameters", {}))
            for t in body.get("tools") or []
            if t.get("type") == "function"
        )
        return Problem(model, "\n".join(system_parts), messages, schema, tools, body.get("tool_choice") == "none")

    def openai_logprobs(reply: Reply) -> dict[str, Any]:
        lp = math.log(reply.solution.confidence)
        return {"content": [{"token": p, "logprob": lp, "bytes": None, "top_logprobs": []} for p in reply.pieces]}

    @app.post("/{provider}/v1/chat/completions")
    async def openai_chat(provider: str, request: Request) -> Response:
        check_key(request.headers.get("authorization", "").removeprefix("Bearer ").strip())
        body = await request.json()
        model = provider_model(provider, body.get("model", ""), "openai")
        problem = openai_problem(model, body)
        max_tokens = body.get("max_completion_tokens") or body.get("max_tokens")
        try:
            reply = await run(model, problem, max_tokens)
        except SimError as exc:
            return openai_error(exc.failure)
        rid = f"chatcmpl-sim-{uuid.uuid4().hex[:20]}"
        created = int(time.time())
        usage = {
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
            "total_tokens": reply.prompt_tokens + reply.completion_tokens,
        }
        tool_calls = None
        if reply.solution.tool_call:
            name, args = reply.solution.tool_call
            tool_calls = [
                {"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args)}}
            ]  # fmt: skip
        if not body.get("stream"):
            await engine.wait(reply)
            message: dict[str, Any] = {"role": "assistant", "content": None if tool_calls else reply.text}
            if tool_calls:
                message["tool_calls"] = tool_calls
            choice: dict[str, Any] = {"index": 0, "message": message, "finish_reason": reply.finish_reason}
            if body.get("logprobs"):
                choice["logprobs"] = openai_logprobs(reply)
            return JSONResponse(
                {"id": rid, "object": "chat.completion", "created": created, "model": model.name,
                 "choices": [choice], "usage": usage}
            )  # fmt: skip

        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

        async def events() -> AsyncIterator[bytes]:
            def chunk(delta: dict[str, Any], finish: str | None = None, extra: dict[str, Any] | None = None) -> bytes:
                choice = {"index": 0, "delta": delta, "finish_reason": finish, **(extra or {})}
                data = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model.name,
                        "choices": [choice]}  # fmt: skip
                return f"data: {json.dumps(data)}\n\n".encode()

            yield chunk({"role": "assistant", "content": ""})
            if tool_calls:
                await engine.wait(reply)
                yield chunk({"tool_calls": [{**tool_calls[0], "index": 0}]})
            else:
                lp = math.log(reply.solution.confidence)
                async for text in engine.stream(reply):
                    extra = (
                        {"logprobs": {"content": [{"token": text, "logprob": lp}]}} if body.get("logprobs") else None
                    )
                    yield chunk({"content": text}, extra=extra)
            yield chunk({}, reply.finish_reason)
            if include_usage:
                tail = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model.name,
                        "choices": [], "usage": usage}  # fmt: skip
                yield f"data: {json.dumps(tail)}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/{provider}/v1/embeddings")
    async def openai_embeddings(provider: str, request: Request) -> Response:
        check_key(request.headers.get("authorization", "").removeprefix("Bearer ").strip())
        body = await request.json()
        model = provider_model(provider, body.get("model", ""), "openai")
        if model.kind != "embedding":
            raise HTTPException(400, "not an embedding model")
        texts = body.get("input", [])
        texts = [texts] if isinstance(texts, str) else list(texts)
        failure = engine.roll_failure(model)
        if failure is not None:
            return openai_error(failure)
        vectors = await engine.embed(model, texts)
        tokens = sum(count_tokens(t) for t in texts)
        return JSONResponse(
            {"object": "list", "model": model.name,
             "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)],
             "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}
        )  # fmt: skip

    @app.get("/{provider}/v1/models")
    async def openai_models(provider: str, request: Request) -> dict[str, Any]:
        check_key(request.headers.get("authorization", "").removeprefix("Bearer ").strip())
        if engine.config.dialect_of(provider) != "openai":
            raise HTTPException(404, "no such provider")
        return {
            "object": "list",
            "data": [{"id": m.name, "object": "model"} for m in engine.config.provider_models(provider)],
        }

    # ---------------------------------------------------------------------------- anthropic
    def anthropic_error(failure: Failure) -> JSONResponse:
        kind = "rate_limit_error" if failure.status == 429 else "api_error"
        body = {"type": "error", "error": {"type": kind, "message": f"simulated {failure.kind}"}}
        return JSONResponse(
            body, status_code=failure.status, headers={"retry-after": "1"} if failure.status == 429 else {}
        )

    @app.post("/{provider}/v1/messages")
    async def anthropic_messages(provider: str, request: Request) -> Response:
        check_key(request.headers.get("x-api-key"))
        if not request.headers.get("anthropic-version"):
            raise HTTPException(400, "anthropic-version header required")
        body = await request.json()
        model = provider_model(provider, body.get("model", ""), "anthropic")
        if not isinstance(body.get("max_tokens"), int):
            raise HTTPException(400, "max_tokens is required")
        system, schema = _schema_from_system(_flatten(body.get("system")))
        messages = []
        for m in body.get("messages", []):
            raw = m.get("content")
            is_tool_result = isinstance(raw, list) and any(
                isinstance(p, dict) and p.get("type") == "tool_result" for p in raw
            )
            messages.append(Message("tool" if is_tool_result else m.get("role", "user"), _flatten(raw)))
        tools = tuple(
            Tool(t["name"], t.get("description", ""), t.get("input_schema", {})) for t in body.get("tools") or []
        )
        tool_none = (body.get("tool_choice") or {}).get("type") == "none"
        problem = Problem(model, system, messages, schema, tools, tool_none)
        try:
            reply = await run(model, problem, body["max_tokens"])
        except SimError as exc:
            return anthropic_error(exc.failure)
        mid = f"msg_sim_{uuid.uuid4().hex[:20]}"
        stop = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}[reply.finish_reason]
        content: list[dict[str, Any]] = [{"type": "text", "text": reply.text}]
        if reply.solution.tool_call:
            name, args = reply.solution.tool_call
            content = [{"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex[:12]}", "name": name, "input": args}]
        usage = {"input_tokens": reply.prompt_tokens, "output_tokens": reply.completion_tokens}
        if not body.get("stream"):
            await engine.wait(reply)
            return JSONResponse(
                {"id": mid, "type": "message", "role": "assistant", "model": model.name, "content": content,
                 "stop_reason": stop, "stop_sequence": None, "usage": usage}
            )  # fmt: skip

        async def events() -> AsyncIterator[bytes]:
            def event(name: str, data: dict[str, Any]) -> bytes:
                return f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n".encode()

            start: dict[str, Any] = {
                "id": mid, "type": "message", "role": "assistant", "model": model.name, "content": [],
                     "stop_reason": None,
                     "usage": {"input_tokens": reply.prompt_tokens, "output_tokens": 1}}  # fmt: skip
            yield event("message_start", {"message": start})
            if reply.solution.tool_call:
                await engine.wait(reply)
                block = {**content[0], "input": {}}
                yield event("content_block_start", {"index": 0, "content_block": block})
                partial = json.dumps(content[0]["input"])
                yield event(
                    "content_block_delta", {"index": 0, "delta": {"type": "input_json_delta", "partial_json": partial}}
                )
            else:
                yield event("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}})
                async for text in engine.stream(reply):
                    yield event("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": text}})
            yield event("content_block_stop", {"index": 0})
            yield event(
                "message_delta", {"delta": {"stop_reason": stop}, "usage": {"output_tokens": reply.completion_tokens}}
            )
            yield event("message_stop", {})

        return StreamingResponse(events(), media_type="text/event-stream")

    # ------------------------------------------------------------------------------- gemini
    def gemini_error(failure: Failure) -> JSONResponse:
        status = {429: "RESOURCE_EXHAUSTED"}.get(failure.status, "UNAVAILABLE")
        body = {"error": {"code": failure.status, "message": f"simulated {failure.kind}", "status": status}}
        return JSONResponse(body, status_code=failure.status)

    def gemini_problem(model: SimModel, body: dict[str, Any]) -> Problem:
        system = _flatten((body.get("systemInstruction") or {}).get("parts"))
        messages: list[Message] = []
        for c in body.get("contents", []):
            parts = c.get("parts", [])
            if any("functionResponse" in p for p in parts):
                messages.append(Message("tool", _flatten(parts)))
            else:
                messages.append(Message("assistant" if c.get("role") == "model" else "user", _flatten(parts)))
        cfg = body.get("generationConfig") or {}
        schema = cfg.get("responseJsonSchema") if cfg.get("responseMimeType") == "application/json" else None
        tools = tuple(
            Tool(f["name"], f.get("description", ""), f.get("parameters", {}))
            for t in body.get("tools") or []
            for f in t.get("functionDeclarations", [])
        )
        mode = ((body.get("toolConfig") or {}).get("functionCallingConfig") or {}).get("mode")
        return Problem(model, system, messages, schema, tools, mode == "NONE")

    def gemini_response(model: SimModel, reply: Reply, parts: list[dict[str, Any]], final: bool) -> dict[str, Any]:
        finish = {"stop": "STOP", "length": "MAX_TOKENS", "tool_calls": "STOP"}[reply.finish_reason]
        candidate: dict[str, Any] = {"content": {"role": "model", "parts": parts}, "index": 0}
        if final:
            candidate["finishReason"] = finish
            candidate["avgLogprobs"] = math.log(reply.solution.confidence)
        out: dict[str, Any] = {"candidates": [candidate], "modelVersion": model.name}
        if final:
            out["usageMetadata"] = {
                "promptTokenCount": reply.prompt_tokens,
                "candidatesTokenCount": reply.completion_tokens,
                "totalTokenCount": reply.prompt_tokens + reply.completion_tokens,
            }
        return out

    @app.post("/{provider}/v1beta/models/{target}")
    async def gemini(provider: str, target: str, request: Request) -> Response:
        check_key(request.headers.get("x-goog-api-key") or request.query_params.get("key"))
        name, _, method = target.partition(":")
        model = provider_model(provider, name, "gemini")
        body = await request.json()
        if method in ("embedContent", "batchEmbedContents"):
            if model.kind != "embedding":
                raise HTTPException(400, "not an embedding model")
            requests = body.get("requests") if method == "batchEmbedContents" else [body]
            texts = [_flatten((r.get("content") or {}).get("parts")) for r in requests or []]
            failure = engine.roll_failure(model)
            if failure is not None:
                return gemini_error(failure)
            vectors = await engine.embed(model, texts)
            if method == "embedContent":
                return JSONResponse({"embedding": {"values": vectors[0]}})
            return JSONResponse({"embeddings": [{"values": v} for v in vectors]})
        if method not in ("generateContent", "streamGenerateContent"):
            raise HTTPException(404, "unknown method")
        problem = gemini_problem(model, body)
        max_tokens = (body.get("generationConfig") or {}).get("maxOutputTokens")
        try:
            reply = await run(model, problem, max_tokens)
        except SimError as exc:
            return gemini_error(exc.failure)
        call_part = None
        if reply.solution.tool_call:
            call_part = {"functionCall": {"name": reply.solution.tool_call[0], "args": reply.solution.tool_call[1]}}
        if method == "generateContent":
            await engine.wait(reply)
            return JSONResponse(gemini_response(model, reply, [call_part or {"text": reply.text}], True))

        async def events() -> AsyncIterator[bytes]:
            if call_part:
                await engine.wait(reply)
                yield f"data: {json.dumps(gemini_response(model, reply, [call_part], True))}\n\n".encode()
                return
            buffered: str | None = None
            async for text in engine.stream(reply):
                if buffered is not None:
                    yield f"data: {json.dumps(gemini_response(model, reply, [{'text': buffered}], False))}\n\n".encode()
                buffered = text
            final = gemini_response(model, reply, [{"text": buffered or ""}], True)
            yield f"data: {json.dumps(final)}\n\n".encode()

        return StreamingResponse(events(), media_type="text/event-stream")

    # ------------------------------------------------------------------------------- ollama
    def ollama_problem(model: SimModel, body: dict[str, Any]) -> Problem:
        system_parts: list[str] = []
        messages: list[Message] = []
        for m in body.get("messages", []):
            if m.get("role") == "system":
                system_parts.append(_flatten(m.get("content")))
            else:
                messages.append(Message(m.get("role", "user"), _flatten(m.get("content"))))
        fmt = body.get("format")
        schema = fmt if isinstance(fmt, dict) else None
        tools = tuple(
            Tool(t["function"]["name"], t["function"].get("description", ""), t["function"].get("parameters", {}))
            for t in body.get("tools") or []
        )
        return Problem(model, "\n".join(system_parts), messages, schema, tools)

    @app.post("/{provider}/api/chat")
    async def ollama_chat(provider: str, request: Request) -> Response:
        body = await request.json()
        model = provider_model(provider, body.get("model", ""), "ollama")
        problem = ollama_problem(model, body)
        max_tokens = (body.get("options") or {}).get("num_predict")
        try:
            reply = await run(model, problem, max_tokens)
        except SimError as exc:
            return JSONResponse({"error": f"simulated {exc.failure.kind}"}, status_code=exc.failure.status)
        tool_calls = None
        if reply.solution.tool_call:
            tool_calls = [{"function": {"name": reply.solution.tool_call[0], "arguments": reply.solution.tool_call[1]}}]
        done_reason = "length" if reply.finish_reason == "length" else "stop"

        def final(content: str) -> dict[str, Any]:
            message: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                message["tool_calls"] = tool_calls
            return {"model": model.name, "created_at": _now(), "message": message, "done": True,
                    "done_reason": done_reason, "prompt_eval_count": reply.prompt_tokens,
                    "eval_count": reply.completion_tokens}  # fmt: skip

        if body.get("stream") is False:
            await engine.wait(reply)
            return JSONResponse(final("" if tool_calls else reply.text))

        async def lines() -> AsyncIterator[bytes]:
            if not tool_calls:
                async for text in engine.stream(reply):
                    part = {"model": model.name, "created_at": _now(),
                            "message": {"role": "assistant", "content": text}, "done": False}  # fmt: skip
                    yield (json.dumps(part) + "\n").encode()
            else:
                await engine.wait(reply)
            yield (json.dumps(final("")) + "\n").encode()

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    @app.post("/{provider}/api/embed")
    async def ollama_embed(provider: str, request: Request) -> Response:
        body = await request.json()
        model = provider_model(provider, body.get("model", ""), "ollama")
        if model.kind != "embedding":
            raise HTTPException(400, "not an embedding model")
        texts = body.get("input", [])
        texts = [texts] if isinstance(texts, str) else list(texts)
        failure = engine.roll_failure(model)
        if failure is not None:
            return JSONResponse({"error": f"simulated {failure.kind}"}, status_code=failure.status)
        vectors = await engine.embed(model, texts)
        return JSONResponse(
            {"model": model.name, "embeddings": vectors, "prompt_eval_count": sum(count_tokens(t) for t in texts)}
        )

    @app.get("/{provider}/api/tags")
    async def ollama_tags(provider: str) -> dict[str, Any]:
        if engine.config.dialect_of(provider) != "ollama":
            raise HTTPException(404, "no such provider")
        return {"models": [{"name": m.name, "model": m.name} for m in engine.config.provider_models(provider)]}

    return app


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
