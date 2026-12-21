"""OpenAI Chat Completions format (also any OpenAI-compatible server, and the simulator's `sim-openai`)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from lcp.catalog import Model
from lcp.chat import ChatMessage, ChatRequest, ChatResult, Delta, EmbeddingResult, ToolCall, Usage
from lcp.providers.base import Adapter, mean_probability


def _message(m: ChatMessage) -> dict[str, Any]:
    out: dict[str, Any] = {"role": m.role, "content": m.content}
    if m.name:
        out["name"] = m.name
    if m.tool_calls:
        out["content"] = m.content or None
        out["tool_calls"] = [
            {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments}}
            for tc in m.tool_calls
        ]
    if m.tool_call_id:
        out["tool_call_id"] = m.tool_call_id
    return out


class OpenAIAdapter(Adapter):
    """Adapter for the OpenAI wire format."""

    def _headers(self, extra: dict[str, str]) -> dict[str, str]:
        return {"authorization": f"Bearer {self.provider.api_key}", **extra}

    def body(self, model: Model, request: ChatRequest, stream: bool) -> dict[str, Any]:
        """The request body."""
        body: dict[str, Any] = {"model": model.upstream, "messages": [_message(m) for m in request.messages]}
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.top_p is not None:
            body["top_p"] = request.top_p
        if request.max_tokens is not None:
            body["max_completion_tokens"] = request.max_tokens
        if request.stop:
            body["stop"] = list(request.stop)
        if request.json_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": request.json_schema_name, "schema": request.json_schema},
            }
        elif request.json_mode:
            body["response_format"] = {"type": "json_object"}
        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in request.tools
            ]
            if request.tool_choice is not None:
                body["tool_choice"] = request.tool_choice
        if request.logprobs and model.supports("logprobs"):
            body["logprobs"] = True
        if stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        return body

    async def chat(self, model: Model, request: ChatRequest, timeout: float, headers: dict[str, str]) -> ChatResult:
        """One complete answer."""
        url = f"{self.provider.base_url}/chat/completions"
        data = await self.post_json(url, self.body(model, request, False), self._headers(headers), timeout)
        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise self.error(502, "unexpected response shape") from exc
        calls = [
            ToolCall(tc.get("id", ""), tc["function"]["name"], tc["function"].get("arguments") or "{}")
            for tc in message.get("tool_calls") or []
        ]
        logprobs = [t["logprob"] for t in ((choice.get("logprobs") or {}).get("content") or [])]
        usage = data.get("usage") or {}
        return ChatResult(
            text=message.get("content") or "",
            finish_reason=choice.get("finish_reason") or "stop",
            tool_calls=calls,
            usage=Usage(int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))),
            confidence=mean_probability(logprobs),
            model=model.name,
        )

    async def stream(
        self, model: Model, request: ChatRequest, timeout: float, headers: dict[str, str]
    ) -> AsyncIterator[Delta]:
        """The answer as it is generated."""
        url = f"{self.provider.base_url}/chat/completions"
        lines = self.stream_lines(url, self.body(model, request, True), self._headers(headers), timeout)
        partial: dict[int, dict[str, str]] = {}
        async for payload in self.sse_data(lines):
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                u = chunk["usage"]
                yield Delta(usage=Usage(int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))))
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                for tc in delta.get("tool_calls") or []:
                    slot = partial.setdefault(int(tc.get("index", 0)), {"id": "", "name": "", "arguments": ""})
                    slot["id"] = tc.get("id") or slot["id"]
                    fn = tc.get("function") or {}
                    slot["name"] = fn.get("name") or slot["name"]
                    slot["arguments"] += fn.get("arguments") or ""
                lp = [t["logprob"] for t in ((choice.get("logprobs") or {}).get("content") or [])]
                if delta.get("content"):
                    yield Delta(text=delta["content"], logprob=lp[0] if lp else None)
                if choice.get("finish_reason"):
                    for slot in partial.values():
                        yield Delta(tool_call=ToolCall(slot["id"], slot["name"], slot["arguments"] or "{}"))
                    partial.clear()
                    yield Delta(finish_reason=choice["finish_reason"])

    async def embed(self, model: Model, texts: list[str], timeout: float, headers: dict[str, str]) -> EmbeddingResult:
        """Embeddings."""
        body: dict[str, Any] = {"model": model.upstream, "input": texts}
        data = await self.post_json(f"{self.provider.base_url}/embeddings", body, self._headers(headers), timeout)
        rows = sorted(data.get("data") or [], key=lambda d: d.get("index", 0))
        return EmbeddingResult([r["embedding"] for r in rows], int((data.get("usage") or {}).get("prompt_tokens", 0)))
