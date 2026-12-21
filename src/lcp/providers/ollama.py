"""Ollama `/api/chat` format (a local model server; the simulator's `sim-local`)."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

from lcp.catalog import Model
from lcp.chat import ChatRequest, ChatResult, Delta, EmbeddingResult, ToolCall, Usage
from lcp.providers.base import Adapter


class OllamaAdapter(Adapter):
    """Adapter for Ollama."""

    def body(self, model: Model, request: ChatRequest, stream: bool) -> dict[str, Any]:
        """The request body."""
        messages: list[dict[str, Any]] = []
        for m in request.messages:
            out: dict[str, Any] = {"role": "system" if m.role == "developer" else m.role, "content": m.content}
            if m.tool_calls:
                out["tool_calls"] = [
                    {"function": {"name": tc.name, "arguments": json.loads(tc.arguments or "{}")}}
                    for tc in m.tool_calls
                ]
            messages.append(out)
        options: dict[str, Any] = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.top_p is not None:
            options["top_p"] = request.top_p
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if request.stop:
            options["stop"] = list(request.stop)
        body: dict[str, Any] = {"model": model.upstream, "messages": messages, "stream": stream}
        if options:
            body["options"] = options
        if request.json_schema is not None:
            body["format"] = request.json_schema
        elif request.json_mode:
            body["format"] = "json"
        if request.tools and request.tool_choice != "none":
            body["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in request.tools
            ]
        return body

    @staticmethod
    def _calls(message: dict[str, Any]) -> list[ToolCall]:
        return [
            ToolCall(
                f"call_{uuid.uuid4().hex[:12]}",
                tc["function"]["name"],
                json.dumps(tc["function"].get("arguments") or {}),
            )
            for tc in message.get("tool_calls") or []
        ]

    async def chat(self, model: Model, request: ChatRequest, timeout: float, headers: dict[str, str]) -> ChatResult:
        """One complete answer."""
        data = await self.post_json(
            f"{self.provider.base_url}/api/chat", self.body(model, request, False), headers, timeout
        )
        message = data.get("message") or {}
        calls = self._calls(message)
        finish = "tool_calls" if calls else ("length" if data.get("done_reason") == "length" else "stop")
        usage = Usage(int(data.get("prompt_eval_count", 0)), int(data.get("eval_count", 0)))
        return ChatResult(message.get("content") or "", finish, calls, usage, None, model.name)

    async def stream(
        self, model: Model, request: ChatRequest, timeout: float, headers: dict[str, str]
    ) -> AsyncIterator[Delta]:
        """The answer as it is generated (newline-delimited JSON)."""
        url = f"{self.provider.base_url}/api/chat"
        async for line in self.stream_lines(url, self.body(model, request, True), headers, timeout):
            if not line.strip():
                continue
            part = json.loads(line)
            if part.get("error"):
                raise self.error(502, str(part["error"]))
            message = part.get("message") or {}
            if message.get("content"):
                yield Delta(text=message["content"])
            if part.get("done"):
                calls = self._calls(message)
                for call in calls:
                    yield Delta(tool_call=call)
                yield Delta(usage=Usage(int(part.get("prompt_eval_count", 0)), int(part.get("eval_count", 0))))
                finish = "tool_calls" if calls else ("length" if part.get("done_reason") == "length" else "stop")
                yield Delta(finish_reason=finish)

    async def embed(self, model: Model, texts: list[str], timeout: float, headers: dict[str, str]) -> EmbeddingResult:
        """Embeddings."""
        data = await self.post_json(
            f"{self.provider.base_url}/api/embed", {"model": model.upstream, "input": texts}, headers, timeout
        )
        return EmbeddingResult(data.get("embeddings") or [], int(data.get("prompt_eval_count", 0)))
