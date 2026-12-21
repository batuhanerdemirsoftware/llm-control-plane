"""Anthropic Messages format.

Differences handled here: the system prompt is a separate field, `max_tokens` is required, tool results are user
messages with `tool_result` blocks, consecutive messages of one role are merged, and a requested JSON schema is
given as an instruction (the gateway validates the answer against it either way).
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

from lcp.catalog import Model
from lcp.chat import ChatRequest, ChatResult, Delta, ToolCall, Usage
from lcp.providers.base import Adapter, json_schema_instruction

API_VERSION = "2023-06-01"
DEFAULT_MAX_TOKENS = 1024
_STOP = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "tool_use": "tool_calls"}


def _tool_choice(choice: str | dict[str, Any] | None) -> dict[str, Any] | None:
    if choice is None or choice == "auto":
        return {"type": "auto"} if choice else None
    if choice == "none":
        return {"type": "none"}
    if choice == "required":
        return {"type": "any"}
    if isinstance(choice, dict) and choice.get("type") == "function":
        return {"type": "tool", "name": choice["function"]["name"]}
    return None


class AnthropicAdapter(Adapter):
    """Adapter for the Anthropic Messages API."""

    def _headers(self, extra: dict[str, str]) -> dict[str, str]:
        return {"x-api-key": self.provider.api_key, "anthropic-version": API_VERSION, **extra}

    def body(self, model: Model, request: ChatRequest, stream: bool) -> dict[str, Any]:
        """The request body."""
        system = request.system
        if request.json_schema is not None:
            system = (system + "\n\n" if system else "") + json_schema_instruction(request.json_schema)
        elif request.json_mode:
            system = (system + "\n\n" if system else "") + "Respond with a single JSON object only."
        messages: list[dict[str, Any]] = []
        for m in request.conversation:
            if m.role == "tool":
                role, blocks = (
                    "user",
                    [{"type": "tool_result", "tool_use_id": m.tool_call_id or "", "content": m.content}],
                )
            elif m.role == "assistant":
                role, blocks = "assistant", [{"type": "text", "text": m.content}] if m.content else []
                for tc in m.tool_calls:
                    blocks.append(
                        {"type": "tool_use", "id": tc.id, "name": tc.name, "input": json.loads(tc.arguments or "{}")}
                    )
            else:
                role, blocks = "user", [{"type": "text", "text": m.content}]
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"].extend(blocks)
            else:
                messages.append({"role": role, "content": blocks})
        body: dict[str, Any] = {
            "model": model.upstream,
            "max_tokens": request.max_tokens or DEFAULT_MAX_TOKENS,
            "messages": messages,
        }
        if system:
            body["system"] = system
        if request.temperature is not None:
            body["temperature"] = min(request.temperature, 1.0)
        elif request.top_p is not None:
            body["top_p"] = request.top_p
        if request.stop:
            body["stop_sequences"] = list(request.stop)
        if request.tools:
            body["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters} for t in request.tools
            ]
            choice = _tool_choice(request.tool_choice)
            if choice:
                body["tool_choice"] = choice
        if stream:
            body["stream"] = True
        return body

    async def chat(self, model: Model, request: ChatRequest, timeout: float, headers: dict[str, str]) -> ChatResult:
        """One complete answer."""
        url = f"{self.provider.base_url}/v1/messages"
        data = await self.post_json(url, self.body(model, request, False), self._headers(headers), timeout)
        text: list[str] = []
        calls: list[ToolCall] = []
        for block in data.get("content") or []:
            if block.get("type") == "text":
                text.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                calls.append(ToolCall(block.get("id", ""), block["name"], json.dumps(block.get("input") or {})))
        usage = data.get("usage") or {}
        return ChatResult(
            text="".join(text),
            finish_reason=_STOP.get(data.get("stop_reason") or "end_turn", "stop"),
            tool_calls=calls,
            usage=Usage(int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))),
            model=model.name,
        )

    async def stream(
        self, model: Model, request: ChatRequest, timeout: float, headers: dict[str, str]
    ) -> AsyncIterator[Delta]:
        """The answer as it is generated."""
        url = f"{self.provider.base_url}/v1/messages"
        lines = self.stream_lines(url, self.body(model, request, True), self._headers(headers), timeout)
        prompt_tokens = 0
        tool: dict[str, str] | None = None
        async for payload in self.sse_data(lines):
            event = json.loads(payload)
            kind = event.get("type")
            if kind == "message_start":
                prompt_tokens = int(((event.get("message") or {}).get("usage") or {}).get("input_tokens", 0))
            elif kind == "content_block_start":
                block = event.get("content_block") or {}
                if block.get("type") == "tool_use":
                    tool = {
                        "id": block.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                        "name": block["name"],
                        "args": "",
                    }
            elif kind == "content_block_delta":
                delta = event.get("delta") or {}
                if delta.get("type") == "text_delta":
                    yield Delta(text=delta.get("text", ""))
                elif delta.get("type") == "input_json_delta" and tool is not None:
                    tool["args"] += delta.get("partial_json", "")
            elif kind == "content_block_stop" and tool is not None:
                yield Delta(tool_call=ToolCall(tool["id"], tool["name"], tool["args"] or "{}"))
                tool = None
            elif kind == "message_delta":
                stop = (event.get("delta") or {}).get("stop_reason") or "end_turn"
                output = int((event.get("usage") or {}).get("output_tokens", 0))
                yield Delta(usage=Usage(prompt_tokens, output))
                yield Delta(finish_reason=_STOP.get(stop, "stop"))
            elif kind == "error":
                message = (event.get("error") or {}).get("message", "stream error")
                raise self.error(502, message)
