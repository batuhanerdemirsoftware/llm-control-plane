"""Gemini `generateContent` format (Google AI Studio API).

Roles are `user` and `model`, the system prompt is `systemInstruction`, tool calls are `functionCall` parts and
tool results `functionResponse` parts that carry the function's name, so the name is looked up from the earlier
call's id. `avgLogprobs`, when present, gives the answer's confidence.
"""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import AsyncIterator
from typing import Any

from lcp.catalog import Model
from lcp.chat import ChatRequest, ChatResult, Delta, EmbeddingResult, ToolCall, Usage
from lcp.providers.base import Adapter

_FINISH = {"STOP": "stop", "MAX_TOKENS": "length", "SAFETY": "content_filter", "RECITATION": "content_filter"}


def _mode(choice: str | dict[str, Any] | None) -> dict[str, Any] | None:
    if choice == "none":
        return {"mode": "NONE"}
    if choice == "required":
        return {"mode": "ANY"}
    if isinstance(choice, dict) and choice.get("type") == "function":
        return {"mode": "ANY", "allowedFunctionNames": [choice["function"]["name"]]}
    return None


class GeminiAdapter(Adapter):
    """Adapter for the Gemini API."""

    def _headers(self, extra: dict[str, str]) -> dict[str, str]:
        return {"x-goog-api-key": self.provider.api_key, **extra}

    def body(self, request: ChatRequest) -> dict[str, Any]:
        """The request body."""
        names: dict[str, str] = {}
        contents: list[dict[str, Any]] = []
        for m in request.conversation:
            if m.role == "tool":
                name = names.get(m.tool_call_id or "", m.name or "tool")
                part = {"functionResponse": {"name": name, "response": {"result": m.content}}}
                contents.append({"role": "user", "parts": [part]})
            elif m.role == "assistant":
                parts: list[dict[str, Any]] = [{"text": m.content}] if m.content else []
                for tc in m.tool_calls:
                    names[tc.id] = tc.name
                    parts.append({"functionCall": {"name": tc.name, "args": json.loads(tc.arguments or "{}")}})
                contents.append({"role": "model", "parts": parts})
            else:
                contents.append({"role": "user", "parts": [{"text": m.content}]})
        config: dict[str, Any] = {}
        if request.temperature is not None:
            config["temperature"] = request.temperature
        if request.top_p is not None:
            config["topP"] = request.top_p
        if request.max_tokens is not None:
            config["maxOutputTokens"] = request.max_tokens
        if request.stop:
            config["stopSequences"] = list(request.stop)
        if request.json_schema is not None:
            config["responseMimeType"] = "application/json"
            config["responseJsonSchema"] = request.json_schema
        elif request.json_mode:
            config["responseMimeType"] = "application/json"
        body: dict[str, Any] = {"contents": contents}
        if request.system:
            body["systemInstruction"] = {"parts": [{"text": request.system}]}
        if config:
            body["generationConfig"] = config
        if request.tools:
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {"name": t.name, "description": t.description, "parameters": t.parameters}
                        for t in request.tools
                    ]
                }
            ]
            mode = _mode(request.tool_choice)
            if mode:
                body["toolConfig"] = {"functionCallingConfig": mode}
        return body

    @staticmethod
    def _parse(data: dict[str, Any]) -> tuple[str, list[ToolCall], str | None, float | None, Usage | None]:
        text: list[str] = []
        calls: list[ToolCall] = []
        finish = None
        confidence = None
        for candidate in (data.get("candidates") or [])[:1]:
            for part in (candidate.get("content") or {}).get("parts") or []:
                if "text" in part:
                    text.append(part["text"])
                elif "functionCall" in part:
                    call = part["functionCall"]
                    calls.append(
                        ToolCall(f"call_{uuid.uuid4().hex[:12]}", call["name"], json.dumps(call.get("args") or {}))
                    )
            if candidate.get("finishReason"):
                finish = "tool_calls" if calls else _FINISH.get(candidate["finishReason"], "stop")
            if candidate.get("avgLogprobs") is not None:
                confidence = math.exp(float(candidate["avgLogprobs"]))
        meta = data.get("usageMetadata")
        usage = None
        if meta:
            usage = Usage(int(meta.get("promptTokenCount", 0)), int(meta.get("candidatesTokenCount", 0)))
        return "".join(text), calls, finish, confidence, usage

    async def chat(self, model: Model, request: ChatRequest, timeout: float, headers: dict[str, str]) -> ChatResult:
        """One complete answer."""
        url = f"{self.provider.base_url}/v1beta/models/{model.upstream}:generateContent"
        data = await self.post_json(url, self.body(request), self._headers(headers), timeout)
        if not data.get("candidates"):
            raise self.error(502, "no candidates (the prompt may have been blocked)")
        text, calls, finish, confidence, usage = self._parse(data)
        return ChatResult(text, finish or "stop", calls, usage or Usage(), confidence, model.name)

    async def stream(
        self, model: Model, request: ChatRequest, timeout: float, headers: dict[str, str]
    ) -> AsyncIterator[Delta]:
        """The answer as it is generated."""
        url = f"{self.provider.base_url}/v1beta/models/{model.upstream}:streamGenerateContent?alt=sse"
        lines = self.stream_lines(url, self.body(request), self._headers(headers), timeout)
        async for payload in self.sse_data(lines):
            text, calls, finish, confidence, usage = self._parse(json.loads(payload))
            if text:
                yield Delta(text=text)
            for call in calls:
                yield Delta(tool_call=call)
            if usage is not None:
                yield Delta(usage=usage)
            if finish is not None:
                yield Delta(finish_reason=finish, logprob=math.log(confidence) if confidence else None)

    async def embed(self, model: Model, texts: list[str], timeout: float, headers: dict[str, str]) -> EmbeddingResult:
        """Embeddings."""
        url = f"{self.provider.base_url}/v1beta/models/{model.upstream}:batchEmbedContents"
        requests = [{"model": f"models/{model.upstream}", "content": {"parts": [{"text": t}]}} for t in texts]
        data = await self.post_json(url, {"requests": requests}, self._headers(headers), timeout)
        return EmbeddingResult([e["values"] for e in data.get("embeddings") or []])
