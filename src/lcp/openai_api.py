"""The OpenAI-compatible request and response shapes of the gateway.

Supported: `messages` with text content (string or text parts), `tools`/`tool_choice`, `response_format`
(json_schema, json_object, text), `max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, `stop`, `stream`
(with `stream_options.include_usage`), `logprobs` (accepted; used by the cascade), `user`. Image and audio parts
and `n > 1` are refused with a clear 400. Other OpenAI parameters (seed, penalties...) are accepted and ignored.
"""

from __future__ import annotations

import json
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from lcp.chat import ChatMessage, ChatRequest, ChatResult, ToolCall, ToolSpec, Usage


class APIError(Exception):
    """An error in the OpenAI error format."""

    def __init__(
        self,
        status: int,
        message: str,
        code: str,
        kind: str = "invalid_request_error",
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code
        self.kind = kind
        self.headers = headers or {}

    def body(self) -> dict[str, Any]:
        """The JSON body."""
        return {"error": {"message": self.message, "type": self.kind, "code": self.code, "param": None}}


class _Function(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = Field(max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    description: str = Field("", max_length=4000)
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})


class _Tool(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["function"]
    function: _Function


class _ToolCallFunction(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str
    arguments: str = "{}"


class _ToolCall(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = ""
    type: Literal["function"] = "function"
    function: _ToolCallFunction


class _Message(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None
    name: str | None = Field(None, max_length=64)
    tool_calls: list[_ToolCall] | None = None
    tool_call_id: str | None = None

    def text(self) -> str:
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        parts = []
        for part in self.content:
            if part.get("type") != "text":
                raise APIError(
                    400, f"content part type {part.get('type')!r} is not supported (text only)", "unsupported_content"
                )
            parts.append(str(part.get("text", "")))
        return "\n".join(parts)


class _JsonSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = "response"
    schema_: dict[str, Any] = Field(alias="schema")


class _ResponseFormat(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["text", "json_object", "json_schema"]
    json_schema: _JsonSchema | None = None


class ChatCompletionBody(BaseModel):
    """`POST /v1/chat/completions`."""

    model_config = ConfigDict(extra="ignore")

    model: str = Field(min_length=1, max_length=128)
    messages: list[_Message] = Field(min_length=1)
    temperature: float | None = Field(None, ge=0, le=2)
    top_p: float | None = Field(None, gt=0, le=1)
    max_tokens: int | None = Field(None, ge=1, le=200_000)
    max_completion_tokens: int | None = Field(None, ge=1, le=200_000)
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    response_format: _ResponseFormat | None = None
    tools: list[_Tool] | None = Field(None, max_length=128)
    tool_choice: str | dict[str, Any] | None = None
    logprobs: bool | None = None
    n: int | None = None
    user: str | None = Field(None, max_length=256)

    @field_validator("n")
    @classmethod
    def _single(cls, n: int | None) -> int | None:
        if n not in (None, 1):
            raise ValueError("only n=1 is supported")
        return n

    def to_request(self, max_messages: int) -> ChatRequest:
        """Normalise."""
        if len(self.messages) > max_messages:
            raise APIError(413, f"at most {max_messages} messages per request", "too_many_messages")
        messages = tuple(
            ChatMessage(
                role=m.role,
                content=m.text(),
                name=m.name,
                tool_calls=tuple(ToolCall(tc.id, tc.function.name, tc.function.arguments) for tc in m.tool_calls or []),
                tool_call_id=m.tool_call_id,
            )
            for m in self.messages
        )
        schema, schema_name, json_mode = None, "response", False
        if self.response_format is not None:
            if self.response_format.type == "json_schema":
                if self.response_format.json_schema is None:
                    raise APIError(400, "response_format.json_schema is required", "invalid_response_format")
                schema = self.response_format.json_schema.schema_
                schema_name = self.response_format.json_schema.name
            json_mode = self.response_format.type == "json_object"
        stop = (self.stop,) if isinstance(self.stop, str) else tuple(self.stop or ())
        return ChatRequest(
            messages=messages,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_completion_tokens or self.max_tokens,
            stop=stop,
            json_schema=schema,
            json_schema_name=schema_name,
            json_mode=json_mode,
            tools=tuple(
                ToolSpec(t.function.name, t.function.description, t.function.parameters) for t in self.tools or []
            ),
            tool_choice=self.tool_choice,
            logprobs=bool(self.logprobs),
            stream=self.stream,
        )


class EmbeddingsBody(BaseModel):
    """`POST /v1/embeddings`."""

    model_config = ConfigDict(extra="ignore")

    model: str = Field(min_length=1, max_length=128)
    input: str | list[str] = Field(...)
    encoding_format: Literal["float"] | None = None

    def texts(self) -> list[str]:
        """The inputs as a list."""
        values = [self.input] if isinstance(self.input, str) else list(self.input)
        if not values or len(values) > 256:
            raise APIError(400, "input must have 1 to 256 strings", "invalid_input")
        return values


def tool_calls_json(calls: list[ToolCall]) -> list[dict[str, Any]]:
    """Tool calls in the OpenAI shape."""
    return [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}} for c in calls]


def completion_body(request_id: str, model: str, result: ChatResult, created: int | None = None) -> dict[str, Any]:
    """A `chat.completion` object."""
    message: dict[str, Any] = {
        "role": "assistant",
        "content": result.text if not result.tool_calls else (result.text or None),
    }
    if result.tool_calls:
        message["tool_calls"] = tool_calls_json(result.tool_calls)
    return {
        "id": request_id,
        "object": "chat.completion",
        "created": created or int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": result.finish_reason}],
        "usage": usage_json(result.usage),
    }


def usage_json(usage: Usage) -> dict[str, int]:
    """Usage in the OpenAI shape."""
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total,
    }


def chunk(request_id: str, model: str, created: int, delta: dict[str, Any], finish: str | None = None) -> bytes:
    """One SSE `chat.completion.chunk` event."""
    body = {"id": request_id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}  # fmt: skip
    return f"data: {json.dumps(body, separators=(',', ':'))}\n\n".encode()


def usage_chunk(request_id: str, model: str, created: int, usage: Usage) -> bytes:
    """The final usage chunk (`stream_options.include_usage`)."""
    body = {"id": request_id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [], "usage": usage_json(usage)}  # fmt: skip
    return f"data: {json.dumps(body, separators=(',', ':'))}\n\n".encode()


def error_chunk(error: APIError) -> bytes:
    """An error event inside a stream that has already started."""
    return f"data: {json.dumps(error.body())}\n\n".encode()
