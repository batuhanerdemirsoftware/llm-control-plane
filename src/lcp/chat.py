"""The gateway's own representation of a chat call, independent of any provider's wire format.

Requests arrive in the OpenAI format (`lcp.openai_api`) and are normalised to `ChatRequest`; adapters translate
it to each provider's format and back to `ChatResult` (or a stream of `Delta`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from typing import Any

from lcp.tokens import count_message_tokens


@dataclass(frozen=True)
class ToolCall:
    """A function call the model asked for; `arguments` is the JSON text."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ChatMessage:
    """One message; content is plain text (image parts are refused at the API)."""

    role: str
    content: str
    name: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    """A function the caller offers to the model."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ChatRequest:
    """A normalised chat request."""

    messages: tuple[ChatMessage, ...]
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    stop: tuple[str, ...] = ()
    json_schema: dict[str, Any] | None = None
    json_schema_name: str = "response"
    json_mode: bool = False
    tools: tuple[ToolSpec, ...] = ()
    tool_choice: str | dict[str, Any] | None = None
    logprobs: bool = False
    stream: bool = False

    @property
    def system(self) -> str:
        """All system (and developer) messages joined."""
        return "\n\n".join(m.content for m in self.messages if m.role in ("system", "developer"))

    @property
    def conversation(self) -> tuple[ChatMessage, ...]:
        """The messages that are not system messages."""
        return tuple(m for m in self.messages if m.role not in ("system", "developer"))

    @property
    def last_user(self) -> str:
        """Text of the last user message."""
        return next((m.content for m in reversed(self.messages) if m.role == "user"), "")

    def prompt_tokens(self) -> int:
        """Approximate input tokens."""
        texts = [m.content + "".join(tc.arguments for tc in m.tool_calls) for m in self.messages]
        tool_text = json.dumps([t.parameters for t in self.tools]) if self.tools else ""
        return count_message_tokens(texts) + (count_message_tokens([tool_text]) if tool_text else 0)

    def with_messages(self, messages: tuple[ChatMessage, ...]) -> ChatRequest:
        """A copy with other messages."""
        return replace(self, messages=messages)

    def params_hash(self) -> str:
        """Hash of everything except the conversation text: what must match for a cached answer to apply."""
        params = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "stop": list(self.stop),
            "json_schema": self.json_schema,
            "json_mode": self.json_mode,
            "tools": [[t.name, t.description, t.parameters] for t in self.tools],
            "tool_choice": self.tool_choice,
        }
        return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()


@dataclass
class Usage:
    """Tokens a call used, as the provider reported them."""

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        """Prompt plus completion tokens."""
        return self.prompt_tokens + self.completion_tokens


@dataclass
class ChatResult:
    """A provider's complete answer."""

    text: str
    finish_reason: str = "stop"
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    confidence: float | None = None  # mean token probability, when the provider reports logprobs
    model: str = ""


@dataclass
class Delta:
    """One streamed piece: text, a complete tool call, the finish reason, or the usage at the end."""

    text: str = ""
    tool_call: ToolCall | None = None
    finish_reason: str | None = None
    usage: Usage | None = None
    logprob: float | None = None


@dataclass
class EmbeddingResult:
    """Vectors for a list of inputs."""

    vectors: list[list[float]]
    prompt_tokens: int = 0
