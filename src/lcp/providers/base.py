"""The adapter interface and its error type."""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

import httpx

from lcp.catalog import Model, Provider
from lcp.chat import ChatRequest, ChatResult, Delta, EmbeddingResult

RETRYABLE = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})


class ProviderError(Exception):
    """A failed provider call. `retryable` says whether trying again (or another model) may help."""

    def __init__(self, provider: str, status: int, message: str, retry_after: float | None = None) -> None:
        super().__init__(f"{provider}: {status} {message}")
        self.provider = provider
        self.status = status
        self.message = message
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        """Rate limits, timeouts and server errors are; bad requests and auth failures are not."""
        return self.status in RETRYABLE


def json_schema_instruction(schema: dict[str, Any]) -> str:
    """Text appended to the system prompt for providers without a native schema parameter."""
    return "Respond with JSON only, matching this JSON Schema: " + json.dumps(schema, separators=(",", ":"))


def mean_probability(logprobs: list[float]) -> float | None:
    """Mean token probability from token log-probabilities."""
    if not logprobs:
        return None
    return sum(math.exp(lp) for lp in logprobs) / len(logprobs)


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


class Adapter(ABC):
    """Translates `ChatRequest` to a provider's format and its answer back."""

    def __init__(self, provider: Provider, client: httpx.AsyncClient) -> None:
        self.provider = provider
        self.client = client

    def error(self, status: int, message: str, retry_after: float | None = None) -> ProviderError:
        """Build an error tagged with this provider."""
        return ProviderError(self.provider.name, status, message, retry_after)

    async def post_json(self, url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> Any:
        """POST and decode JSON, turning transport failures and error statuses into `ProviderError`."""
        try:
            response = await self.client.post(url, json=body, headers=headers, timeout=timeout)
        except httpx.TimeoutException as exc:
            raise self.error(504, "timeout") from exc
        except httpx.TransportError as exc:
            raise self.error(503, f"connection failed: {type(exc).__name__}") from exc
        if response.status_code >= 400:
            raise self.error(response.status_code, response.text[:300], _retry_after(response))
        try:
            return response.json()
        except ValueError as exc:
            raise self.error(502, "invalid JSON from provider") from exc

    async def stream_lines(
        self, url: str, body: dict[str, Any], headers: dict[str, str], timeout: float
    ) -> AsyncIterator[str]:
        """POST and yield the response's lines; errors before the first line become `ProviderError`."""
        try:
            async with self.client.stream("POST", url, json=body, headers=headers, timeout=timeout) as response:
                if response.status_code >= 400:
                    text = (await response.aread()).decode(errors="replace")
                    raise self.error(response.status_code, text[:300], _retry_after(response))
                async for line in response.aiter_lines():
                    yield line
        except httpx.TimeoutException as exc:
            raise self.error(504, "timeout") from exc
        except httpx.TransportError as exc:
            raise self.error(503, f"connection failed: {type(exc).__name__}") from exc

    @staticmethod
    async def sse_data(lines: AsyncIterator[str]) -> AsyncIterator[str]:
        """The `data:` payloads of a server-sent event stream."""
        async for line in lines:
            if line.startswith("data:"):
                yield line[5:].strip()

    @abstractmethod
    async def chat(self, model: Model, request: ChatRequest, timeout: float, headers: dict[str, str]) -> ChatResult:
        """One complete answer."""

    @abstractmethod
    def stream(
        self, model: Model, request: ChatRequest, timeout: float, headers: dict[str, str]
    ) -> AsyncIterator[Delta]:
        """The answer as it is generated."""

    async def embed(self, model: Model, texts: list[str], timeout: float, headers: dict[str, str]) -> EmbeddingResult:
        """Embeddings, for providers that offer them."""
        raise self.error(400, f"{self.provider.adapter} adapter has no embeddings endpoint")
