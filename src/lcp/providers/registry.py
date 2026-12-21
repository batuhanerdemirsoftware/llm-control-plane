"""Adapters and breakers for every enabled provider, sharing one HTTP connection pool each."""

from __future__ import annotations

import httpx

from lcp.catalog import Catalog
from lcp.providers.anthropic import AnthropicAdapter
from lcp.providers.base import Adapter
from lcp.providers.gemini import GeminiAdapter
from lcp.providers.ollama import OllamaAdapter
from lcp.providers.openai import OpenAIAdapter
from lcp.resilience import CircuitBreaker

_ADAPTERS: dict[str, type[Adapter]] = {
    "openai": OpenAIAdapter,
    "anthropic": AnthropicAdapter,
    "gemini": GeminiAdapter,
    "ollama": OllamaAdapter,
}


class ProviderRegistry:
    """Looks up the adapter and breaker of a model's provider."""

    def __init__(
        self,
        catalog: Catalog,
        client: httpx.AsyncClient,
        failure_threshold: int = 5,
        window_s: float = 30.0,
        open_s: float = 15.0,
    ) -> None:
        self.catalog = catalog
        self.client = client
        self.adapters: dict[str, Adapter] = {}
        self.breakers: dict[str, CircuitBreaker] = {}
        for name, provider in catalog.providers.items():
            if provider.enabled:
                self.adapters[name] = _ADAPTERS[provider.adapter](provider, client)
                self.breakers[name] = CircuitBreaker(name, failure_threshold, window_s, open_s)

    def adapter(self, provider: str) -> Adapter:
        """The adapter of an enabled provider."""
        return self.adapters[provider]

    def breaker(self, provider: str) -> CircuitBreaker:
        """The breaker of an enabled provider."""
        return self.breakers[provider]
