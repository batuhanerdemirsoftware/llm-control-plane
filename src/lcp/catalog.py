"""The model catalog (`config/catalog.yaml`) and the dated price list (`config/pricing.yaml`)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

ADAPTERS = ("openai", "anthropic", "gemini", "ollama")
_ENV = re.compile(r"\$\{([A-Z0-9_]+)\}")
MILLION = Decimal(1_000_000)


@dataclass(frozen=True)
class Provider:
    """A provider endpoint and the adapter that speaks its format."""

    name: str
    adapter: str
    base_url: str
    api_key: str = field(default="", repr=False)
    simulated: bool = False
    enabled: bool = True
    disabled_reason: str = ""


@dataclass(frozen=True)
class Price:
    """USD per million tokens."""

    input: Decimal
    output: Decimal

    def cost(self, prompt_tokens: int, completion_tokens: int) -> Decimal:
        """Cost of one call."""
        return (self.input * prompt_tokens + self.output * completion_tokens) / MILLION


@dataclass(frozen=True)
class Model:
    """A model the gateway can call."""

    name: str
    provider: str
    upstream: str
    kind: str = "chat"
    context: int = 8192
    capabilities: frozenset[str] = frozenset()
    dimensions: int | None = None
    price: Price | None = None

    def supports(self, capability: str) -> bool:
        """Whether the model has a capability (json_schema, tools, logprobs)."""
        return capability in self.capabilities


@dataclass(frozen=True)
class Catalog:
    """Providers, models and the price list's date."""

    providers: dict[str, Provider]
    models: dict[str, Model]
    prices_as_of: str
    currency: str

    def model(self, name: str) -> Model | None:
        """A model by name."""
        return self.models.get(name)

    def available(self, name: str) -> bool:
        """Whether the model exists and its provider is enabled."""
        model = self.models.get(name)
        return model is not None and self.providers[model.provider].enabled

    def is_simulated(self, name: str) -> bool:
        """Whether the model is served by the bundled simulator."""
        model = self.models.get(name)
        return model is not None and self.providers[model.provider].simulated

    def cost(self, name: str, prompt_tokens: int, completion_tokens: int) -> Decimal | None:
        """Cost of a call, or None for an unpriced model."""
        model = self.models.get(name)
        if model is None or model.price is None:
            return None
        return model.price.cost(prompt_tokens, completion_tokens)


def _expand(value: str, env: dict[str, str]) -> str:
    return _ENV.sub(lambda m: env.get(m.group(1), ""), value)


def _provider(name: str, raw: dict[str, Any], env: dict[str, str]) -> Provider:
    adapter = raw["adapter"]
    if adapter not in ADAPTERS:
        raise ValueError(f"provider {name}: unknown adapter {adapter!r}")
    base_url = _expand(str(raw["base_url"]), env).rstrip("/")
    key_env = raw.get("api_key_env")
    api_key = env.get(key_env, "") if key_env else ""
    reason = ""
    if not base_url or base_url.startswith("/"):
        reason = "base URL not set"
    elif key_env and not api_key:
        reason = f"{key_env} not set"
    return Provider(name, adapter, base_url, api_key, bool(raw.get("simulated")), not reason, reason)


def load_catalog(catalog_path: Path, pricing_path: Path, env: dict[str, str] | None = None) -> Catalog:
    """Read both files; environment variables fill `${...}` and the API keys."""
    env = dict(os.environ) if env is None else env
    raw = yaml.safe_load(catalog_path.read_text())
    pricing = yaml.safe_load(pricing_path.read_text())
    prices = {
        name: Price(Decimal(str(p["input"])), Decimal(str(p["output"])))
        for name, p in (pricing.get("models") or {}).items()
    }
    providers = {name: _provider(name, spec, env) for name, spec in raw["providers"].items()}
    models: dict[str, Model] = {}
    for name, spec in (raw.get("models") or {}).items():
        if spec["provider"] not in providers:
            raise ValueError(f"model {name}: unknown provider {spec['provider']!r}")
        models[name] = Model(
            name=name,
            provider=spec["provider"],
            upstream=str(spec.get("upstream", name)),
            kind=str(spec.get("kind", "chat")),
            context=int(spec.get("context", 8192)),
            capabilities=frozenset(spec.get("capabilities", [])),
            dimensions=spec.get("dimensions"),
            price=prices.get(name),
        )
    return Catalog(providers, models, str(pricing.get("as_of", "unknown")), str(pricing.get("currency", "USD")))
