"""Load `config/sim.yaml`: the simulated providers, their models and each model's behaviour."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

TASKS = ("extraction", "classification", "rag", "summarization", "chat")
DIALECTS = ("openai", "anthropic", "gemini", "ollama")


@dataclass(frozen=True)
class Errors:
    """Share of calls that fail, by kind."""

    rate_limited: float = 0.0
    server_error: float = 0.0
    timeout: float = 0.0


@dataclass(frozen=True)
class SimModel:
    """One simulated model."""

    name: str
    provider: str
    dialect: str
    kind: str = "chat"
    ttft_median_ms: float = 200.0
    ttft_p95_ms: float = 500.0
    ms_per_token: float = 5.0
    errors: Errors = field(default_factory=Errors)
    quality: dict[str, float] = field(default_factory=dict)
    detectable: float = 0.5
    confidence_correct: float = 0.9
    confidence_wrong: float = 0.7
    injection_follow: float = 0.0
    dimensions: int = 256

    @property
    def ttft_sigma(self) -> float:
        """Lognormal sigma that puts the 95th percentile at `ttft_p95_ms`."""
        if self.ttft_p95_ms <= self.ttft_median_ms or self.ttft_median_ms <= 0:
            return 0.0
        return math.log(self.ttft_p95_ms / self.ttft_median_ms) / 1.6449


@dataclass(frozen=True)
class SimConfig:
    """All simulated providers."""

    seed: int
    models: dict[str, SimModel]

    def provider_models(self, provider: str) -> list[SimModel]:
        """Models served by one provider."""
        return [m for m in self.models.values() if m.provider == provider]

    def dialect_of(self, provider: str) -> str | None:
        """The wire format a provider speaks."""
        return next((m.dialect for m in self.models.values() if m.provider == provider), None)


def _model(name: str, provider: str, dialect: str, raw: dict[str, Any]) -> SimModel:
    ttft = raw.get("ttft_ms", {})
    conf = raw.get("confidence", {})
    quality = {task: float(raw.get("quality", {}).get(task, 0.0)) for task in TASKS}
    return SimModel(
        name=name,
        provider=provider,
        dialect=dialect,
        kind=str(raw.get("kind", "chat")),
        ttft_median_ms=float(ttft.get("median", 200)),
        ttft_p95_ms=float(ttft.get("p95", 500)),
        ms_per_token=float(raw.get("ms_per_token", 5)),
        errors=Errors(**{k: float(v) for k, v in raw.get("errors", {}).items()}),
        quality=quality,
        detectable=float(raw.get("detectable", 0.5)),
        confidence_correct=float(conf.get("correct", 0.9)),
        confidence_wrong=float(conf.get("wrong", 0.7)),
        injection_follow=float(raw.get("injection_follow", 0.0)),
        dimensions=int(raw.get("dimensions", 256)),
    )


def load_config(path: Path) -> SimConfig:
    """Parse and check the simulator's configuration."""
    raw = yaml.safe_load(path.read_text())
    models: dict[str, SimModel] = {}
    for provider, spec in raw["providers"].items():
        dialect = spec["dialect"]
        if dialect not in DIALECTS:
            raise ValueError(f"{provider}: unknown dialect {dialect!r}")
        for name, model_raw in spec["models"].items():
            if name in models:
                raise ValueError(f"model {name!r} is defined twice")
            models[name] = _model(name, provider, dialect, model_raw or {})
    return SimConfig(seed=int(raw.get("seed", 0)), models=models)
