"""Tenant policies: routes, guardrails, caching and token optimization, as a validated YAML document.

Each tenant has one active policy document (versioned in the database, edited in the admin UI). A client picks a
route by sending its name as `model` ("support-bot"), or `auto` for the tenant's default route; a concrete model
name is allowed only if it is in `allowed_models`, and then runs as a pinned route with the tenant's defaults.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from lcp.catalog import Catalog

TASKS = ("extraction", "classification", "rag", "summarization", "chat")
_ROUTE_NAME = re.compile(r"^[a-z][a-z0-9-]{1,40}$")


class Strict(BaseModel):
    """Base: unknown keys are errors, so a typo never silently disables a control."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Strategy(StrEnum):
    """How a route picks its model."""

    PINNED = "pinned"
    CHEAPEST = "cheapest"
    FASTEST = "fastest"
    CASCADE = "cascade"


class Escalation(StrEnum):
    """Reasons a cascade moves to the next model."""

    SCHEMA = "schema"  # the answer does not validate against the requested JSON schema
    LOW_CONFIDENCE = "low_confidence"  # mean token probability under min_confidence (needs logprobs)
    HEDGE = "hedge"  # "I'm not certain", "I don't know" ...
    MISSING_CITATION = "missing_citation"  # a RAG answer without a [S#] citation
    EMPTY = "empty"  # an empty answer


class CascadeConfig(Strict):
    """When to escalate to the next model."""

    min_confidence: float = Field(0.8, ge=0, le=1)
    escalate_on: tuple[Escalation, ...] = (
        Escalation.SCHEMA,
        Escalation.LOW_CONFIDENCE,
        Escalation.HEDGE,
        Escalation.EMPTY,
    )


class CacheConfig(Strict):
    """Response caching for a route."""

    exact: bool = False
    semantic: bool = False
    ttl_s: int = Field(3600, ge=10, le=30 * 86400)
    threshold: float = Field(0.95, ge=0.8, le=1.0)
    scope: Literal["tenant", "key"] = "tenant"
    max_temperature: float = Field(0.3, ge=0, le=2)


class TrimConfig(Strict):
    """Context trimming for long conversations (opt-in)."""

    max_turns: int = Field(12, ge=2, le=500)
    max_tokens: int = Field(4000, ge=200)
    summary: bool = False  # replace the dropped turns with a short extractive note (no model call)


class OptimizeConfig(Strict):
    """Token optimization techniques; each one's savings are measured per request."""

    dedupe: bool = False
    trim: TrimConfig | None = None
    max_output_tokens: int | None = Field(None, ge=1, le=100_000)
    enforce_schema: bool = True  # validate JSON answers; one repair call on failure


class Action(StrEnum):
    """What a guardrail does when it fires."""

    ALLOW = "allow"
    FLAG = "flag"  # allow, but put the request in the review queue
    MASK = "mask"  # replace with placeholders before the model, restore in the answer (input PII only)
    REDACT = "redact"  # replace with a fixed marker
    BLOCK = "block"


class GuardrailConfig(Strict):
    """Guardrail actions. Unset fields inherit from the tenant's defaults."""

    pii_input: Action | None = None
    injection: Action | None = None
    injection_threshold: float | None = Field(None, ge=0, le=1)
    secrets_input: Action | None = None
    topics: Action | None = None
    output_pii: Action | None = None
    output_links: Action | None = None
    canary: Action | None = None
    system_prompt_leak: Action | None = None
    output_schema: Action | None = None

    def merged(self, base: GuardrailConfig) -> GuardrailConfig:
        """The config with unset fields taken from `base`."""
        values = {k: v if v is not None else getattr(base, k) for k, v in self.model_dump().items()}
        return GuardrailConfig(**values)


DEFAULT_GUARDRAILS = GuardrailConfig(
    pii_input=Action.MASK,
    injection=Action.BLOCK,
    injection_threshold=0.5,
    secrets_input=Action.REDACT,
    topics=Action.BLOCK,
    output_pii=Action.REDACT,
    output_links=Action.REDACT,
    canary=Action.BLOCK,
    system_prompt_leak=Action.BLOCK,
    output_schema=Action.FLAG,
)
OFF_GUARDRAILS = GuardrailConfig(
    **dict.fromkeys(GuardrailConfig.model_fields, Action.ALLOW) | {"injection_threshold": 1.0}
)


class ShadowConfig(Strict):
    """Send a sample of the route's traffic to a candidate model too, without affecting the caller."""

    model: str
    sample: float = Field(0.1, ge=0, le=1)


class Topic(Strict):
    """A blocked or flagged topic: case-insensitive regular expressions."""

    name: str
    patterns: tuple[str, ...]

    @field_validator("patterns")
    @classmethod
    def _compiles(cls, patterns: tuple[str, ...]) -> tuple[str, ...]:
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"invalid pattern {pattern!r}: {exc}") from exc
        return patterns


class Route(Strict):
    """One route: how its requests are served."""

    strategy: Strategy = Strategy.PINNED
    models: tuple[str, ...] = Field(min_length=1)
    fallback: tuple[str, ...] = ()
    min_quality: float | dict[str, float] | None = None
    task: Literal["auto", "classifier", "extraction", "classification", "rag", "summarization", "chat"] = "auto"
    cascade: CascadeConfig = CascadeConfig()
    cache: CacheConfig = CacheConfig()
    optimize: OptimizeConfig = OptimizeConfig()
    guardrails: GuardrailConfig = GuardrailConfig()
    shadow: ShadowConfig | None = None
    downgrade_to: str | None = None
    max_input_tokens: int = Field(32_000, ge=100)
    timeout_s: float = Field(60.0, gt=0, le=600)
    retries: int = Field(2, ge=0, le=5)

    def quality_floor(self, task: str) -> float | None:
        """The minimum quality for a task, if any."""
        if isinstance(self.min_quality, dict):
            return self.min_quality.get(task, self.min_quality.get("default"))
        return self.min_quality

    @model_validator(mode="after")
    def _strategy_needs(self) -> Route:
        if self.strategy is Strategy.CASCADE and len(self.models) < 2:
            raise ValueError("a cascade needs at least two models")
        if self.strategy is Strategy.PINNED and len(self.models) != 1:
            raise ValueError("a pinned route has exactly one model (use fallback for the rest)")
        return self


class Policy(Strict):
    """A tenant's whole policy document."""

    version_note: str = ""
    default_route: str | None = None
    allowed_providers: tuple[str, ...] = ()  # empty: every enabled provider
    allowed_models: tuple[str, ...] = ()  # models callable by name (outside a route)
    embedding_models: tuple[str, ...] = ()  # models allowed on /v1/embeddings
    canaries: tuple[str, ...] = ()
    blocked_topics: tuple[Topic, ...] = ()
    link_allow_list: tuple[str, ...] = ()
    guardrails: GuardrailConfig = DEFAULT_GUARDRAILS
    routes: dict[Annotated[str, Field(pattern=_ROUTE_NAME.pattern)], Route] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _default_route_exists(self) -> Policy:
        if self.default_route is not None and self.default_route not in self.routes:
            raise ValueError(f"default_route {self.default_route!r} is not a route")
        return self

    def effective_guardrails(self, route: Route) -> GuardrailConfig:
        """The route's guardrails with the tenant's defaults filled in."""
        return route.guardrails.merged(self.guardrails.merged(DEFAULT_GUARDRAILS))


class PolicyError(ValueError):
    """A policy document that cannot be used, with a list of readable problems."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


def check_models(policy: Policy, catalog: Catalog) -> list[str]:
    """Problems with the models a policy names (unknown, embedding models, not allowed by the provider list)."""
    problems: list[str] = []

    def check(where: str, name: str) -> None:
        model = catalog.model(name)
        if model is None:
            problems.append(f"{where}: unknown model {name!r}")
        elif model.kind != "chat":
            problems.append(f"{where}: {name!r} is not a chat model")
        elif policy.allowed_providers and model.provider not in policy.allowed_providers:
            problems.append(f"{where}: {name!r} is served by {model.provider}, which is not in allowed_providers")

    for name in policy.allowed_models:
        check("allowed_models", name)
    for name in policy.embedding_models:
        model = catalog.model(name)
        if model is None or model.kind != "embedding":
            problems.append(f"embedding_models: {name!r} is not an embedding model")
        elif policy.allowed_providers and model.provider not in policy.allowed_providers:
            problems.append(
                f"embedding_models: {name!r} is served by {model.provider}, which is not in allowed_providers"
            )
    for route_name, route in policy.routes.items():
        for name in (*route.models, *route.fallback):
            check(f"routes.{route_name}", name)
        if route.shadow:
            check(f"routes.{route_name}.shadow", route.shadow.model)
        if route.downgrade_to:
            check(f"routes.{route_name}.downgrade_to", route.downgrade_to)
    return problems


def parse_policy(text: str, catalog: Catalog | None = None) -> Policy:
    """Parse and validate a YAML policy; raise `PolicyError` listing every problem found."""
    try:
        raw: Any = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise PolicyError([f"not valid YAML: {exc}"]) from exc
    if not isinstance(raw, dict):
        raise PolicyError(["the policy must be a YAML mapping"])
    try:
        policy = Policy.model_validate(raw)
    except ValidationError as exc:
        problems = [f"{'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}" for e in exc.errors()]
        raise PolicyError(problems) from exc
    if catalog is not None:
        problems = check_models(policy, catalog)
        if problems:
            raise PolicyError(problems)
    return policy


def resolve_route(policy: Policy, requested: str) -> tuple[str, Route] | None:
    """The route for a requested `model` value: a route name, `auto`, or an allowed model name."""
    if requested in policy.routes:
        return requested, policy.routes[requested]
    if requested == "auto" and policy.default_route:
        return policy.default_route, policy.routes[policy.default_route]
    if requested in policy.allowed_models:
        return f"direct:{requested}", Route(strategy=Strategy.PINNED, models=(requested,))
    return None
