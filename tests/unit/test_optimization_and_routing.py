"""Token optimization, policy validation, routing plans, cascades, resilience, budgets, keys and rate limits."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from lcp.budgets import forecast, period_end, period_start
from lcp.cascade import escalation_reason
from lcp.catalog import Catalog
from lcp.chat import ChatMessage, ChatRequest, ChatResult
from lcp.keys import hash_secret, new_key, parse_key, resolve_pepper, verify_secret
from lcp.policy import CascadeConfig, Escalation, OptimizeConfig, PolicyError, TrimConfig, parse_policy, resolve_route
from lcp.providers.base import ProviderError
from lcp.ratelimit import RateLimiter
from lcp.resilience import Attempts, BreakerState, CircuitBreaker, RetryPolicy, with_retries
from lcp.routing import LatencyBook, QualityBook, QualityScore, Router
from lcp.signals import Signals
from lcp.synth import SUPPORT_INSTRUCTIONS
from lcp.tokenopt import dedupe, optimize, trim

ROOT = Path(__file__).resolve().parents[2]


def _req(*messages: tuple[str, str], **kw: object) -> ChatRequest:
    return ChatRequest(tuple(ChatMessage(r, c) for r, c in messages), **kw)  # type: ignore[arg-type]


def test_dedupe_removes_repeated_instructions() -> None:
    request = _req(("system", SUPPORT_INSTRUCTIONS), ("user", SUPPORT_INSTRUCTIONS + "\n\nHow do refunds work?"))
    out, saved = dedupe(request)
    assert saved > 50
    assert out.messages[-1].content.startswith("[repeated block omitted: same as in message 1]")
    assert out.messages[-1].content.endswith("How do refunds work?")


def test_trim_keeps_recent_turns_and_notes_what_was_dropped() -> None:
    turns = [("user" if i % 2 == 0 else "assistant", f"Question number {i}. More words here.") for i in range(20)]
    request = _req(("system", "Be brief."), *turns)
    out, saved = trim(request, max_turns=4, max_tokens=4000, summary=True)
    assert saved > 0
    assert [m.role for m in out.messages][:2] == ["system", "system"]
    assert "16 messages omitted" in out.messages[1].content
    assert len(out.conversation) == 4
    same, zero = trim(_req(("user", "hi")), max_turns=4, max_tokens=4000, summary=False)
    assert zero == 0 and same.messages[0].content == "hi"


def test_optimize_measures_each_technique_and_caps_output() -> None:
    config = OptimizeConfig(dedupe=True, trim=TrimConfig(max_turns=2, max_tokens=200), max_output_tokens=100)
    request = _req(
        ("system", SUPPORT_INSTRUCTIONS),
        ("user", "a"),
        ("assistant", "b"),
        ("user", SUPPORT_INSTRUCTIONS + "\n\nq"),
        max_tokens=900,
    )
    out, report = optimize(request, config)
    assert set(report.saved_tokens) == {"dedupe", "trim"}
    assert out.max_tokens == 100 and report.max_tokens_before == 900


def test_policy_validation_lists_every_problem(catalog: Catalog) -> None:
    with pytest.raises(PolicyError) as err:
        parse_policy("routes:\n  rr:\n    strategy: cascade\n    models: [orion-mini]\n    bogus: 1\n", catalog)
    text = " ".join(err.value.problems)
    assert "bogus" in text
    with pytest.raises(PolicyError):
        parse_policy("routes:\n  r:\n    models: [no-such-model]\n", catalog)
    with pytest.raises(PolicyError):
        parse_policy(": not yaml : [", catalog)
    policy = parse_policy((ROOT / "config/policies/ledgerleaf.yaml").read_text(), catalog)
    assert resolve_route(policy, "support-bot") is not None
    assert resolve_route(policy, "auto") is not None
    assert resolve_route(policy, "orion-mini") is not None  # an allowed model becomes a direct route
    assert resolve_route(policy, "orion-xl") is None


def _signals(task: str = "extraction", tokens: int = 300) -> Signals:
    return Signals(task, "test", tokens, False, False, "en", 1)


def test_cheapest_strategy_uses_benchmark_scores(catalog: Catalog) -> None:
    policy = parse_policy((ROOT / "config/policies/ledgerleaf.yaml").read_text(), catalog)
    route = policy.routes["extraction"]
    book = QualityBook({
        ("vega-lite", "extraction"): QualityScore(0.78, 0.66, 0.87, 60),
        ("orion-mini", "extraction"): QualityScore(0.85, 0.74, 0.92, 60),
        ("lyra-swift", "extraction"): QualityScore(0.97, 0.89, 0.99, 60),
    })  # fmt: skip
    plan = Router(catalog, book, LatencyBook()).plan(route, policy, _signals(), 400)
    assert plan.models[0] == "lyra-swift"
    assert any("lyra-swift" in r for r in plan.reasons)
    unscored = Router(catalog, QualityBook(), LatencyBook()).plan(route, policy, _signals(), 400)
    assert unscored.models[0] == route.models[0]  # no scores: the route's own order
    down = Router(catalog, book, LatencyBook()).plan(
        policy.routes["support-bot"], policy, _signals("chat"), 300, downgrade="team"
    )
    assert down.downgraded and down.models == ["orion-mini"]


def test_cascade_escalation_reasons() -> None:
    config = CascadeConfig(escalate_on=tuple(Escalation))
    plain = _req(("user", "q"))
    schema = _req(("user", "q"), json_schema={"type": "object", "required": ["a"]})
    assert escalation_reason(ChatResult(""), plain, "chat", config) == "empty answer"
    assert "schema" in (escalation_reason(ChatResult("{}"), schema, "extraction", config) or "")
    assert "confidence" in (escalation_reason(ChatResult("ok", confidence=0.4), plain, "chat", config) or "")
    assert escalation_reason(ChatResult("I'm not certain, but maybe"), plain, "chat", config) == "the answer hedges"
    assert escalation_reason(ChatResult("Answer."), plain, "rag", config) == "no citation in a RAG answer"
    assert escalation_reason(ChatResult("Answer [S1].", confidence=0.95), plain, "rag", config) is None


def test_breaker_opens_half_opens_and_closes() -> None:
    now = [0.0]
    breaker = CircuitBreaker("p", failure_threshold=2, window_s=10, open_s=5, clock=lambda: now[0])
    breaker.record_failure()
    breaker.record_failure()
    assert breaker.state is BreakerState.OPEN and not breaker.allow()
    now[0] = 6
    assert breaker.allow() and not breaker.allow()  # one probe at a time
    breaker.record_failure()
    assert breaker.state is BreakerState.OPEN
    now[0] = 12
    assert breaker.allow()
    breaker.record_success()
    state: BreakerState = breaker.state  # mypy narrowed the property to OPEN above
    assert state is BreakerState.CLOSED and breaker.opened_count == 2


def test_retries_honour_retry_after_and_stop_on_permanent_errors() -> None:
    policy = RetryPolicy(max_attempts=3, base_delay_s=0.0, max_delay_s=0.01, jitter=0)
    assert policy.delay(1, 5.0) == 0.01
    calls = []

    async def flaky() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise ProviderError("p", 503, "busy")
        return "ok"

    breaker = CircuitBreaker("p", failure_threshold=10)
    attempts = Attempts()
    assert asyncio.run(with_retries(flaky, breaker, policy, attempts, time.monotonic() + 5)) == "ok"
    assert attempts.count == 3 and len(attempts.errors or []) == 2

    async def bad() -> str:
        raise ProviderError("p", 400, "bad request")

    with pytest.raises(ProviderError):
        asyncio.run(with_retries(bad, breaker, policy, Attempts(), time.monotonic() + 5))
    assert breaker.state is BreakerState.CLOSED  # a client error says nothing about the provider's health


def test_budget_periods_and_forecast() -> None:
    now = datetime(2027, 3, 15, 12, tzinfo=UTC)
    assert period_start("month", now) == datetime(2027, 3, 1, tzinfo=UTC)
    assert period_end("month", period_start("month", now)) == datetime(2027, 4, 1, tzinfo=UTC)
    assert period_start("day", now) == datetime(2027, 3, 15, tzinfo=UTC)
    start = period_start("month", now)
    fc = forecast(Decimal(70), Decimal(10), start, period_end("month", start), Decimal(100), now)
    assert fc.projected == pytest.approx(Decimal(70) + Decimal(10) * Decimal("16.5"), rel=Decimal("0.01"))
    assert fc.exhausted_at == now + timedelta(days=3)
    assert forecast(Decimal(0), Decimal(0), start, period_end("month", start), None, now).exhausted_at is None
    tiny = forecast(Decimal(1), Decimal("0.0000001"), start, period_end("month", start), Decimal(10**9), now)
    assert tiny.exhausted_at is None  # far beyond the period (and beyond datetime's range)


def test_keys_and_pepper(tmp_path: Path) -> None:
    key_id, full, secret = new_key()
    assert parse_key(full) == (key_id, secret)
    assert parse_key("lcp_short") is None and parse_key("sk-other") is None
    stored = hash_secret("p" * 40, secret)
    assert verify_secret("p" * 40, secret, stored) and not verify_secret("p" * 40, secret + "x", stored)
    with pytest.raises(ValueError):
        resolve_pepper("change-me", tmp_path)
    generated = resolve_pepper("", tmp_path)
    assert len(generated) >= 32 and resolve_pepper("", tmp_path) == generated
    assert oct((tmp_path / next(p.name for p in tmp_path.iterdir())).stat().st_mode)[-3:] == "600"


def test_rate_limiter_and_concurrency() -> None:
    limiter = RateLimiter()
    assert limiter.check("k", 2) == 0 and limiter.check("k", 2) == 0
    assert limiter.check("k", 2) > 0
    assert limiter.acquire("c", 1) and not limiter.acquire("c", 1)
    limiter.release("c")
    assert limiter.acquire("c", 1)


def test_dry_run_compares_planned_models_not_served_ones(catalog: Catalog) -> None:
    from lcp.admin.dryrun import dry_run

    text = (ROOT / "config/policies/ledgerleaf.yaml").read_text()
    policy = parse_policy(text, catalog)
    book = QualityBook({
        ("lyra-swift", "extraction"): QualityScore(0.95, 0.89, 0.99, 60),
        ("orion-xl", "extraction"): QualityScore(1.0, 0.94, 1.0, 60),
    })  # fmt: skip
    router = Router(catalog, book, LatencyBook())
    stored = {"task": "chat", "prompt_tokens": 400, "turns": 1, "language": "en"}

    def row(i: int, route: str, served: str) -> dict[str, object]:
        signals = {**stored, "task": "extraction", "has_schema": True} if route == "extraction" else stored
        return {"id": i, "route": route, "model_served": served, "status": "ok", "cost_usd": "0.001",
                "prompt_tokens": 400, "completion_tokens": 80, "signals": signals, "guardrails": [], "cache": "miss"}  # fmt: skip

    # escalated, cached and fallback rows served by other models than the plan's first one
    rows = [row(1, "support-bot", "orion-xl"), row(2, "support-bot", "lyra-swift"), row(3, "extraction", "orion-xl")]
    same = dry_run(rows, policy, policy, router)
    assert same.requests == 3 and same.changed == 0 and same.estimated_cost == same.estimated_current

    stricter = parse_policy(
        text.replace("min_quality: {extraction: 0.9, default: 0.9}", "min_quality: {extraction: 0.97, default: 0.9}"),
        catalog,
    )
    moved = dry_run(rows, policy, stricter, router)
    assert moved.changed == 1 and moved.model_changes[("lyra-swift", "orion-xl")] == 1
    assert moved.estimated_cost > moved.estimated_current


def test_meaning_key_separates_what_similarity_cannot() -> None:
    from lcp.embeddings import embed, meaning_key

    def cosine(a: str, b: str) -> float:
        return sum(x * y for x, y in zip(embed(a), embed(b), strict=True))

    approve = (
        "Please check the account history for customer 4471 and confirm that we approve the refund request "
        "for the March invoice of the annual business plan today"
    )
    deny = approve.replace("approve", "deny")
    assert cosine(approve, deny) > 0.92  # similarity alone would serve one's answer for the other
    assert meaning_key(approve) != meaning_key(deny)
    assert meaning_key("10000 USD due") != meaning_key("90000 USD due")
    assert meaning_key("Can I refund you?") != meaning_key("Can you refund me?")
    assert meaning_key("Hi! How can I reset my passwords?") == meaning_key("how can i reset my password")


@pytest.mark.anyio
async def test_ttl_cache_stays_bounded() -> None:
    from lcp.state import TTLCache

    cache: TTLCache[str, None] = TTLCache(10.0, max_size=100)

    async def missing() -> None:
        return None

    for i in range(1_000):
        await cache.get(f"random-{i}", missing)
    assert len(cache._values) <= 100


@pytest.mark.anyio
async def test_a_stream_holds_its_concurrency_slot_until_it_ends() -> None:
    from types import SimpleNamespace

    from lcp.gateway import _release_after

    limiter = RateLimiter()
    assert limiter.acquire("key:k", 1)

    async def chunks() -> AsyncIterator[bytes]:
        yield b"a"
        yield b"b"

    state = SimpleNamespace(limiter=limiter)
    stream = _release_after(chunks(), state, "key:k")  # type: ignore[arg-type]
    assert await stream.__anext__() == b"a"
    assert not limiter.acquire("key:k", 1)  # still streaming: a second request of this key waits
    assert [c async for c in stream] == [b"b"]
    assert limiter.acquire("key:k", 1)  # released at the end
