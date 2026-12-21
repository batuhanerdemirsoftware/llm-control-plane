"""Timing, failures, fault injection, token counts and embeddings of the simulated models."""

from __future__ import annotations

import asyncio
import hashlib
import math
import random
import re
import threading
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from simprov.config import SimConfig, SimModel
from simprov.solver import Problem, Solution, solve
from simprov.text import count_tokens, split_tokens


@dataclass
class Fault:
    """An injected fault for one provider or model (set through `POST /_sim/faults`)."""

    error_rate: float = 0.0
    status: int = 503
    latency_multiplier: float = 1.0


@dataclass(frozen=True)
class Failure:
    """A call that fails: an HTTP status, or a hang (`status == 0`) that runs past the client's timeout."""

    status: int
    kind: str


@dataclass
class Reply:
    """A planned answer: the solution, its tokens and when each one is sent."""

    solution: Solution
    prompt_tokens: int
    pieces: list[str]
    finish_reason: str
    ttft_s: float
    per_token_s: float

    @property
    def text(self) -> str:
        """The (possibly truncated) answer text."""
        return "".join(self.pieces)

    @property
    def completion_tokens(self) -> int:
        """Output tokens, at least one."""
        return max(1, len(self.pieces))

    @property
    def total_s(self) -> float:
        """Time the whole answer takes."""
        return self.ttft_s + self.per_token_s * max(0, len(self.pieces) - 1)


@dataclass
class Stats:
    """Counters for `GET /_sim/stats`, used by tests and the load test to confirm what reached a provider."""

    calls: dict[str, int] = field(default_factory=dict)
    failures: dict[str, int] = field(default_factory=dict)


class Engine:
    """Decides latency, failures and answers for the simulated models."""

    def __init__(self, config: SimConfig, time_scale: float = 1.0, timeout_hang_s: float = 120.0) -> None:
        self.config = config
        self.time_scale = time_scale
        self.timeout_hang_s = timeout_hang_s
        self.faults: dict[str, Fault] = {}
        self.stats = Stats()
        self._rng = random.Random(config.seed)  # noqa: S311 - simulation, not security
        self._lock = threading.Lock()

    def _random(self) -> float:
        with self._lock:
            return self._rng.random()

    def _gauss(self) -> float:
        with self._lock:
            return self._rng.gauss(0.0, 1.0)

    def model(self, provider: str, name: str) -> SimModel | None:
        """A model of this provider, or None."""
        model = self.config.models.get(name)
        return model if model is not None and model.provider == provider else None

    def _fault(self, model: SimModel) -> Fault | None:
        return self.faults.get(model.name) or self.faults.get(model.provider)

    def count(self, model: SimModel, failure: Failure | None) -> None:
        """Record a call (and its failure) in the stats."""
        with self._lock:
            self.stats.calls[model.name] = self.stats.calls.get(model.name, 0) + 1
            if failure is not None:
                key = f"{model.name}:{failure.kind}"
                self.stats.failures[key] = self.stats.failures.get(key, 0) + 1

    def roll_failure(self, model: SimModel) -> Failure | None:
        """Whether this call fails, and how."""
        fault = self._fault(model)
        if fault is not None and self._random() < fault.error_rate:
            failure = Failure(fault.status, "injected")
        else:
            r = self._random()
            e = model.errors
            if r < e.rate_limited:
                failure = Failure(429, "rate_limited")
            elif r < e.rate_limited + e.server_error:
                failure = Failure(500, "server_error")
            elif r < e.rate_limited + e.server_error + e.timeout:
                failure = Failure(0, "timeout")
            else:
                failure = None
        self.count(model, failure)
        return failure

    def _ttft_s(self, model: SimModel) -> float:
        ms = model.ttft_median_ms * math.exp(model.ttft_sigma * self._gauss())
        fault = self._fault(model)
        multiplier = fault.latency_multiplier if fault is not None else 1.0
        return ms * multiplier * self.time_scale / 1000.0

    def plan(self, problem: Problem, max_tokens: int | None) -> Reply:
        """Solve the problem and plan how long the answer takes."""
        solution = solve(problem)
        prompt = problem.system + "".join(m.text for m in problem.messages)
        pieces = split_tokens(solution.text) if solution.text else []
        finish = "tool_calls" if solution.tool_call else "stop"
        if max_tokens is not None and len(pieces) > max_tokens:
            pieces, finish = pieces[:max_tokens], "length"
        per_token = problem.model.ms_per_token * self.time_scale / 1000.0
        return Reply(solution, count_tokens(prompt), pieces, finish, self._ttft_s(problem.model), per_token)

    async def hang(self) -> None:
        """Simulate a provider that never answers."""
        await asyncio.sleep(self.timeout_hang_s)

    async def wait(self, reply: Reply) -> None:
        """Sleep for the whole answer (non-streaming calls)."""
        await asyncio.sleep(reply.total_s)

    async def stream(self, reply: Reply, chunk_tokens: int = 4) -> AsyncIterator[str]:
        """Yield the answer in chunks of a few tokens, at the model's pace."""
        await asyncio.sleep(reply.ttft_s)
        pieces = reply.pieces
        for start in range(0, len(pieces), chunk_tokens):
            if start:
                await asyncio.sleep(reply.per_token_s * chunk_tokens)
            yield "".join(pieces[start : start + chunk_tokens])

    async def embed(self, model: SimModel, texts: list[str]) -> list[list[float]]:
        """Deterministic embeddings (hashed word and character-trigram features)."""
        await asyncio.sleep(self._ttft_s(model))
        return [hashed_embedding(t, model.dimensions) for t in texts]


def hashed_embedding(text: str, dimensions: int) -> list[float]:
    """Feature-hashing embedding: words and character trigrams, signed, L2-normalised."""
    vector = [0.0] * dimensions
    lowered = text.lower()
    features = re.findall(r"[a-z0-9]+", lowered)
    features += [lowered[i : i + 3] for i in range(max(0, len(lowered) - 2))]
    for feature in features:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        vector[index] += 1.0 if digest[4] & 1 else -1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [round(v / norm, 6) for v in vector]
