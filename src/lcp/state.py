"""Process-wide gateway state: catalog, providers, caches of keys, policies, budgets and quality scores."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

import httpx
import structlog

from lcp.budgets import Budgets
from lcp.catalog import Catalog
from lcp.policy import Policy, PolicyError, parse_policy
from lcp.providers.registry import ProviderRegistry
from lcp.ratelimit import RateLimiter
from lcp.routing import LatencyBook, QualityBook, QualityScore, Router
from lcp.settings import Settings
from lcp.signals import NaiveBayes
from lcp.store import BudgetRecord, KeyRecord, Store, Writer
from lcp.telemetry import Metrics

log = structlog.get_logger(__name__)
K = TypeVar("K")
V = TypeVar("V")


class TTLCache[K, V]:
    """A small cache of async lookups; concurrent misses for one key share one lookup."""

    def __init__(self, ttl_s: float, clock: Callable[[], float] = time.monotonic, max_size: int = 10_000) -> None:
        self.ttl_s = ttl_s
        self.max_size = max_size
        self._clock = clock
        self._values: dict[K, tuple[float, V]] = {}
        self._pending: dict[K, asyncio.Future[V]] = {}

    def _store(self, key: K, value: V) -> None:
        """Insert, bounded: expired entries go first, then the oldest (lookups of random key ids cannot grow it)."""
        self._values.pop(key, None)
        if len(self._values) >= self.max_size:
            now = self._clock()
            for old in [k for k, (at, _) in self._values.items() if now - at >= self.ttl_s]:
                del self._values[old]
            while len(self._values) >= self.max_size:
                del self._values[next(iter(self._values))]
        self._values[key] = (self._clock(), value)

    async def get(self, key: K, load: Callable[[], Awaitable[V]]) -> V:
        """The cached value, or load it."""
        hit = self._values.get(key)
        if hit is not None and self._clock() - hit[0] < self.ttl_s:
            return hit[1]
        pending = self._pending.get(key)
        if pending is not None:
            return await asyncio.shield(pending)
        future: asyncio.Future[V] = asyncio.get_running_loop().create_future()
        self._pending[key] = future
        try:
            value = await load()
        except BaseException as exc:
            future.set_exception(exc)
            future.exception()  # mark retrieved
            raise
        finally:
            self._pending.pop(key, None)
        self._store(key, value)
        future.set_result(value)
        return value

    def clear(self) -> None:
        """Forget everything."""
        self._values.clear()


@dataclass(frozen=True)
class ActivePolicy:
    """A tenant's active policy and its version."""

    version: int
    policy: Policy


class GatewayState:
    """Everything the request pipeline needs, created once per process."""

    def __init__(
        self,
        settings: Settings,
        catalog: Catalog,
        store: Store,
        writer: Writer,
        client: httpx.AsyncClient,
        pepper: str,
        classifier: NaiveBayes | None,
    ) -> None:
        self.settings = settings
        self.catalog = catalog
        self.store = store
        self.writer = writer
        self.client = client
        self.pepper = pepper
        self.classifier = classifier
        self.registry = ProviderRegistry(
            catalog, client, settings.breaker_failures, settings.breaker_window_s, settings.breaker_open_s
        )
        self.quality = QualityBook()
        self.latency = LatencyBook()
        self.router = Router(catalog, self.quality, self.latency)
        self.limiter = RateLimiter()
        self.budgets = Budgets(store, settings.reservation_ttl_s)
        self.metrics = Metrics()
        self.shadow_slots = asyncio.Semaphore(settings.shadow_concurrency)
        self.background: set[asyncio.Task[None]] = set()
        self._keys: TTLCache[str, KeyRecord | None] = TTLCache(10.0)
        self._policies: TTLCache[str, ActivePolicy | None] = TTLCache(5.0)
        self._budgets: TTLCache[str, list[BudgetRecord]] = TTLCache(10.0)
        self._quality_loaded = 0.0

    async def key(self, key_id: str) -> KeyRecord | None:
        """An API key (cached 10 s, so a revocation takes effect within 10 s)."""
        return await self._keys.get(key_id, lambda: self.store.key(key_id))

    async def policy(self, tenant_id: str) -> ActivePolicy | None:
        """The tenant's active policy (cached 5 s)."""

        async def load() -> ActivePolicy | None:
            row = await self.store.active_policy(tenant_id)
            if row is None:
                return None
            try:
                return ActivePolicy(row[0], parse_policy(row[1]))
            except PolicyError:
                log.error("policy.invalid_in_database", tenant=tenant_id, version=row[0])
                return None

        return await self._policies.get(tenant_id, load)

    async def tenant_budgets(self, tenant_id: str) -> list[BudgetRecord]:
        """The tenant's budgets (cached 10 s)."""
        return await self._budgets.get(tenant_id, lambda: self.store.budgets(tenant_id))

    async def refresh_quality(self, max_age_s: float = 60.0) -> None:
        """Reload benchmark scores at most once a minute."""
        now = time.monotonic()
        if now - self._quality_loaded < max_age_s and self._quality_loaded:
            return
        self._quality_loaded = now
        rows = await self.store.quality_scores()
        self.quality.scores = {
            (r["model"], r["task"]): QualityScore(r["score"], r["ci_low"], r["ci_high"], r["n"])
            for r in rows
            if bool(r["simulated"]) == self.catalog.is_simulated(r["model"])
        }

    def spawn(self, coro: Awaitable[None]) -> None:
        """Run a background task and keep a reference until it ends."""

        async def runner() -> None:
            try:
                await coro
            except Exception:
                log.exception("background_task_failed")

        task = asyncio.create_task(runner())
        self.background.add(task)
        task.add_done_callback(self.background.discard)

    def clear_caches(self) -> None:
        """Forget cached keys, policies and budgets (tests)."""
        self._keys.clear()
        self._policies.clear()
        self._budgets.clear()
