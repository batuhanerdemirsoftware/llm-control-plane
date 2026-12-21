"""Shared fixtures.

Integration tests need the PostgreSQL test database (run them in the compose `tests` service). The simulated
providers run in-process (ASGI transport, latency scaled to zero), so no network is used.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import psycopg
import pytest
from fastapi import FastAPI

from lcp.catalog import Catalog, load_catalog
from lcp.gateway import create_app
from lcp.logging import configure_logging
from lcp.seed import seed
from lcp.settings import Settings
from lcp.state import GatewayState
from simprov.app import create_app as create_sim
from simprov.config import load_config
from simprov.engine import Engine

ROOT = Path(__file__).resolve().parents[1]
SIM_KEY = "test-sim-key"
SIM_ADMIN = "test-sim-admin"
PEPPER = "test-pepper-0123456789abcdef0123456789abcdef"
configure_logging("WARNING", "console")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="session")
def catalog() -> Catalog:
    env = {"SIM_BASE_URL": "http://sim", "SIM_API_KEY": SIM_KEY}
    return load_catalog(ROOT / "config/catalog.yaml", ROOT / "config/pricing.yaml", env)


@pytest.fixture
def sim_engine() -> Engine:
    return Engine(load_config(ROOT / "config/sim.yaml"), time_scale=0.0, timeout_hang_s=0.05)


@pytest.fixture
def sim_app(sim_engine: Engine) -> FastAPI:
    return create_sim(sim_engine, SIM_KEY, SIM_ADMIN)


@pytest.fixture
async def sim_client(sim_app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=sim_app), base_url="http://sim") as client:
        yield client


def _url(name: str) -> str:
    url = os.environ.get(name)
    if not url:
        pytest.skip(f"{name} not set (run inside the compose `tests` service)")
    return url


@pytest.fixture(scope="session")
def migrated() -> str:
    """Rebuild the test schema once, as the schema owner."""
    owner = _url("TEST_OWNER_DATABASE_URL")
    with psycopg.connect(owner.replace("postgresql+psycopg://", "postgresql://"), autocommit=True) as conn:
        for (name,) in conn.execute("select tablename from pg_tables where schemaname = 'lcp'").fetchall():
            conn.execute(f'drop table if exists lcp."{name}" cascade')
        for (sig,) in conn.execute(
            "select p.oid::regprocedure::text from pg_proc p join pg_namespace n on n.oid = p.pronamespace where n.nspname = 'lcp'"
        ).fetchall():
            conn.execute(f"drop function if exists {sig} cascade")
    env = {**os.environ, "MIGRATIONS_DATABASE_URL": owner}
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"], cwd=ROOT, env=env, check=True, capture_output=True
    )
    return owner


TABLES = (
    "lcp.review_queue, lcp.shadow_results, lcp.requests, lcp.cache_entries, lcp.idempotency, lcp.budget_alerts, "
    "lcp.budget_reservations, lcp.budget_usage, lcp.budgets, lcp.api_keys, lcp.policies, lcp.teams, lcp.tenants, "
    "lcp.quality_scores, lcp.audit_events"
)


@pytest.fixture
def admin_url(migrated: str) -> str:
    return _url("TEST_ADMIN_DATABASE_URL")


@pytest.fixture
def gateway_url(migrated: str) -> str:
    return _url("TEST_DATABASE_URL")


@pytest.fixture
def seeded(migrated: str, admin_url: str, catalog: Catalog, tmp_path: Path) -> dict[str, dict[str, str]]:
    """Empty tables, the demo tenants seeded; returns the issued keys by "tenant/name"."""
    with psycopg.connect(migrated.replace("postgresql+psycopg://", "postgresql://"), autocommit=True) as conn:
        conn.execute(f"truncate {TABLES} restart identity cascade")
        conn.execute("update lcp.audit_head set seq = 0, hash = repeat('0', 64)")
    assert seed(admin_url, ROOT / "config/tenants.yaml", catalog, PEPPER, tmp_path, ROOT)
    keys: dict[str, dict[str, str]] = json.loads((tmp_path / "demo-keys.json").read_text())
    return keys


@dataclass
class Harness:
    """A running gateway (in-process) with the simulator behind it."""

    client: httpx.AsyncClient
    app: FastAPI
    keys: dict[str, dict[str, str]]
    sim: Engine
    admin_url: str

    @property
    def state(self) -> GatewayState:
        state: GatewayState = self.app.state.lcp
        return state

    def auth(self, name: str) -> dict[str, str]:
        return {"authorization": f"Bearer {self.keys[name]['key']}"}

    async def chat(self, name: str, body: dict[str, Any], **headers: str) -> httpx.Response:
        return await self.client.post("/v1/chat/completions", json=body, headers={**self.auth(name), **headers})

    async def flush(self) -> None:
        await self.state.writer.flush()

    def sql(self, query: str, *params: Any) -> list[tuple[Any, ...]]:
        with psycopg.connect(self.admin_url) as conn:
            cur = conn.execute(query, params)
            return cur.fetchall() if cur.description else []

    def set_policy(self, tenant: str, document: str) -> None:
        with psycopg.connect(self.admin_url) as conn, conn.transaction():
            version = conn.execute(
                "select max(version) + 1 from lcp.policies where tenant_id = %s", (tenant,)
            ).fetchone()
            assert version is not None
            conn.execute("update lcp.policies set is_active = false where tenant_id = %s", (tenant,))
            conn.execute(
                "insert into lcp.policies (tenant_id, version, document, created_by, is_active) values (%s, %s, %s, 'test', true)",
                (tenant, version[0], document),
            )
        self.state.clear_caches()


@pytest.fixture
async def harness(
    seeded: dict[str, dict[str, str]], gateway_url: str, admin_url: str, catalog: Catalog,
    sim_client: httpx.AsyncClient, sim_engine: Engine, tmp_path: Path,
) -> AsyncIterator[Harness]:  # fmt: skip
    settings = Settings(
        database_url=gateway_url, key_pepper=PEPPER, keys_dir=tmp_path, log_flush_interval_s=3600,
        retry_base_delay_s=0.0, catalog_path=ROOT / "config/catalog.yaml", pricing_path=ROOT / "config/pricing.yaml",
        classifier_path=ROOT / "data/task-classifier.jsonl", log_format="console", log_level="WARNING",
    )  # fmt: skip
    app = create_app(settings, catalog, sim_client)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
            yield Harness(client, app, seeded, sim_engine, admin_url)


@pytest.fixture
def repo_root() -> Iterator[Path]:
    yield ROOT
