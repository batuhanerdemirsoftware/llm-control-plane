"""Load the demo tenants (`config/tenants.yaml`) into an empty database, as the admin role.

API key secrets are generated here and written once to `<keys_dir>/demo-keys.json` (mode 0600), which the demo
scripts and the optimization audit read; only their HMAC is stored in the database.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import psycopg
import yaml
from psycopg.types.json import Jsonb

from lcp.catalog import Catalog
from lcp.keys import hash_secret, new_key
from lcp.policy import parse_policy


def seed(conninfo: str, tenants_path: Path, catalog: Catalog, pepper: str, keys_dir: Path, root: Path = Path()) -> bool:
    """Seed once; returns False (and changes nothing) when tenants already exist."""
    spec: dict[str, Any] = yaml.safe_load(tenants_path.read_text())
    issued: dict[str, dict[str, str]] = {}
    with psycopg.connect(conninfo.replace("postgresql+psycopg://", "postgresql://")) as conn, conn.transaction():
        if conn.execute("select 1 from lcp.tenants limit 1").fetchone():
            return False
        for tenant in spec["tenants"]:
            tid = tenant["id"]
            policy_text = (root / tenant["policy"]).read_text()
            parse_policy(policy_text, catalog)  # refuse to seed an invalid policy
            conn.execute(
                "insert into lcp.tenants (id, name, rpm) values (%s, %s, %s)", (tid, tenant["name"], tenant.get("rpm"))
            )
            for team in tenant.get("teams", []):
                conn.execute(
                    "insert into lcp.teams (id, tenant_id, name) values (%s, %s, %s)", (team["id"], tid, team["name"])
                )
            conn.execute(
                "insert into lcp.policies (tenant_id, version, document, note, created_by, is_active) "
                "values (%s, 1, %s, 'seed', 'seed', true)",
                (tid, policy_text),
            )
            key_ids: dict[str, str] = {}
            for key in tenant.get("keys", []):
                key_id, full, secret = new_key()
                key_ids[key["name"]] = key_id
                conn.execute(
                    "insert into lcp.api_keys (id, tenant_id, team_id, name, secret_hash, routes, rpm, created_by) "
                    "values (%s, %s, %s, %s, %s, %s, %s, 'seed')",
                    (
                        key_id,
                        tid,
                        key.get("team"),
                        key["name"],
                        hash_secret(pepper, secret),
                        key.get("routes"),
                        key.get("rpm"),
                    ),
                )
                issued[f"{tid}/{key['name']}"] = {"key": full, "id": key_id, "tenant": tid}
            for budget in tenant.get("budgets", []):
                scope_id = {"tenant": tid, "team": budget.get("team"), "key": key_ids.get(budget.get("key", ""))}[
                    budget["scope"]
                ]
                conn.execute(
                    "insert into lcp.budgets (tenant_id, scope, scope_id, period, metric, soft_limit, hard_limit, "
                    "created_by) "
                    "values (%s, %s, %s, %s, %s, %s, %s, 'seed')",
                    (
                        tid,
                        budget["scope"],
                        scope_id,
                        budget["period"],
                        budget["metric"],
                        budget.get("soft"),
                        budget.get("hard"),
                    ),
                )
            conn.execute(
                "insert into lcp.audit_events (tenant_id, actor, kind, action, detail) "
                "values (%s, 'seed', 'tenant', 'created', %s)",
                (tid, Jsonb({"policy_version": 1, "keys": sorted(key_ids.values())})),
            )
    keys_dir.mkdir(parents=True, exist_ok=True)
    target = keys_dir / "demo-keys.json"
    target.touch(mode=0o600)
    target.chmod(0o600)
    target.write_text(json.dumps(issued, indent=2))
    return True
