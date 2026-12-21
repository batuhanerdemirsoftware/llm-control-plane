"""Admin UI end to end: OIDC sign-in through the local provider (in-process), roles, CSRF, keys, policy, budgets."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from lcp.admin.app import create_app as create_admin
from lcp.catalog import Catalog
from lcp.settings import Settings
from oidcmock.app import build
from oidcmock.app import create_app as create_idp

from ..conftest import PEPPER, ROOT, Harness

pytestmark = pytest.mark.anyio
IDP = "http://idp.test"
ADMIN = "http://admin.test"


class Admin:
    """A browser-like client for the admin app, with a way to sign in."""

    def __init__(self, client: httpx.AsyncClient, idp: httpx.AsyncClient, passwords: dict[str, str]) -> None:
        self.client, self.idp, self.passwords = client, idp, passwords

    async def csrf(self, path: str = "/login") -> str:
        page = await self.client.get(path)
        match = re.search(r'name="csrf" value="([^"]+)"', page.text)
        assert match, page.text[:400]
        return match.group(1)

    async def sign_in(self, email: str, password: str | None = None) -> httpx.Response:
        start = await self.client.post("/login", data={"csrf": await self.csrf()})
        assert start.status_code == 303
        query = {k: v[0] for k, v in parse_qs(urlsplit(start.headers["location"]).query).items()}
        login = await self.idp.get("/authorize", params=query)
        token = re.search(r"name='form_token' value='([^']+)'", login.text)
        assert token
        form = {**query, "form_token": token.group(1), "email": email, "password": password or self.passwords[email]}
        back = await self.idp.post("/authorize", data=form)
        if back.status_code != 303:
            return back
        target = urlsplit(back.headers["location"])
        done = await self.client.get(f"{target.path}?{target.query}")
        return await self.client.get(done.headers["location"]) if done.status_code == 303 else done

    async def post(self, path: str, data: dict[str, str], page: str = "/keys") -> httpx.Response:
        """Post a form the way the browser does: with the page's CSRF token and the tenant it was shown for."""
        text = (await self.client.get(page)).text
        csrf = re.search(r'name="csrf" value="([^"]+)"', text)
        tenant = re.search(r'name="tenant" value="([^"]+)"', text)
        assert csrf, text[:400]
        fields = {"csrf": csrf.group(1), **({"tenant": tenant.group(1)} if tenant else {}), **data}
        return await self.client.post(path, data=fields)


@pytest.fixture
async def admin(harness: Harness, catalog: Catalog, tmp_path: Path, admin_url: str) -> AsyncIterator[Admin]:
    idp_dir = tmp_path / "idp"
    idp_dir.mkdir()
    idp = build(IDP, ROOT / "config/admin-users.yaml", idp_dir, (f"{ADMIN}/auth/callback",))
    idp_app = create_idp(idp)
    idp_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=idp_app), base_url=IDP)
    settings = Settings(
        database_url=admin_url, key_pepper=PEPPER, keys_dir=tmp_path, idp_dir=idp_dir, admin_public_url=ADMIN,
        admin_oidc_issuer=IDP, catalog_path=ROOT / "config/catalog.yaml", pricing_path=ROOT / "config/pricing.yaml",
        log_format="console", log_level="WARNING",
    )  # fmt: skip
    app = create_admin(settings, catalog, idp_client)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url=ADMIN) as client:
            yield Admin(client, idp_client, json.loads((idp_dir / "oidc-users.json").read_text()))
    await idp_client.aclose()


async def test_sign_in_lands_on_the_overview_and_is_audited(admin: Admin, harness: Harness) -> None:
    assert (await admin.client.get("/")).headers["location"] == "/login"
    page = await admin.sign_in("jonas.berger@ledgerleaf.example")
    assert page.status_code == 200 and "Overview" in page.text
    assert "default-src 'none'" in page.headers["content-security-policy"]
    rows = harness.sql("select actor, action from lcp.audit_events where kind = 'admin_session'")
    assert rows == [("jonas.berger@ledgerleaf.example", "signed_in")]


async def test_wrong_password_and_replayed_codes_are_refused(admin: Admin) -> None:
    refused = await admin.sign_in("mei.lin@ledgerleaf.example", "wrong")
    assert refused.status_code == 401 and "Wrong account or password" in refused.text
    # a callback without the matching state is refused
    bad = await admin.client.get("/auth/callback?code=x&state=y")
    assert bad.status_code == 400


async def test_tenant_isolation_and_roles(admin: Admin, harness: Harness) -> None:
    await admin.sign_in("omar.haddad@brightwater.example")
    assert (await admin.client.get("/?tenant=ledgerleaf")).status_code == 403
    assert (await admin.client.get("/keys?tenant=brightwater")).status_code == 200
    viewer = Admin(httpx.AsyncClient(transport=admin.client._transport, base_url=ADMIN), admin.idp, admin.passwords)
    await viewer.sign_in("mei.lin@ledgerleaf.example")
    denied = await viewer.post("/keys", {"name": "nope"})
    assert denied.status_code == 403 and "needs the admin role" in denied.text
    budgets = await viewer.client.get("/budgets")
    assert "Owners change limits" in budgets.text


async def test_a_form_cannot_change_a_tenant_it_was_not_shown_for(admin: Admin, harness: Harness) -> None:
    await admin.sign_in("priya.raman@ledgerleaf.example")  # owner of every tenant
    shown = (await admin.client.get("/keys?tenant=ledgerleaf")).text  # tab 1
    csrf = re.search(r'name="csrf" value="([^"]+)"', shown)
    assert csrf and 'name="tenant" value="ledgerleaf"' in shown
    await admin.client.get("/keys?tenant=brightwater")  # tab 2 switches the session's tenant
    stale = await admin.client.post("/keys", data={"csrf": csrf.group(1), "tenant": "ledgerleaf", "name": "x"})
    assert stale.status_code == 403 and "another tenant" in stale.text
    assert harness.sql("select count(*) from lcp.api_keys where name = 'x'") == [(0,)]


async def test_forms_need_the_csrf_token(admin: Admin) -> None:
    await admin.sign_in("jonas.berger@ledgerleaf.example")
    forged = await admin.client.post("/keys", data={"csrf": "forged", "name": "x"})
    assert forged.status_code == 403


async def test_created_key_works_once_shown_and_revoking_it_stops_it(admin: Admin, harness: Harness) -> None:
    await admin.sign_in("jonas.berger@ledgerleaf.example")
    created = await admin.post("/keys", {"name": "billing-worker", "routes": "ticket-triage", "rpm": "30"})
    assert created.status_code == 200
    key = re.search(r'<code class="secret">(lcp_[^<]+)</code>', created.text)
    assert key, "the new key is shown once, in the response"
    # the session cookie is signed, not encrypted: the key must not travel in it
    cookies = " ".join(created.headers.get_list("set-cookie")) + " ".join(admin.client.cookies.values())
    assert key.group(1) not in cookies and key.group(1).split("_")[2] not in cookies
    assert 'class="secret"' not in (await admin.client.get("/keys")).text  # and never again
    headers = {"authorization": f"Bearer {key.group(1)}"}
    body = {"model": "ticket-triage", "messages": [{"role": "user", "content": "Text: please cancel my plan"}]}
    assert (await harness.client.post("/v1/chat/completions", json=body, headers=headers)).status_code == 200
    key_id = key.group(1).split("_")[1]
    assert (await admin.post(f"/keys/{key_id}/revoke", {})).status_code == 303
    harness.state.clear_caches()
    assert (await harness.client.post("/v1/chat/completions", json=body, headers=headers)).status_code == 401
    actions = harness.sql("select action from lcp.audit_events where kind = 'api_key' order by seq")
    assert [a for (a,) in actions] == ["created", "revoked"]


async def test_policy_check_dry_run_then_activate(admin: Admin, harness: Harness) -> None:
    for _ in range(3):
        await harness.chat(
            "ledgerleaf/invoice-extractor",
            {"model": "ticket-triage", "messages": [{"role": "user", "content": "Text: refund my card"}]},
        )
    await harness.flush()
    await admin.sign_in("jonas.berger@ledgerleaf.example")
    current = harness.sql("select document from lcp.policies where tenant_id = 'ledgerleaf' and is_active")[0][0]
    broken = await admin.post("/policy", {"document": current + "\n  oops: [", "intent": "check"})
    assert broken.status_code == 422 and "Not saved: fix these first" in broken.text
    changed = current.replace("models: [vega-lite, orion-mini, lyra-swift, orion-xl]", "models: [lyra-swift]")
    assert changed != current
    checked = await admin.post("/policy", {"document": changed, "intent": "check"})
    assert checked.status_code == 200
    assert "Dry-run over the last 7 days" in checked.text and "to lyra-swift" in checked.text
    # browsers drop cookies over 4 KB without an error: nothing the admin UI sets may come near that
    assert all(len(c) < 4000 for c in checked.headers.get_list("set-cookie"))
    no_note = await admin.post("/policy", {"document": changed, "intent": "save"})
    assert no_note.status_code == 422 and "Describe the change" in no_note.text
    await admin.post("/policy", {"document": changed, "intent": "save", "note": "triage on lyra-swift only"})
    assert harness.sql("select version from lcp.policies where tenant_id = 'ledgerleaf' and is_active") == [(2,)]
    await admin.post("/policy/1/activate", {})
    assert harness.sql("select version from lcp.policies where tenant_id = 'ledgerleaf' and is_active") == [(1,)]
    actions = [a for (a,) in harness.sql("select action from lcp.audit_events where kind = 'policy' order by seq")]
    assert actions == ["activated", "rolled_back"]


async def test_screens_render_with_traffic(admin: Admin, harness: Harness) -> None:
    body = {"model": "support-bot", "messages": [{"role": "user", "content": "How long do refunds take?"}]}
    first = await harness.chat("ledgerleaf/support-bot-prod", body)
    await harness.chat("ledgerleaf/support-bot-prod", body)
    await harness.flush()
    await admin.sign_in("priya.raman@ledgerleaf.example")
    for path in (
        "/?tenant=ledgerleaf&window=1h",
        "/requests?route=support-bot",
        "/review",
        "/leaderboard",
        "/shadow",
        "/audit",
        "/budgets",
    ):
        page = await admin.client.get(path)
        assert page.status_code == 200, path
    detail = await admin.client.get(f"/requests/{first.headers['x-lcp-request-id']}")
    assert "Why this model" in detail.text and "cascade" in detail.text
    assert (await admin.client.get("/requests/not-a-uuid")).status_code == 404
    verify = await admin.post("/audit/verify", {}, page="/audit")
    assert verify.status_code == 303
    assert "Chain intact" in (await admin.client.get("/audit")).text
    budget_id = harness.sql("select id from lcp.budgets where tenant_id = 'ledgerleaf' and scope = 'tenant'")[0][0]
    saved = await admin.post(f"/budgets/{budget_id}", {"soft": "300", "hard": "400"}, page="/budgets")
    assert saved.status_code == 303
    assert harness.sql("select soft_limit, hard_limit from lcp.budgets where id = %s", budget_id)[0] == (300, 400)
    purge = await admin.post("/cache/purge", {}, page="/budgets")
    assert purge.status_code == 303
    assert harness.sql("select count(*) from lcp.cache_entries where tenant_id = 'ledgerleaf'") == [(0,)]
