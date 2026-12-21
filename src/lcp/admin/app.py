"""The control plane's admin UI: sign-in, dashboards, requests, keys, policies, budgets, reviews and the audit log.

Server-rendered pages, no JavaScript. It connects to the database as `lcp_admin` (read everything, write only
tenants' configuration, review decisions and audit events). Every change is written to the audit chain in the
same transaction as the change. Sessions are signed cookies (HttpOnly, SameSite=Lax, 8 hours); every form carries
a per-session CSRF token; pages set a strict Content-Security-Policy.
"""

from __future__ import annotations

import asyncio
import hmac
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import httpx
import structlog
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment, FileSystemLoader, select_autoescape
from psycopg.types.json import Jsonb
from starlette.middleware.sessions import SessionMiddleware

from lcp.admin import queries as q
from lcp.admin import views
from lcp.admin.auth import OIDCClient, OIDCError, Principal, Role, pkce_pair
from lcp.admin.dryrun import dry_run
from lcp.audit_log import verify_chain
from lcp.catalog import Catalog, load_catalog
from lcp.keys import hash_secret, load_or_create_secret, new_key, resolve_pepper
from lcp.logging import configure_logging
from lcp.policy import PolicyError, parse_policy
from lcp.routing import LatencyBook, QualityBook, QualityScore, Router
from lcp.settings import Settings
from lcp.store import make_pool

log = structlog.get_logger(__name__)
HERE = Path(__file__).parent
SESSION_MAX_AGE = 8 * 3600
CSP = (
    "default-src 'none'; style-src 'self'; font-src 'self'; img-src 'self' data:; form-action 'self' {idp}; "
    "frame-ancestors 'none'; base-uri 'none'"
)


class Forbidden(Exception):  # noqa: N818 - reads better at the call sites
    """The signed-in person lacks the role for this action."""


class NotSignedIn(Exception):  # noqa: N818
    """No session."""


def create_app(
    settings: Settings | None = None, catalog: Catalog | None = None, http_client: httpx.AsyncClient | None = None
) -> FastAPI:
    """Build the admin app; tests pass an HTTP client that reaches the OIDC provider in-process."""
    settings = settings or Settings()
    configure_logging(settings.log_level, settings.log_format)
    env = Environment(
        loader=FileSystemLoader(HERE / "templates"),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    views.install(env)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        pool = make_pool(settings.database_url)
        await pool.open(wait=True, timeout=30)
        client = http_client or httpx.AsyncClient()
        secret_path = settings.idp_dir / "oidc-client-secret"
        app.state.pool = pool
        app.state.catalog = catalog or load_catalog(settings.catalog_path, settings.pricing_path)
        app.state.pepper = resolve_pepper(settings.key_pepper, settings.keys_dir)
        app.state.oidc = OIDCClient(
            settings.admin_oidc_issuer,
            settings.admin_oidc_internal_url,
            "lcp-admin",
            settings.admin_oidc_client_secret or (secret_path.read_text().strip() if secret_path.exists() else ""),
            f"{settings.admin_public_url.rstrip('/')}/auth/callback",
            client,
        )
        try:
            yield
        finally:
            await pool.close()
            if http_client is None:
                await client.aclose()

    app = FastAPI(title="LLM Control Plane admin", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    session_secret = settings.admin_session_secret or load_or_create_secret(settings.keys_dir / "admin-session-secret")
    app.add_middleware(
        SessionMiddleware,
        secret_key=session_secret,
        session_cookie="lcp_admin",
        max_age=SESSION_MAX_AGE,
        same_site="lax",
        https_only=settings.admin_public_url.startswith("https://"),
    )
    app.mount("/static/fonts", StaticFiles(directory=HERE.parent / "report" / "fonts"), name="fonts")
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    csp = CSP.format(idp=settings.admin_oidc_issuer)

    @app.middleware("http")
    async def security_headers(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        response = await call_next(request)
        response.headers.setdefault("content-security-policy", csp)
        response.headers["x-frame-options"] = "DENY"
        response.headers["x-content-type-options"] = "nosniff"
        response.headers["referrer-policy"] = "same-origin"
        if not request.url.path.startswith("/static"):
            response.headers["cache-control"] = "no-store"
        return response

    @app.exception_handler(NotSignedIn)
    async def not_signed_in(request: Request, exc: NotSignedIn) -> Response:
        return RedirectResponse("/login", status_code=303)

    @app.exception_handler(Forbidden)
    async def forbidden(request: Request, exc: Forbidden) -> Response:
        return page(request, "message.html.j2", {"title": "Not allowed", "message": str(exc)}, status=403)

    # ------------------------------------------------------------------------------ helpers
    def principal(request: Request) -> Principal:
        data = request.session.get("user")
        if not data:
            raise NotSignedIn
        return Principal.from_session(data)

    async def known_tenants(request: Request) -> list[dict[str, Any]]:
        async with request.app.state.pool.connection() as conn:
            return await q.tenants(conn)

    async def tenant_for(request: Request, need: Role = Role.viewer) -> tuple[Principal, str, Role]:
        user = principal(request)
        known = [t["id"] for t in await known_tenants(request)]
        visible = user.tenants(known)
        if not visible:
            raise Forbidden("Your account has no tenant in this control plane.")
        tenant = request.query_params.get("tenant") or request.session.get("tenant") or visible[0]
        if tenant not in visible:
            raise Forbidden("You do not have access to that tenant.")
        role = user.role(tenant)
        assert role is not None  # noqa: S101 - visible implies a role
        if role < need:
            raise Forbidden(f"This needs the {need.name} role in {tenant}; you are {role.name}.")
        request.session["tenant"] = tenant
        return user, tenant, role

    def page(request: Request, template: str, ctx: dict[str, Any], status: int = 200) -> HTMLResponse:
        data = request.session.get("user")
        user = Principal.from_session(data) if data else None
        if "csrf" not in request.session:
            request.session["csrf"] = secrets.token_urlsafe(24)
        flash = request.session.pop("flash", None)
        body = env.get_template(template).render(
            request=request, user=user, csrf=request.session["csrf"], flash=flash, path=request.url.path, **ctx
        )
        return HTMLResponse(body, status)

    async def form(request: Request, tenant: str | None = None) -> dict[str, str]:
        data = {k: str(v) for k, v in (await request.form()).items()}
        expected = request.session.get("csrf", "")
        if not expected or not hmac.compare_digest(data.get("csrf", ""), expected):
            raise Forbidden("The form expired or came from another site. Reload the page and try again.")
        # every tenant form carries the tenant it was shown for: switching tenant in another tab must not send
        # this form's change to the other tenant
        if tenant is not None and data.get("tenant") != tenant:
            raise Forbidden("This form belongs to another tenant than the one now selected. Reload the page.")
        return data

    async def chrome(request: Request, tenant: str, role: Role) -> dict[str, Any]:
        user = principal(request)
        tenants = [t for t in await known_tenants(request) if user.role(t["id"]) is not None]
        return {"tenant": tenant, "role": role.name, "tenants": tenants, "Role": Role, "can": lambda r: role >= Role[r]}

    def flash(request: Request, message: str, kind: str = "ok") -> None:
        request.session["flash"] = {"message": message, "kind": kind}

    async def audit(conn: Any, tenant: str | None, actor: str, kind: str, action: str, detail: dict[str, Any]) -> None:
        await conn.execute(
            "insert into lcp.audit_events (tenant_id, actor, kind, action, detail) values (%s, %s, %s, %s, %s)",
            (tenant, actor, kind, action, Jsonb(detail)),
        )

    async def activate_new(conn: Any, tenant: str, text: str, note: str, actor: str, summary: dict[str, int]) -> int:
        async with conn.transaction():
            # lock the newest version row so two admins saving at once get consecutive versions (the primary key
            # catches the rest)
            cur = await conn.execute(
                "select version from lcp.policies where tenant_id = %s order by version desc limit 1 for update",
                (tenant,),
            )
            latest = await cur.fetchone()
            version = int(latest["version"]) + 1 if latest else 1
            await conn.execute(
                "update lcp.policies set is_active = false where tenant_id = %s and is_active", (tenant,)
            )
            await conn.execute(
                "insert into lcp.policies (tenant_id, version, document, note, created_by, is_active) "
                "values (%s, %s, %s, %s, %s, true)",
                (tenant, version, text, note, actor),
            )
            await audit(
                conn, tenant, actor, "policy", "activated", {"version": version, "note": note, "dry_run": summary}
            )
        return version

    def router(request: Request, scores: list[dict[str, Any]]) -> Router:
        catalog: Catalog = request.app.state.catalog
        book = QualityBook({
            (r["model"], r["task"]): QualityScore(
                float(r["score"]), float(r["ci_low"]), float(r["ci_high"]), int(r["n"])
            )
            for r in scores
            if bool(r["simulated"]) == catalog.is_simulated(r["model"])
        })  # fmt: skip
        return Router(catalog, book, LatencyBook())

    # ------------------------------------------------------------------------------ sign-in
    @app.get("/login")
    async def login(request: Request) -> Response:
        if request.session.get("user"):
            return RedirectResponse("/", status_code=303)
        return page(request, "login.html.j2", {"title": "Sign in"})

    @app.post("/login")
    async def login_start(request: Request) -> Response:
        await form(request)
        verifier, challenge = pkce_pair()
        state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
        request.session["oidc"] = {"state": state, "nonce": nonce, "verifier": verifier}
        try:
            url = await request.app.state.oidc.authorize_url(state, nonce, challenge)
        except (httpx.HTTPError, OIDCError) as exc:
            log.warning("admin.login.idp_unreachable", error=str(exc))
            return page(
                request, "login.html.j2", {"title": "Sign in", "error": "The identity provider is not reachable."}, 502
            )
        return RedirectResponse(url, status_code=303)

    @app.get("/auth/callback")
    async def callback(request: Request) -> Response:
        pending = request.session.pop("oidc", None)
        state = request.query_params.get("state", "")
        code = request.query_params.get("code", "")
        if not pending or not code or not hmac.compare_digest(state, pending["state"]):
            return page(
                request,
                "login.html.j2",
                {"title": "Sign in", "error": "That sign-in link is not valid any more. Sign in again."},
                400,
            )
        try:
            user = await request.app.state.oidc.exchange(code, pending["verifier"], pending["nonce"])
        except (httpx.HTTPError, OIDCError) as exc:
            log.warning("admin.login.failed", error=str(exc))
            message = str(exc) if isinstance(exc, OIDCError) else "The identity provider is not reachable."
            return page(request, "login.html.j2", {"title": "Sign in", "error": f"Sign-in failed: {message}."}, 401)
        request.session.clear()
        request.session["user"] = user.as_session()
        request.session["csrf"] = secrets.token_urlsafe(24)
        async with request.app.state.pool.connection() as conn:
            await audit(conn, None, user.email, "admin_session", "signed_in", {"grants": user.as_session()["grants"]})
        return RedirectResponse("/", status_code=303)

    @app.post("/logout")
    async def logout(request: Request) -> Response:
        await form(request)
        request.session.clear()
        return RedirectResponse("/login", status_code=303)

    @app.get("/healthz")
    async def healthz() -> PlainTextResponse:
        return PlainTextResponse("ok")

    # ------------------------------------------------------------------------------ read-only screens
    @app.get("/")
    async def dashboard(request: Request) -> Response:
        _user, tenant, role = await tenant_for(request)
        window = request.query_params.get("window", "7d")
        window = window if window in q.WINDOWS else "7d"
        async with request.app.state.pool.connection() as conn:
            data = await q.dashboard(conn, tenant, window)
        return page(
            request,
            "dashboard.html.j2",
            {"title": "Overview", **await chrome(request, tenant, role), "d": data, "windows": list(q.WINDOWS)},
        )

    @app.get("/requests")
    async def requests_list(request: Request) -> Response:
        _user, tenant, role = await tenant_for(request)
        filters = {k: request.query_params.get(k, "") for k in ("route", "model", "status", "cache", "rule")}
        async with request.app.state.pool.connection() as conn:
            rows = await q.requests(conn, tenant, filters)
        return page(
            request,
            "requests.html.j2",
            {"title": "Requests", **await chrome(request, tenant, role), "rows": rows, "filters": filters},
        )

    @app.get("/requests/{request_id}")
    async def request_detail(request: Request, request_id: str) -> Response:
        _user, tenant, role = await tenant_for(request)
        try:
            async with request.app.state.pool.connection() as conn:
                row = await q.request_detail(conn, tenant, request_id)
        except Exception:
            row = {}
        if not row:
            return page(
                request,
                "message.html.j2",
                {"title": "Not found", "message": "No request with that id in this tenant."},
                404,
            )
        return page(request, "request.html.j2", {"title": "Request", **await chrome(request, tenant, role), "r": row})

    @app.get("/leaderboard")
    async def leaderboard(request: Request) -> Response:
        _user, tenant, role = await tenant_for(request)
        async with request.app.state.pool.connection() as conn:
            board = await q.leaderboard(conn)
        return page(
            request,
            "leaderboard.html.j2",
            {"title": "Model leaderboard", **await chrome(request, tenant, role), "board": board},
        )

    @app.get("/shadow")
    async def shadow(request: Request) -> Response:
        _user, tenant, role = await tenant_for(request)
        window = request.query_params.get("window", "7d")
        window = window if window in q.WINDOWS else "7d"
        async with request.app.state.pool.connection() as conn:
            rows = await q.shadow(conn, tenant, window)
        return page(
            request,
            "shadow.html.j2",
            {
                "title": "Shadow comparisons",
                **await chrome(request, tenant, role),
                "rows": rows,
                "window": window,
                "windows": list(q.WINDOWS),
            },
        )

    @app.get("/audit")
    async def audit_log(request: Request) -> Response:
        _user, tenant, role = await tenant_for(request)
        async with request.app.state.pool.connection() as conn:
            events = await q.audit_events(conn, tenant)
        return page(
            request,
            "audit.html.j2",
            {
                "title": "Audit log",
                **await chrome(request, tenant, role),
                "events": events,
                "verified": request.session.pop("verified", None),
            },
        )

    @app.post("/audit/verify")
    async def audit_verify(request: Request) -> Response:
        # the chain spans every tenant: admins only, and the page shows the verdict, not the global event count
        _user, tenant, _role = await tenant_for(request, Role.admin)
        await form(request, tenant)
        result = await asyncio.to_thread(verify_chain, settings.database_url)
        request.session["verified"] = {
            "ok": result.ok, "problem": result.message,
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
        }  # fmt: skip
        return RedirectResponse("/audit", status_code=303)

    # ------------------------------------------------------------------------------ review queue
    @app.get("/review")
    async def review(request: Request) -> Response:
        _user, tenant, role = await tenant_for(request)
        status = request.query_params.get("status", "open")
        status = status if status in ("open", "approved", "dismissed") else "open"
        async with request.app.state.pool.connection() as conn:
            rows = await q.review_queue(conn, tenant, status)
        return page(
            request,
            "review.html.j2",
            {"title": "Review queue", **await chrome(request, tenant, role), "rows": rows, "status": status},
        )

    @app.post("/review/{item_id}")
    async def review_decide(request: Request, item_id: int) -> Response:
        user, tenant, _role = await tenant_for(request, Role.admin)
        data = await form(request, tenant)
        decision = data.get("decision")
        if decision not in ("approved", "dismissed"):
            raise Forbidden("Unknown decision.")
        async with request.app.state.pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
                "update lcp.review_queue set status = %s, decided_by = %s, decided_at = now(), note = %s "
                "where id = %s and tenant_id = %s and status = 'open' returning request_id",
                (decision, user.email, data.get("note", "")[:500], item_id, tenant),
            )
            row = await cur.fetchone()
            if row:
                await audit(
                    conn,
                    tenant,
                    user.email,
                    "review",
                    decision,
                    {"item": item_id, "request_id": str(row["request_id"])},
                )
        flash(request, f"Review item {decision}." if row else "That item was already decided.", "ok" if row else "warn")
        return RedirectResponse("/review", status_code=303)

    # ------------------------------------------------------------------------------ API keys
    @app.get("/keys")
    async def keys(request: Request) -> Response:
        _user, tenant, role = await tenant_for(request)
        return await keys_page(request, tenant, role)

    async def keys_page(request: Request, tenant: str, role: Role, created: dict[str, str] | None = None) -> Response:
        async with request.app.state.pool.connection() as conn:
            rows = await q.keys(conn, tenant)
            teams = await q.teams(conn, tenant)
            policies = await q.policies(conn, tenant)
        routes: list[str] = []
        active = next((p for p in policies if p["is_active"]), None)
        if active:
            routes = sorted(parse_policy(active["document"]).routes)
        return page(
            request,
            "keys.html.j2",
            {
                "title": "API keys",
                **await chrome(request, tenant, role),
                "rows": rows,
                "teams": teams,
                "routes": routes,
                "created": created,
            },
        )

    @app.post("/keys")
    async def key_create(request: Request) -> Response:
        user, tenant, role = await tenant_for(request, Role.admin)
        data = await form(request, tenant)
        name = data.get("name", "").strip()[:80]
        if not name:
            flash(request, "Give the key a name so you can recognise it later.", "warn")
            return RedirectResponse("/keys", status_code=303)
        routes = [r for r in (await request.form()).getlist("routes") if isinstance(r, str)] or None
        rpm = int(data["rpm"]) if data.get("rpm", "").isdigit() and int(data["rpm"]) > 0 else None
        team = data.get("team") or None
        key_id, full, secret = new_key()
        async with request.app.state.pool.connection() as conn, conn.transaction():
            if (
                team
                and not await (
                    await conn.execute("select 1 from lcp.teams where id = %s and tenant_id = %s", (team, tenant))
                ).fetchone()
            ):
                raise Forbidden("That team is not in this tenant.")
            await conn.execute(
                "insert into lcp.api_keys (id, tenant_id, team_id, name, secret_hash, routes, rpm, created_by) "
                "values (%s, %s, %s, %s, %s, %s, %s, %s)",
                (key_id, tenant, team, name, hash_secret(request.app.state.pepper, secret), routes, rpm, user.email),
            )
            await audit(
                conn,
                tenant,
                user.email,
                "api_key",
                "created",
                {"key": key_id, "name": name, "routes": routes, "team": team, "rpm": rpm},
            )
        # shown once, in this response: the session cookie is signed, not encrypted, so the key never goes there
        return await keys_page(request, tenant, role, {"id": key_id, "name": name, "key": full})

    @app.post("/keys/{key_id}/revoke")
    async def key_revoke(request: Request, key_id: str) -> Response:
        user, tenant, _role = await tenant_for(request, Role.admin)
        await form(request, tenant)
        async with request.app.state.pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
                "update lcp.api_keys set revoked_at = now(), revoked_by = %s where id = %s and tenant_id = %s "
                "and revoked_at is null returning id",
                (user.email, key_id, tenant),
            )
            done = await cur.fetchone()
            if done:
                await audit(conn, tenant, user.email, "api_key", "revoked", {"key": key_id})
        flash(
            request,
            f"Key {key_id} revoked. Gateways stop accepting it within 10 seconds."
            if done
            else "That key was already revoked.",
            "ok" if done else "warn",
        )
        return RedirectResponse("/keys", status_code=303)

    # ------------------------------------------------------------------------------ policies
    async def policy_page(
        request: Request, tenant: str, role: Role, draft: dict[str, Any] | None = None, status: int = 200
    ) -> Response:
        # A checked draft is rendered in the POST's own response: the document and its dry-run do not fit in the
        # 4 KB session cookie, which browsers drop silently when it is larger.
        async with request.app.state.pool.connection() as conn:
            versions = await q.policies(conn, tenant)
        active = next((p for p in versions if p["is_active"]), None)
        return page(request, "policy.html.j2", {
            "title": "Policy", **await chrome(request, tenant, role), "versions": versions, "active": active,
            "draft": draft or {"text": active["document"] if active else "", "note": ""},
        }, status)  # fmt: skip

    @app.get("/policy")
    async def policy(request: Request) -> Response:
        _user, tenant, role = await tenant_for(request)
        return await policy_page(request, tenant, role)

    @app.post("/policy")
    async def policy_submit(request: Request) -> Response:
        user, tenant, role = await tenant_for(request, Role.admin)
        data = await form(request, tenant)
        text, note, intent = data.get("document", ""), data.get("note", "").strip()[:200], data.get("intent", "check")
        catalog: Catalog = request.app.state.catalog
        draft: dict[str, Any] = {"text": text, "note": note}
        try:
            candidate = parse_policy(text, catalog)
        except PolicyError as exc:
            draft["problems"] = exc.problems
            return await policy_page(request, tenant, role, draft, 422)
        async with request.app.state.pool.connection() as conn:
            versions = await q.policies(conn, tenant)
            active = next((p for p in versions if p["is_active"]), None)
            current = parse_policy(active["document"]) if active else candidate
            rows = await q.recent_signals(conn, tenant)
            board = await q.leaderboard(conn)
            result = dry_run(rows, current, candidate, router(request, board["rows"]))
            draft["dry_run"] = views.dry_run_view(result)
            if intent == "save":
                if not note:
                    draft["problems"] = ["Describe the change in the note; it goes into the audit log."]
                else:
                    summary = {
                        "requests": result.requests, "model_changes": result.changed,
                        "newly_blocked": result.newly_blocked, "no_longer_blocked": result.no_longer_blocked,
                    }  # fmt: skip
                    version = await activate_new(conn, tenant, text, note, user.email, summary)
                    flash(request, f"Version {version} is active. Gateways pick it up within 5 seconds.")
                    return RedirectResponse("/policy", status_code=303)
        return await policy_page(request, tenant, role, draft, 422 if draft.get("problems") else 200)

    @app.post("/policy/{version}/activate")
    async def policy_activate(request: Request, version: int) -> Response:
        user, tenant, _role = await tenant_for(request, Role.admin)
        await form(request, tenant)
        async with request.app.state.pool.connection() as conn, conn.transaction():
            row = await (
                await conn.execute(
                    "select document from lcp.policies where tenant_id = %s and version = %s", (tenant, version)
                )
            ).fetchone()
            if row is None:
                raise Forbidden("No such policy version.")
            try:
                parse_policy(row["document"], request.app.state.catalog)  # still valid against today's catalog
            except PolicyError as exc:
                flash(request, f"Version {version} no longer validates: {'; '.join(exc.problems)}", "bad")
                return RedirectResponse("/policy", status_code=303)
            await conn.execute(
                "update lcp.policies set is_active = false where tenant_id = %s and is_active", (tenant,)
            )
            await conn.execute(
                "update lcp.policies set is_active = true where tenant_id = %s and version = %s", (tenant, version)
            )
            await audit(conn, tenant, user.email, "policy", "rolled_back", {"version": version})
        flash(request, f"Version {version} is active again.")
        return RedirectResponse("/policy", status_code=303)

    # ------------------------------------------------------------------------------ budgets and cache
    @app.get("/budgets")
    async def budgets(request: Request) -> Response:
        _user, tenant, role = await tenant_for(request)
        async with request.app.state.pool.connection() as conn:
            rows = await q.budgets(conn, tenant)
        return page(
            request, "budgets.html.j2", {"title": "Budgets", **await chrome(request, tenant, role), "rows": rows}
        )

    @app.post("/budgets/{budget_id}")
    async def budget_update(request: Request, budget_id: int) -> Response:
        user, tenant, _role = await tenant_for(request, Role.owner)
        data = await form(request, tenant)
        try:
            soft = Decimal(data["soft"]) if data.get("soft") else None
            hard = Decimal(data["hard"]) if data.get("hard") else None
        except InvalidOperation:
            flash(request, "Limits must be numbers.", "warn")
            return RedirectResponse("/budgets", status_code=303)
        if (
            (soft is None and hard is None)
            or any(v is not None and v <= 0 for v in (soft, hard))
            or (soft and hard and soft > hard)
        ):
            flash(request, "Set at least one limit above zero, with the soft limit at or below the hard limit.", "warn")
            return RedirectResponse("/budgets", status_code=303)
        async with request.app.state.pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
                "update lcp.budgets set soft_limit = %s, hard_limit = %s where id = %s and tenant_id = %s returning id",
                (soft, hard, budget_id, tenant),
            )
            if await cur.fetchone():
                await audit(
                    conn,
                    tenant,
                    user.email,
                    "budget",
                    "changed",
                    {"budget": budget_id, "soft": str(soft), "hard": str(hard)},
                )
        flash(request, "Budget saved. Gateways use the new limits within 10 seconds.")
        return RedirectResponse("/budgets", status_code=303)

    @app.post("/cache/purge")
    async def cache_purge(request: Request) -> Response:
        user, tenant, _role = await tenant_for(request, Role.owner)
        await form(request, tenant)
        async with request.app.state.pool.connection() as conn, conn.transaction():
            cur = await conn.execute("delete from lcp.cache_entries where tenant_id = %s", (tenant,))
            await audit(conn, tenant, user.email, "cache", "purged", {"entries": cur.rowcount})
        flash(request, f"Removed {cur.rowcount} cached answers.")
        return RedirectResponse("/budgets", status_code=303)

    return app
