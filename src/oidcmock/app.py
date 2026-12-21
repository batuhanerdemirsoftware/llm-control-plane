"""A small OpenID Connect provider for local use: the admin UI's single sign-on without an outside service.

It implements what a real IdP (Okta, Entra ID, Keycloak, Google) offers the admin UI, so switching is a matter
of configuration: discovery, JWKS, the authorization code flow with PKCE (S256 only), RS256-signed ID tokens
with a nonce, and a `groups` claim the admin UI maps to roles. It is not a general IdP: one confidential client,
users from a YAML file, passwords generated on first start into the keys volume.

Protections it does keep: exact redirect URI match, single-use codes that expire after 60 seconds and are bound
to the client, the redirect URI and the PKCE challenge, constant-time secret comparison, a login form with a
CSRF token, and a delay plus a per-user lockout after repeated wrong passwords.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import jwt
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

CODE_TTL_S = 60
TOKEN_TTL_S = 600
MAX_FAILURES = 5
LOCKOUT_S = 300


@dataclass(frozen=True)
class User:
    """A person who can sign in."""

    email: str
    name: str
    groups: tuple[str, ...]
    password_hash: bytes
    salt: bytes


@dataclass
class Code:
    """An issued authorization code."""

    user: User
    client_id: str
    redirect_uri: str
    challenge: str
    nonce: str
    expires: float


@dataclass
class IdP:
    """Configuration and state."""

    issuer: str
    client_id: str
    client_secret: str
    redirect_uris: tuple[str, ...]
    users: dict[str, User]
    key: rsa.RSAPrivateKey
    kid: str
    codes: dict[str, Code] = field(default_factory=dict)
    failures: dict[str, list[float]] = field(default_factory=dict)
    form_tokens: dict[str, float] = field(default_factory=dict)


def hash_password(password: str, salt: bytes) -> bytes:
    """Scrypt (n=2^14, r=8, p=1)."""
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)


def load_or_create_key(path: Path) -> rsa.RSAPrivateKey:
    """The signing key, generated (RSA 2048) on first start and kept with mode 0600."""
    if path.exists():
        key = serialization.load_pem_private_key(path.read_bytes(), password=None)
        if not isinstance(key, rsa.RSAPrivateKey):
            raise ValueError(f"{path} is not an RSA key")
        return key
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    path.chmod(0o600)
    return key


def load_users(users_path: Path, passwords_path: Path) -> dict[str, User]:
    """Users from YAML; each one's password is generated on first start into `passwords_path` (0600)."""
    spec = yaml.safe_load(users_path.read_text())["users"]
    passwords: dict[str, str] = json.loads(passwords_path.read_text()) if passwords_path.exists() else {}
    changed = False
    users = {}
    for entry in spec:
        email = entry["email"].lower()
        if email not in passwords:
            passwords[email] = secrets.token_urlsafe(12)
            changed = True
        salt = secrets.token_bytes(16)
        users[email] = User(email, entry["name"], tuple(entry["groups"]), hash_password(passwords[email], salt), salt)
    if changed:
        passwords_path.parent.mkdir(parents=True, exist_ok=True)
        passwords_path.write_text(json.dumps(passwords, indent=2))
        passwords_path.chmod(0o600)
    return users


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def jwk(key: rsa.RSAPrivateKey, kid: str) -> dict[str, str]:
    """The public half as a JWK."""
    numbers = key.public_key().public_numbers()
    return {
        "kty": "RSA",
        "use": "sig",
        "alg": "RS256",
        "kid": kid,
        "n": _b64(numbers.n.to_bytes((numbers.n.bit_length() + 7) // 8, "big")),
        "e": _b64(numbers.e.to_bytes((numbers.e.bit_length() + 7) // 8, "big")),
    }


def _page(title: str, body: str, status: int = 200, form_targets: str = "") -> HTMLResponse:
    css = (
        "body{font-family:system-ui,sans-serif;background:#F5F6F3;color:#1B2130;display:grid;place-items:center;"
        "min-height:100vh;margin:0}main{width:340px}h1{font-size:20px;margin:0 0 4px}p{color:#5B6372;font-size:14px}"
        "label{display:block;font-size:13px;margin:12px 0 4px}input,select{width:100%;padding:8px;font-size:15px;"
        "border:1px solid #B9BEC8;border-radius:4px;box-sizing:border-box;background:#fff}button{margin-top:16px;"
        "width:100%;padding:10px;background:#2A46C8;color:#fff;border:0;border-radius:4px;font-size:15px}"
        ".err{color:#B8245F}button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid #2A46C8;"
        "outline-offset:2px}"
    )
    doc = (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
        f"content='width=device-width'><title>{html.escape(title)}</title><style>{css}</style></head>"
        f"<body><main>{body}</main></body></html>"
    )
    return HTMLResponse(
        doc,
        status,
        headers={
            "content-security-policy": (
                f"default-src 'none'; style-src 'unsafe-inline'; form-action 'self' {form_targets}; "
                "frame-ancestors 'none'"
            ),
            "x-frame-options": "DENY",
            "referrer-policy": "no-referrer",
            "cache-control": "no-store",
        },
    )


def create_app(idp: IdP) -> FastAPI:
    """The provider's HTTP API."""
    app = FastAPI(title="Local OIDC provider (development)", docs_url=None, redoc_url=None, openapi_url=None)

    def login_form(params: dict[str, str], error: str = "", status: int = 200) -> HTMLResponse:
        token = secrets.token_urlsafe(16)
        now = time.time()
        idp.form_tokens = {t: exp for t, exp in idp.form_tokens.items() if exp > now}
        idp.form_tokens[token] = now + 600
        hidden = "".join(
            f"<input type='hidden' name='{k}' value='{html.escape(v, quote=True)}'>" for k, v in params.items()
        )
        options = "".join(f"<option>{html.escape(u)}</option>" for u in sorted(idp.users))
        message = f"<p class='err' role='alert'>{html.escape(error)}</p>" if error else ""
        body = (
            "<h1>Sign in to LLM Control Plane</h1><p>Local identity provider for development. Passwords are in "
            "<code>/idp/oidc-users.json</code>.</p>"
            f"{message}<form method='post' action='/authorize'>{hidden}<input type='hidden' name='form_token' "
            f"value='{token}'><label for='email'>Account</label><select id='email' name='email'>{options}</select>"
            "<label for='password'>Password</label><input id='password' name='password' type='password' "
            "autocomplete='current-password' required><button type='submit'>Sign in</button></form>"
        )
        # form-action also governs where the form's response may redirect: the client's registered callbacks
        targets = " ".join(sorted({u.split("/", 3)[0] + "//" + u.split("/", 3)[2] for u in idp.redirect_uris}))
        return _page("Sign in", body, status, targets)

    def check_params(params: dict[str, str]) -> str | None:
        if params.get("response_type") != "code":
            return "response_type must be code"
        if params.get("client_id") != idp.client_id:
            return "unknown client"
        if params.get("redirect_uri") not in idp.redirect_uris:
            return "redirect_uri is not registered for this client"
        if params.get("code_challenge_method") != "S256" or len(params.get("code_challenge", "")) < 43:
            return "PKCE with S256 is required"
        if "openid" not in params.get("scope", "").split():
            return "scope must include openid"
        return None

    @app.get("/.well-known/openid-configuration")
    async def discovery() -> dict[str, Any]:
        return {
            "issuer": idp.issuer,
            "authorization_endpoint": f"{idp.issuer}/authorize",
            "token_endpoint": f"{idp.issuer}/token",
            "jwks_uri": f"{idp.issuer}/jwks",
            "response_types_supported": ["code"],
            "grant_types_supported": ["authorization_code"],
            "subject_types_supported": ["public"],
            "id_token_signing_alg_values_supported": ["RS256"],
            "code_challenge_methods_supported": ["S256"],
            "token_endpoint_auth_methods_supported": ["client_secret_post", "client_secret_basic"],
            "scopes_supported": ["openid", "email", "profile", "groups"],
            "claims_supported": ["sub", "email", "name", "groups", "nonce"],
        }

    @app.get("/jwks")
    async def jwks() -> dict[str, Any]:
        return {"keys": [jwk(idp.key, idp.kid)]}

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    keys = (
        "response_type",
        "client_id",
        "redirect_uri",
        "scope",
        "state",
        "nonce",
        "code_challenge",
        "code_challenge_method",
    )

    @app.get("/authorize")
    async def authorize(request: Request) -> Response:
        params = {k: request.query_params.get(k, "") for k in keys}
        problem = check_params(params)
        if problem:  # never redirect to an unverified redirect_uri
            return _page(
                "Sign-in request refused", f"<h1>Sign-in request refused</h1><p>{html.escape(problem)}</p>", 400
            )
        return login_form(params)

    @app.post("/authorize")
    async def authorize_post(request: Request) -> Response:
        form = await request.form()
        params = {k: str(form.get(k, "")) for k in keys}
        problem = check_params(params)
        if problem:
            return _page(
                "Sign-in request refused", f"<h1>Sign-in request refused</h1><p>{html.escape(problem)}</p>", 400
            )
        token = str(form.get("form_token", ""))
        if idp.form_tokens.pop(token, 0) < time.time():
            return login_form(params, "The sign-in form expired. Sign in again.", 400)
        email = str(form.get("email", "")).lower()
        password = str(form.get("password", ""))
        now = time.time()
        recent = [t for t in idp.failures.get(email, []) if now - t < LOCKOUT_S]
        if len(recent) >= MAX_FAILURES:
            return login_form(params, "Too many wrong passwords for this account. Try again in 5 minutes.", 429)
        user = idp.users.get(email)
        if user is None or not hmac.compare_digest(hash_password(password, user.salt), user.password_hash):
            idp.failures[email] = [*recent, now]
            return login_form(params, "Wrong account or password.", 401)
        idp.failures.pop(email, None)
        code = secrets.token_urlsafe(32)
        idp.codes = {c: v for c, v in idp.codes.items() if v.expires > now}
        idp.codes[code] = Code(
            user,
            params["client_id"],
            params["redirect_uri"],
            params["code_challenge"],
            params["nonce"],
            now + CODE_TTL_S,
        )
        query = urlencode({"code": code, "state": params["state"]})
        return RedirectResponse(f"{params['redirect_uri']}?{query}", status_code=303)

    def token_error(error: str, description: str, status: int = 400) -> JSONResponse:
        return JSONResponse(
            {"error": error, "error_description": description}, status, headers={"cache-control": "no-store"}
        )

    @app.post("/token")
    async def token(
        request: Request,
        grant_type: str = Form(""),
        code: str = Form(""),
        redirect_uri: str = Form(""),
        code_verifier: str = Form(""),
        client_id: str = Form(""),
        client_secret: str = Form(""),
    ) -> JSONResponse:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("basic "):
            try:
                client_id, _, client_secret = base64.b64decode(auth[6:]).decode().partition(":")
            except ValueError:
                return token_error("invalid_client", "malformed basic credentials", 401)
        if client_id != idp.client_id or not hmac.compare_digest(client_secret.encode(), idp.client_secret.encode()):
            return token_error("invalid_client", "client authentication failed", 401)
        if grant_type != "authorization_code":
            return token_error("unsupported_grant_type", "only authorization_code is supported")
        issued = idp.codes.pop(code, None)  # single use, even when the checks below fail
        if issued is None or issued.expires < time.time():
            return token_error("invalid_grant", "unknown, used or expired code")
        if issued.client_id != client_id or issued.redirect_uri != redirect_uri:
            return token_error("invalid_grant", "code was issued to another client or redirect_uri")
        challenge = _b64(hashlib.sha256(code_verifier.encode()).digest())
        if not hmac.compare_digest(challenge, issued.challenge):
            return token_error("invalid_grant", "PKCE verification failed")
        now = int(time.time())
        user = issued.user
        claims = {
            "iss": idp.issuer, "sub": hashlib.sha256(user.email.encode()).hexdigest()[:24], "aud": client_id,
            "iat": now, "exp": now + TOKEN_TTL_S, "nonce": issued.nonce, "email": user.email,
            "email_verified": True, "name": user.name, "groups": list(user.groups),
        }  # fmt: skip
        id_token = jwt.encode(claims, idp.key, algorithm="RS256", headers={"kid": idp.kid})
        access = secrets.token_urlsafe(32)
        return JSONResponse(
            {"access_token": access, "token_type": "Bearer", "expires_in": TOKEN_TTL_S, "id_token": id_token},
            headers={"cache-control": "no-store", "pragma": "no-cache"},
        )

    return app


def build(issuer: str, users_path: Path, keys_dir: Path, redirect_uris: tuple[str, ...]) -> IdP:
    """Load or create the key, the client secret and the users' passwords."""
    key = load_or_create_key(keys_dir / "oidc-signing.pem")
    secret_path = keys_dir / "oidc-client-secret"
    if not secret_path.exists():
        secret_path.write_text(secrets.token_urlsafe(32))
        secret_path.chmod(0o600)
    public = key.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return IdP(
        issuer=issuer.rstrip("/"),
        client_id="lcp-admin",
        client_secret=secret_path.read_text().strip(),
        redirect_uris=redirect_uris,
        users=load_users(users_path, keys_dir / "oidc-users.json"),
        key=key,
        kid=hashlib.sha256(public).hexdigest()[:16],
    )
