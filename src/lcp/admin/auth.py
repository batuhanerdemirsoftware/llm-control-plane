"""Single sign-on for the admin UI (OpenID Connect, authorization code flow with PKCE) and role checks.

Roles come from the ID token's `groups` claim, one group per tenant grant: `lcp:<tenant>:<role>`, where role is
owner, admin or viewer and tenant `*` means every tenant. A person without a grant cannot sign in.

    viewer  dashboards, requests, leaderboard, shadow results, audit log, budgets, policies (read only)
    admin   + create and revoke API keys, edit and activate policies, decide review items
    owner   + change budgets, purge a tenant's cache
"""

from __future__ import annotations

import base64
import hashlib
import secrets
import time
from dataclasses import dataclass
from enum import IntEnum
from typing import Any
from urllib.parse import urlencode

import httpx
import jwt


class Role(IntEnum):
    """Ordered: each role can do what the ones below it can."""

    viewer = 1
    admin = 2
    owner = 3


@dataclass(frozen=True)
class Principal:
    """The signed-in person."""

    email: str
    name: str
    grants: dict[str, Role]  # tenant (or "*") -> role

    def role(self, tenant: str) -> Role | None:
        """The person's role in `tenant`, if any."""
        specific = self.grants.get(tenant)
        wildcard = self.grants.get("*")
        roles = [r for r in (specific, wildcard) if r is not None]
        return max(roles) if roles else None

    def tenants(self, known: list[str]) -> list[str]:
        """The tenants this person may see, of those that exist."""
        return [t for t in known if self.role(t) is not None]

    def as_session(self) -> dict[str, Any]:
        """For the session cookie."""
        return {"email": self.email, "name": self.name, "grants": {t: r.name for t, r in self.grants.items()}}

    @classmethod
    def from_session(cls, data: dict[str, Any]) -> Principal:
        """Back from the session cookie."""
        return cls(data["email"], data["name"], {t: Role[r] for t, r in data["grants"].items()})


def grants_from_groups(groups: list[str]) -> dict[str, Role]:
    """`lcp:<tenant>:<role>` groups to grants; anything else is ignored."""
    grants: dict[str, Role] = {}
    for group in groups:
        parts = group.split(":")
        if len(parts) != 3 or parts[0] != "lcp" or parts[2] not in Role.__members__:
            continue
        tenant, role = parts[1], Role[parts[2]]
        if tenant != "*" and not tenant.replace("-", "").isalnum():
            continue
        grants[tenant] = max(role, grants.get(tenant, role))
    return grants


def pkce_pair() -> tuple[str, str]:
    """(verifier, S256 challenge)."""
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


class OIDCError(Exception):
    """Sign-in failed; the message is safe to show."""


class OIDCClient:
    """The admin UI as a confidential OIDC client.

    `issuer` is the URL browsers use (and the `iss` in tokens); `internal_url` is how this service reaches the
    provider from inside the network. Endpoints under the issuer are rewritten to the internal URL for
    server-to-server calls, which keeps the issuer check strict.
    """

    def __init__(
        self,
        issuer: str,
        internal_url: str,
        client_id: str,
        client_secret: str,
        redirect_uri: str,
        http: httpx.AsyncClient,
    ) -> None:
        self.issuer = issuer.rstrip("/")
        self.internal = (internal_url or issuer).rstrip("/")
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri
        self.http = http
        self._config: dict[str, Any] | None = None
        self._jwks: dict[str, Any] = {}
        self._jwks_at = 0.0

    def _internal(self, url: str) -> str:
        return self.internal + url[len(self.issuer) :] if url.startswith(self.issuer) else url

    async def config(self) -> dict[str, Any]:
        """The provider's discovery document (cached)."""
        if self._config is None:
            response = await self.http.get(f"{self.internal}/.well-known/openid-configuration", timeout=5)
            response.raise_for_status()
            config: dict[str, Any] = response.json()
            if config.get("issuer", "").rstrip("/") != self.issuer:
                raise OIDCError("the identity provider's issuer does not match the configuration")
            self._config = config
        return self._config

    async def authorize_url(self, state: str, nonce: str, challenge: str) -> str:
        """Where to send the browser."""
        config = await self.config()
        query = urlencode({
            "response_type": "code", "client_id": self.client_id, "redirect_uri": self.redirect_uri,
            "scope": "openid email profile groups", "state": state, "nonce": nonce,
            "code_challenge": challenge, "code_challenge_method": "S256",
        })  # fmt: skip
        return f"{config['authorization_endpoint']}?{query}"

    async def _key(self, kid: str) -> Any:
        now = time.monotonic()
        if kid not in self._jwks and now - self._jwks_at > 10:
            config = await self.config()
            response = await self.http.get(self._internal(config["jwks_uri"]), timeout=5)
            response.raise_for_status()
            self._jwks = {k["kid"]: k for k in response.json()["keys"]}
            self._jwks_at = now
        if kid not in self._jwks:
            raise OIDCError("the ID token was signed with an unknown key")
        return jwt.PyJWK(self._jwks[kid]).key

    async def exchange(self, code: str, verifier: str, nonce: str) -> Principal:
        """Trade the code for an ID token, verify it, and return the person."""
        config = await self.config()
        response = await self.http.post(
            self._internal(config["token_endpoint"]),
            data={
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": self.redirect_uri,
                "code_verifier": verifier,
            },
            auth=(self.client_id, self.client_secret),
            timeout=10,
        )
        if response.status_code != 200:
            raise OIDCError("the identity provider did not accept the sign-in code")
        id_token = response.json().get("id_token", "")
        try:
            header = jwt.get_unverified_header(id_token)
            claims: dict[str, Any] = jwt.decode(
                id_token,
                key=await self._key(str(header.get("kid"))),
                algorithms=["RS256"],
                audience=self.client_id,
                issuer=self.issuer,
                leeway=5,
                options={"require": ["exp", "iat", "iss", "aud", "sub", "nonce"]},
            )
        except jwt.PyJWTError as exc:
            raise OIDCError("the ID token is not valid") from exc
        if not secrets.compare_digest(str(claims["nonce"]), nonce):
            raise OIDCError("the ID token does not belong to this sign-in")
        grants = grants_from_groups([str(g) for g in claims.get("groups", [])])
        if not grants:
            raise OIDCError("this account has no access to the control plane")
        return Principal(str(claims.get("email", claims["sub"])), str(claims.get("name", "")), grants)
