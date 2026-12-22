# Security

This project is a reference implementation of an LLM gateway and control plane. It ships with demo secrets in `.env.example`, a local stand-in identity provider, simulated providers and deliberately poisoned synthetic documents. Run it on localhost; do not expose it to a network as it is.

## Reporting a vulnerability

Please open a private security advisory on the GitHub repository (Security → Report a vulnerability) instead of a public issue.

## Threat model

The STRIDE analysis with mitigations and residual risks, including cache poisoning, key leakage, budget exhaustion, tenant isolation and injection via cached content, is in [THREAT-MODEL.md](THREAT-MODEL.md). The tests that check the controls are listed in the README.

## Hardening in this repository

- **API keys:** 256-bit random secrets shown once; stored as HMAC-SHA256 with a pepper that lives in the keys volume (or `KEY_PEPPER`), never in the database; constant-time comparison; per-key route scopes, rate limits and budgets; revocation in the admin UI.
- **Secrets:** only in `.env` (git-ignored; `.env.example` holds placeholders) and generated files in volumes with mode 0600; gitleaks in pre-commit and CI; logs drop values under sensitive keys and credentials in URLs; the Gemini key travels in a header, never in a URL.
- **Data minimisation:** the request log stores no prompt or answer text; personal data is masked before any provider call; answers to requests with personal data, secrets or tool calls are never cached.
- **Database:** one role per service. `lcp_gateway` reads only the key columns it needs, writes logs and cache entries, changes budget usage only through two `security definer` functions that read the hard limits themselves (it can read but not write the usage tables), and cannot change keys, policies or budgets. `lcp_admin` manages tenants, keys, policies and budgets and cannot write request logs. Neither can update or delete audit rows; the hash chain is computed by a `security definer` trigger. Migrations run as a separate owner role.
- **Admin UI:** OIDC authorization code with PKCE, `state` and `nonce`; ID tokens verified against the IdP's JWKS (issuer, audience, expiry); signed HTTP-only session cookie (SameSite=Lax, Secure over HTTPS, 8 hours); a CSRF token on every form; roles checked server-side for every action; strict Content-Security-Policy, `X-Frame-Options: DENY`, `nosniff`, `Referrer-Policy: same-origin`; templates auto-escape.
- **Gateway:** failed authentications limited per client address before any key lookup (30 a minute; the key-record cache is bounded), body size limit, per-key and per-tenant rate limits, per-key concurrency, per-request deadlines, `/metrics` behind a bearer token, provider responses treated as untrusted input.
- **Containers:** non-root users, read-only root filesystems, all capabilities dropped, `no-new-privileges`; the database and the simulator on internal networks; published ports bound to 127.0.0.1; third-party images pinned by digest.
- **Supply chain:** dependencies locked (`uv.lock`), `pip-audit` on the locked runtime set in CI, GitHub Actions pinned by commit SHA with minimal `permissions`.

## Known gaps

- **Demo configuration.** Everything runs over plain HTTP. The bundled IdP is a local stand-in with generated passwords; production should use the organisation's IdP, TLS on every hop and secrets from a secret manager.
- **Detection is heuristic.** Personal-data detection covers structured identifiers only (not names or addresses); injection detection uses patterns after normalisation and misses novel or obfuscated attacks. Both are one layer of defence, not a guarantee.
- **Tenant isolation is enforced in application queries**, not by PostgreSQL row-level security.
- **Sessions are signed cookies**: signing out clears the cookie but cannot revoke a copy before it expires, and the roles in it are those granted at sign-in, so removing someone's group at the IdP takes effect at their next sign-in (at most 8 hours). Rotate `ADMIN_SESSION_SECRET` (or delete the generated one) to end every session. Nothing secret is put in the cookie: new API keys are shown in the response that creates them.
- **Rate limits and circuit breakers are per replica** and reset on restart. The failed-authentication limit is per client address, which behind a proxy is the proxy's: limit there too, or one attacker can briefly lock out everyone behind the same address.
- **The audit chain** detects edits by the services' roles, not by the database owner rewriting the whole chain; the head hash is not anchored outside the database.
- **Ignored advisory:** GHSA-rr9w-vmjp-9cg9 (CVE-2026-137940, Pillow ≤ 13.0.0, no fixed release yet) is skipped in `pip-audit`. Pillow arrives only through WeasyPrint; the flaw needs `ImageMath` integer division on a crafted 32-bit TIFF, and neither this code nor WeasyPrint calls `ImageMath`; the report embeds only its own inline SVG and fonts. Remove the ignore when a fixed Pillow ships.
- **The capture image** (Playwright, for README media) is pinned by digest but not covered by `pip-audit`; it is never part of the default stack.
