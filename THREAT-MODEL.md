# Threat model

STRIDE over the gateway, the cache, the budgets, the admin UI and the data. Assets: provider keys and money (spend), tenants' prompts and answers, personal data inside them, system prompts, API keys, policies and the audit trail. Trust boundaries: application → gateway (API key), gateway → provider (provider key, untrusted responses), operator → admin UI (OIDC session), services → database (one role each).

Attackers considered: an application user typing into a tenant's app (prompt injection, data extraction), a tenant's own compromised or leaked API key, a second tenant trying to read the first one's data, content an attacker planted in documents an app retrieves, a malicious or broken provider response, an admin-UI user exceeding their role, and an outsider on the network.

## Spoofing

| Threat | Mitigation | Residual risk |
|---|---|---|
| Using a guessed or stolen API key | 256-bit random secrets; only an HMAC-SHA256 hash with a pepper kept outside the database is stored; constant-time comparison; keys can be scoped to routes, revoked (effective within 10 s) and rate limited; failed authentications are limited per client address before any lookup, and the key-record cache is bounded, so guessing ids costs neither queries nor memory | a leaked key works until revoked; there is no IP or mTLS binding |
| **Key leakage** from the database, logs or the UI | full keys are shown once, in the response that creates them, and never stored, logged or put in the session cookie; a database dump without the pepper does not allow offline checking of guesses; logs carry the key id only | the admin role can read secret hashes; anyone with both the database and the keys volume can test guesses offline (still infeasible at 256 bits) |
| Forged admin sign-in | OIDC authorization code with PKCE (S256), state and nonce; ID token signature (RS256, JWKS), issuer, audience and expiry checked; single-use 60-second codes bound to client, redirect URI and challenge; lockout after 5 wrong passwords in 5 minutes | the bundled IdP is a local stand-in; a real deployment points the admin UI at the organisation's IdP |
| Session theft | signed, HTTP-only, SameSite=Lax cookies (Secure when the public URL is HTTPS), 8-hour lifetime; strict CSP | no server-side session revocation before expiry; roles in a session are those at sign-in, for up to 8 hours |

## Tampering

| Threat | Mitigation | Residual risk |
|---|---|---|
| **Cache poisoning**: getting a crafted answer stored and served to other users | only answers that passed every output guardrail are stored; requests with personal data, secrets, injection signals, other findings, tools or a high temperature are never cached or looked up; the cache key includes tenant (and key, for key-scoped routes), route, policy version, system prompt and parameters, so a policy change starts a fresh cache; semantic hits only for single-turn requests above a per-route threshold and with the same set of content words (a lexical embedding scores "approve"/"deny" or 10,000/90,000 above any useful threshold; tests cover both); RAG routes can use exact matching only; owners can purge a tenant's cache | an attacker who controls a tenant's ordinary-looking question can still decide what the cached answer to that exact question is; the TTL limits the window |
| **Injection via cached content**: a poisoned retrieved document's influence reaching later users through the cache | answers whose sources carried injection signals are refused (the request has findings, so nothing is cached); answers with links outside the allow-list are redacted before caching; the handbook route caches exactly, so another request's sources are never replayed | an injection that evades the heuristics and produces a clean-looking answer is cached for the TTL |
| Policy tampering | policies are written only through the admin UI by owners and admins of that tenant, validated, versioned, require a note, and every activation and rollback is an audit event; the gateway role cannot write policies | an admin of a tenant can weaken that tenant's guardrails (by design; it is audited) |
| Audit-log tampering | append-only for both roles; a `security definer` trigger computes the hash chain; verification in the UI and `lcp verify-log` | the database owner can rewrite the whole chain; anchoring the head hash outside the database (not implemented) would detect that |
| Malicious provider response | provider output is treated as untrusted: output guardrails, schema validation, link allow-list, size limits; tool-call arguments are not executed by the gateway | the gateway cannot judge factual correctness |

## Repudiation

Every admin change (keys, policies, budgets, review decisions, cache purges, sign-ins) and every guardrail block is an audit event with the actor's e-mail or key id, linked to the request id and trace id. Request rows record the route, the decision and its reason. Residual risk: request logs are written in the background and the last 0.5 s can be lost in a crash.

## Information disclosure

| Threat | Mitigation | Residual risk |
|---|---|---|
| **Tenant isolation**: one tenant reading another's data | every query and cache lookup is filtered by the tenant taken from the authenticated key, never from the request body; admin grants are per tenant (`lcp:<tenant>:<role>`) and checked on every page and action; tests cover cross-tenant cache, pages and actions | isolation is enforced in application code and queries, not by PostgreSQL row-level security |
| Personal data reaching providers | structured identifiers are masked before the call and restored only from the same request's vault; personal data in answers that the user did not send is redacted | names and addresses are not detected |
| System-prompt and instruction leaks | canary strings in system prompts, and a check for long verbatim runs of the system prompt in the output; blocked or redacted per policy | paraphrased leaks pass the verbatim check and are caught only when they include the canary |
| Data exfiltration through links or markdown images | output links outside the tenant's allow-list are redacted or blocked | data encoded in ordinary text is not detected |
| Prompts stored at rest | the request log keeps no prompt or answer text; only the cache stores answers (tenant-scoped, TTL) | cached answers are readable by the database owner and admin roles |
| Metrics and traces | `/metrics` requires a bearer token; spans carry ids and decisions, not content | tenant ids appear in metric labels |

## Denial of service

| Threat | Mitigation | Residual risk |
|---|---|---|
| **Budget exhaustion**: a key or app running up the tenant's bill | budgets per tenant, team and key, per day and month, in USD or tokens; the worst-case cost of the plan (cascade steps, dearest fallback, schema repair, output cap) is reserved atomically before every call, so concurrent requests cannot jointly overshoot; shadow calls are reserved too; soft limits move routes to cheaper models and alert once; hard limits refuse; output caps limit the cost per request; forecasts in the UI | a key without its own budget can use the tenant's whole budget (set key budgets for untrusted callers); an answer longer than its estimate (no output cap: 512 tokens assumed) can exceed a hard limit by the difference |
| Flooding the gateway | per-key and per-tenant request rates, per-key concurrency (a stream holds its slot until it ends), failed-authentication limit per address, 1 MB body limit, per-request deadlines | limits are per replica; no protection against network-level floods (put a load balancer in front) |
| A failing or slow provider | timeouts, retries with backoff and jitter, circuit breakers, fallback chains; measured in the load test | if every model of a route fails, requests fail fast with a clear error |
| Log queue overflow | bounded queue; dropped items are counted in a metric | dropped request rows are lost (budgets are unaffected) |

## Elevation of privilege

| Threat | Mitigation | Residual risk |
|---|---|---|
| Admin-UI user acting beyond their role | three roles per tenant (viewer reads; admin manages keys, policies and reviews; owner also budgets and cache purge), checked server-side for each action; CSRF tokens on every form; tests for each role | roles come from IdP groups; a compromised IdP grants anything |
| **Prompt injection and jailbreaks** steering the model | input signals scored after normalisation (zero-width characters, homoglyph folding); blocked or flagged per route; canary and leak checks on output; the gateway never executes tool calls | heuristic: novel or obfuscated attacks (for example letter spacing) pass; treat it as one layer next to least privilege in the application |
| A compromised gateway process | the `lcp_gateway` database role cannot change keys, policies, budgets, budget usage (only through functions that read the limits themselves) or audit rows, and reads only the key columns it needs | it can read active policies, write request logs, spend budget up to the limits, and fail to record spend it caused |
| Container escape or lateral movement | non-root users, read-only root filesystems, no capabilities, `no-new-privileges`; the database and the simulator sit on internal networks; host ports bound to 127.0.0.1 | the Docker host itself is trusted |
