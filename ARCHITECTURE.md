# Architecture

The system is two FastAPI services (the gateway, which sits in the request path, and the admin UI), one PostgreSQL 16 database with pgvector, and optional components: the bundled simulated providers, a local OpenID Connect provider for the admin sign-in, Jaeger and Prometheus.

```mermaid
flowchart LR
    subgraph apps[Applications]
        A1[support bot]
        A2[invoice extractor]
        A3[handbook assistant]
    end
    subgraph gw[Gateway :8760]
        AUTH[key check<br/>rate limits]
        GIN[input guardrails<br/>PII mask, injection, secrets, topics]
        OPT[token optimization<br/>dedupe, trim, caps]
        CACHE[cache lookup<br/>exact, semantic]
        ROUTE[router<br/>cheapest, fastest, pinned, cascade]
        BUD[budget reserve]
        CALL[provider call<br/>retries, breaker, fallback]
        GOUT[output guardrails<br/>PII, canary, leak, links, schema]
        W[background writer]
    end
    subgraph prov[Providers]
        P1[OpenAI API]
        P2[Anthropic API]
        P3[Gemini API]
        P4[Ollama API]
        SIM[simulator<br/>fictional models]
    end
    DB[(PostgreSQL + pgvector)]
    ADMIN[Admin UI :8761]
    IDP[OIDC provider :8762]
    OBS[Jaeger, Prometheus]

    apps -->|OpenAI-compatible| AUTH --> GIN --> OPT --> CACHE --> ROUTE --> BUD --> CALL --> GOUT
    CALL --> prov
    CACHE <--> DB
    BUD <--> DB
    W -->|request log, audit, review, shadow| DB
    GOUT --> W
    ADMIN <-->|lcp_admin role| DB
    ADMIN -->|sign-in| IDP
    gw -.->|traces, /metrics| OBS
    SIM -.->|traces| OBS
```

## One request

1. **Authenticate.** The key `lcp_<id>_<secret>` is looked up by id; the secret is compared in constant time with an HMAC-SHA256 hash (a pepper kept outside the database). Revoked keys and keys of tenants without an active policy are refused. Key records are cached for 10 seconds, so a revocation takes effect within that time. Failed authentications are limited per client address before the lookup, and the key cache is bounded.
2. **Limit.** Requests per minute per key and per tenant (token buckets in memory), concurrent requests per key, body size.
3. **Policy.** The tenant's active policy version (YAML, validated against the model catalog when saved) is loaded and cached for 5 seconds. The `model` field names a route, `auto`, or a model the policy allows by name.
4. **Input guardrails.** Personal data is replaced by placeholders (`<EMAIL_1>`) kept in a per-request vault; injection and jailbreak signals are scored after Unicode normalisation; secrets and blocked topics are checked. Each rule's action (allow, flag, mask, block) comes from the route or the tenant.
5. **Token optimization.** Paragraphs of the system prompt repeated in user turns are removed, histories are trimmed (opt-in), output is capped. The tokens each step saved are recorded.
6. **Cache.** Requests without personal data, secrets, injection signals, other findings or tools, and at a temperature the route allows, are looked up: first exactly (hash of the prompt within a context hash of tenant or key scope, route, policy version, system prompt and parameters), then semantically (cosine distance on a local embedding, HNSW index, per-route threshold, single-turn only). A semantic hit also needs the same set of content words (a hash, `meaning_key`): the lexical embedding scores "approve" and "deny", or two different amounts, as near-identical.
7. **Route.** The strategy picks a plan: an ordered list of models plus fallbacks. `cheapest` and `fastest` read the stored benchmark scores and observed latencies; a soft budget limit swaps in the route's `downgrade_to`. The plan and its reason are logged.
8. **Budget.** The worst-case cost of the plan is reserved against every budget that applies (tenant, team, key; day, month; USD, tokens) in one PostgreSQL function that locks the usage rows; a hard limit refuses before any provider is called. After the call the reservation is settled with the real cost. The worst case covers every cascade step, the dearest fallback and a schema-repair call; output is the cap, or 512 tokens when nothing caps it. The functions run as the owner and read the hard limits themselves; the gateway role cannot write usage directly.
9. **Call.** The adapter translates to the provider's API. Retries use exponential backoff with jitter and honour `Retry-After`, inside the request's deadline; each provider has a circuit breaker (5 failures in 30 s open it for 15 s, then one probe). On failure the next model in the plan or fallback chain is tried. Cascades call the small model first and escalate on an empty, hedged, low-confidence or uncited answer, or a failed schema.
10. **Output guardrails.** Personal data the user did not send, canary tokens, system-prompt leaks, links outside the allow-list and the JSON schema (one repair call) are checked; placeholders are restored only for values from this request. Answers that pass every check and contain no tool calls are written to the cache.
11. **Record.** A row per request (route, decision, models tried, tokens, cost, latency, cache, guardrail findings, savings; no prompt text), audit events, review items and shadow results go to an in-memory queue that a background task writes in batches every 0.5 seconds.

Shadow traffic: a route can send a sample of answered requests to another model in the background and record agreement and cost, without affecting the response.

## Data

| Table | Written by | Notes |
|---|---|---|
| tenants, teams, api_keys, policies, budgets | admin (seed: owner) | policies are versioned; one active per tenant |
| requests, review_queue, shadow_results | gateway | no prompt or answer text; signals for dry-runs |
| cache_entries | gateway (admin may delete) | answers after output checks; TTL; tenant column on every lookup |
| budget_usage, budget_reservations, budget_alerts | gateway: usage and reservations only through `security definer` functions | reservations expire if never settled |
| idempotency | gateway | request hash + stored response, 24 h |
| quality_scores | admin role (bench runner) | what `cheapest` reads |
| audit_events, audit_head | gateway, admin | append-only; hash chain set by a trigger |

The audit chain: a `security definer` trigger computes `hash = sha256(previous hash || canonical row)` under a lock on `audit_head`, so neither service can choose the hash or skip a link; `lcp verify-log` and the admin UI recompute it. Neither role may update or delete audit rows.

## Trade-offs

- **No Redis.** Everything that must be exact across replicas (budgets, idempotency, the cache, the audit chain) is in PostgreSQL, which the system needs anyway; one fewer stateful service to run and secure. The cost: rate limits and circuit breakers are per replica. With several replicas, a key's effective limit is the limit times the number of replicas; a shared limiter (Redis or a PostgreSQL counter) is the change to make when that matters.
- **Background writing.** Request logs and audit events are queued and written in batches, which keeps database latency out of the request (the measured overhead is 2.6 ms at p50). The cost: a crash loses up to 0.5 s of logs, and a full queue (50,000 items) drops items and counts them in `lcp_writer_dropped`. Budgets do not depend on the queue. The load test showed why this matters: a synchronous cache hit counter on a hot row added 200 ms at p95 under load until it moved to the writer.
- **Local hashed embeddings for the semantic cache.** No embedding model call per request (no cost, no latency, no data sent anywhere), at the price of weaker paraphrase matching. The embedding function is one module; a real embedding model can replace it.
- **Reserve then settle.** Reserving the worst case blocks a request that would have fitted when its real cost is lower; settling corrects the usage straight after. Exactness under concurrency was preferred over admitting every request that might fit.
- **Prompts are not stored.** Privacy and a smaller breach impact, at the cost of a dry-run that replays signals and findings rather than prompts.
- **Benchmarks decide routing.** `cheapest` trusts the stored scores per task. Scores from a benchmark that does not resemble the workload route badly; the audit's quality deltas are the check, and the extraction route in the sample report shows one such gap.
- **Server-rendered admin UI.** Jinja templates, no JavaScript framework, a strict CSP and CSRF tokens; fewer moving parts and a smaller attack surface than a single-page app.

## Services and networks (Docker Compose)

| Service | Networks | Exposed on the host |
|---|---|---|
| db | data (internal) | no |
| gateway | data, providers, web, obs | 127.0.0.1:8760 |
| admin | data, web | 127.0.0.1:8761 |
| oidc | web | 127.0.0.1:8762 |
| simprov | providers (internal), obs | no |
| jaeger, prometheus (profile obs) | obs (internal), web | 127.0.0.1:16686, 127.0.0.1:9090 |
| runner, tests (profiles) | as needed | no |

The project's containers run as a non-root user with a read-only root filesystem, no capabilities and `no-new-privileges`; generated secrets (key pepper, metrics token, session secret, IdP keys and passwords) live in volumes with mode 0600.
