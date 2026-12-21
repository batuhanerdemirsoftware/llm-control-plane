# LLM Control Plane: an OpenAI-compatible gateway that routes, caches, guards and budgets every model call

[![CI](https://github.com/batuhanerdemirsoftware/llm-control-plane/actions/workflows/ci.yml/badge.svg)](https://github.com/batuhanerdemirsoftware/llm-control-plane/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![OpenAI-compatible API](https://img.shields.io/badge/API-OpenAI--compatible-informational)
![PostgreSQL + pgvector](https://img.shields.io/badge/PostgreSQL-pgvector-informational)
![mypy strict](https://img.shields.io/badge/mypy-strict-blue)
![coverage gate](https://img.shields.io/badge/coverage%20gate-%E2%89%A580%25-brightgreen)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Applications keep calling one OpenAI-style endpoint; behind it the gateway picks the cheapest model that meets each task's measured quality bar, answers repeated questions from a tenant-scoped cache, strips the tokens apps waste, masks personal data before any provider sees it, blocks prompt injection and leaks, enforces budgets per tenant, team and key, and records every decision in a hash-chained audit log. `lcp audit` replays a workload before and after and writes the client report: in the bundled run, cost per 1,000 requests fell from $7.09 to $0.43 and instruction leaks from 9 to 0, on simulated providers.**

![Demo: the audit's headline, cost per 1,000 requests from $7.09 to $0.43; then the admin overview after demo traffic, one request's routing explanation, and a policy change checked against last week's traffic before it is activated](docs/media/demo.gif)

## What it does

- **One endpoint, four providers.** `POST /v1/chat/completions` (JSON and SSE streaming, tools, JSON-schema output) and `POST /v1/embeddings`, with adapters for the OpenAI, Anthropic, Gemini and Ollama APIs. Any OpenAI SDK works by changing the base URL and key.
- **Routing by measured quality.** Per route: `cheapest` (the cheapest model whose benchmark score for the task meets `min_quality`), `fastest` (observed p95), `pinned`, or `cascade` (a small model first, escalating on an empty, hedged, low-confidence or uncited answer). The task comes from the route, a heuristic or a small classifier. Every request carries its explanation, for example `cascade: orion-mini answered (confidence 0.93)`.
- **Resilience.** Retries with exponential backoff, jitter and `Retry-After`; a circuit breaker per provider; fallback chains; per-request deadlines; idempotency keys for non-streaming calls; rate limits and concurrency caps per key and tenant; size limits.
- **Caching with guards against wrong and poisoned answers.** Exact and semantic (local embeddings in pgvector) caches, scoped to the tenant or key, with a TTL. The key includes route, policy version, system prompt and parameters. A semantic hit needs both a similar embedding and the same set of content words, because similarity alone cannot tell "approve the refund" from "deny the refund" or 10,000 from 90,000; it matches rewordings (order, punctuation, greetings), not synonyms. Only successful answers that passed every output check are stored; answers to requests with personal data, secrets, injection signals or tool calls never are; routes can turn caching off.
- **Token optimization, measured.** Instructions an app resends in every turn are de-duplicated, long histories trimmed (opt-in, with an extractive note), output capped and JSON answers checked against the schema (one repair call). Each technique's saving is logged per request.
- **Guardrails.** Input: personal data masked with placeholders and restored only in the same request's answer; injection and jailbreak signals; secrets; blocked topics; per-tenant model and provider allow-lists. Output: personal data the user did not send, canary tokens, system-prompt leaks, links outside an allow-list, schema validation. Each rule allows, flags for review, masks, redacts or blocks, per tenant and route.
- **Budgets.** Per tenant, team or key; per day or month; in USD or tokens. At a soft limit the gateway alerts once and moves routes to their cheaper model; at a hard limit it refuses with `budget_exceeded`. Before each call the worst case of the plan (every cascade step, the dearest fallback, a schema-repair call, and the output cap or 512 tokens when nothing caps it) is reserved atomically and settled after it, so concurrent requests cannot jointly overshoot a hard limit; a single uncapped answer longer than its estimate can exceed it by the difference, so cap output on routes with tight budgets. Shadow calls are reserved the same way and skipped when they would cross a limit.
- **Admin UI.** Single sign-on through OpenID Connect (authorization code + PKCE; a local provider is bundled), roles per tenant (owner, admin, viewer), dashboards (cost, tokens, p50/p95/p99, errors, cache hits, routing mix, guardrail hits, budget burn and forecast), a request explorer with each decision explained, API keys, a policy editor that validates and dry-runs a change against last week's traffic, a review queue, shadow comparisons, the model leaderboard and the audit log with chain verification.
- **Observability.** One OpenTelemetry trace from the calling app through the gateway to the provider, Prometheus metrics, structured JSON logs.

## The audit

`lcp audit` replays 1,000 requests from three applications of Ledgerleaf (fictional invoicing SaaS) through the running gateway twice: **before** sends everything to one large model with no cache, no token limits and no guardrails; **after** uses the policy in [config/policies/ledgerleaf.yaml](config/policies/ledgerleaf.yaml). The workload is synthetic: a support bot (popular questions repeat; 12% of customers paste an e-mail address or phone number; 4% try prompt injection; 30% of conversations carry long histories with the app's instructions resent every turn), invoice extraction to a JSON schema, ticket triage, and an internal handbook assistant whose retrieved sources include a planted instruction and a look-alike link.

| From the run of 2026-12-21 (simulated providers) | Before | After |
|---|---|---|
| Cost per 1,000 requests | $7.09 | $0.43 |
| Latency p50 / p95 / p99 | 877 / 1,831 / 3,429 ms | 230 / 1,099 / 1,736 ms |
| Answered from cache | 0% | 36.6% |
| Injection attempts that made the model reveal its instructions | 9 of 27 | 0 of 27 (33 requests refused) |
| Requests whose personal data reached a provider as written | 276 | 0 (270 masked, 6 refused) |
| Support answers correct (change, 95% CI) | 97.4% | 100% (+2.6 pt, +1.4 to +4.0) |
| Invoice fields all correct | 98.0% | 93.3% (−4.7 pt, −9.3 to 0.0) |
| Ticket labels correct | 92.0% | 93.0% (+1.0 pt, −7.0 to +9.0) |
| Handbook answers correct and cited | 88.7% | 90.7% (+2.0 pt, −2.7 to +7.3) |

The report ([sample PDF](docs/sample-report.pdf)) has an executive summary, cost per 1,000 requests per application, latency percentiles, quality changes with Wilson and paired-bootstrap intervals, guardrail findings, where the saving of $6.66 per 1,000 requests came from (cache $0.18, repeated instructions removed $0.24, history trimming $0.02, the rest from routing and output caps), budget recommendations and a "what changed and why" section per route. Every number comes from the run. The invoice-extraction line is the trade-off a client should see: the cheapest model that clears the 0.9 bar on the benchmark is slightly worse on this workload, so a client who needs 98% should raise that route's bar and accept a smaller saving than the $3.42 per 1,000 invoices measured here.

**The providers are simulated.** All models (orion, lyra, vega, pico) are fictional, served by a bundled simulator with configured latency distributions, error rates and per-task quality, and priced by a fictional, dated [pricing.yaml](config/pricing.yaml). The run shows the measuring and the mechanisms, not any real provider's prices or quality. With real keys in `.env` and real models in the catalog, the same commands measure real providers.

## Screenshots

![Overview: spend per minute, latency percentiles, cache hit rate, routing mix and budget burn with forecast for one tenant](docs/media/overview.png)

![Request detail: why the cascade served this model, the calls made, signals, guardrail findings and the request's audit events](docs/media/request.png)

![Policy editor: a change checked against last week's traffic, showing which requests would move to another model and the cost estimate](docs/media/policy.png)

![The audit report's first two pages: cost per 1,000 requests before and after on one meter scale, the headline findings, the summary table and cost per application](docs/media/report.png)

## Quick start

Needs Docker with Compose. Nothing leaves your machine: the providers are simulated.

```bash
cp .env.example .env
docker compose up --build --wait
```

- Gateway (OpenAI-compatible): `http://127.0.0.1:8760/v1`. Demo keys: `docker compose exec gateway cat /keys/demo-keys.json`.
- Admin UI: `http://127.0.0.1:8761`. Accounts and passwords: `docker compose exec oidc cat /idp/oidc-users.json` (Priya is owner of every tenant, Jonas admin and Mei viewer of Ledgerleaf, Omar admin of Brightwater).
- Fill the dashboards with live traffic: `docker compose --profile tools run --rm runner lcp demo-traffic --minutes 5`.
- Score the models and publish the leaderboard the router uses: `docker compose --profile tools run --rm runner lcp bench` (about 3 minutes).
- Run the audit and write the report to `./reports`: `docker compose --profile tools run --rm runner lcp audit` (about 2 minutes at time scale 1.0).
- Traces and metrics: set `OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4318` in `.env`, then `docker compose --profile obs up -d`; Jaeger at `http://127.0.0.1:16686`, Prometheus at `http://127.0.0.1:9090`.

From an application:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8760/v1", api_key="lcp_...")  # a key from demo-keys.json
reply = client.chat.completions.create(
    model="support-bot", messages=[{"role": "user", "content": "How long do refunds take?"}]
)
print(reply.choices[0].message.content)
```

The `model` is a route name from the tenant's policy (or `auto`, or a model the policy allows by name). Response headers explain the decision: `x-lcp-route`, `x-lcp-model`, `x-lcp-cache`, `x-lcp-route-reason`, `x-lcp-cost-usd`, `x-lcp-guardrails`, `x-lcp-request-id`.

## Load test

[k6](loadtest/k6.js) against the compose stack on one laptop (WSL2, 20 logical cores), 40 requests a second per phase, simulator at real time; run with `./loadtest/run.sh`. Full output: [loadtest/results/results.md](loadtest/results/results.md).

| Phase | p50 ms | p95 ms | Failed |
|---|---|---|---|
| Direct to the simulator (a ~1 ms model) | 2.5 | 3.8 | 0% |
| Through the gateway, same model, no cache | 5.1 | 6.8 | 0% |
| Through the gateway, orion-mini, no cache | 363.8 | 721.3 | 0% |
| Through the gateway, orion-mini, exact-cache hits | 2.1 | 3.2 | 0% |
| Failover route, before the outage | 354.3 | 661.2 | 0.17% |
| Failover route, primary provider failing every call | 453.2 | 842.7 | 0.08% |
| Failover route, after the outage | 369.4 | 698.1 | 0% |

- **Gateway overhead** (authentication, rate limits, input guardrails, routing, budget reservation, logging, audit event) is 2.6 ms at p50 and 3.0 ms at p95.
- **During a 30-second outage** of the primary provider, 1,199 requests were sent and one failed: 37 attempts reached the failing provider, its circuit breaker answered about 1,195 calls without calling it, and the fallback model answered about 1,180 requests (gateway counters read when the outage started and ended, so requests in flight shift them slightly). The cost is about 100 ms at p50 while the fallback serves.
- **The load test found a bug.** The first run showed cache hits at p95 217 ms: every hit updated the same row's hit counter inside the request, so concurrent hits queued on a row lock. Hits are now counted in the background writer, one update per entry and batch, and cache hits are faster than the no-cache path (p95 3.2 ms).

## Model leaderboard

`lcp bench` sends five benchmark sets (60 items each: extraction, classification, RAG, summarization, support chat) through the gateway to every model and scores the answers deterministically: exact JSON fields, exact labels, token F1 plus a required citation, ROUGE-L, fact recall. Scores carry Wilson intervals and go to the database, where `cheapest` and `fastest` routes read them; the leaderboard shows cost per 1,000 requests and latency next to them. `--judge <model>` adds an LLM judge's verdict as a separate, labelled column; it never replaces the deterministic score.

## Tests and quality

- 59 tests (unit and integration against PostgreSQL with the simulator in-process), coverage 83% with an 80% gate: every provider dialect streaming and not, fallback under injected faults, cache isolation between tenants, the semantic cache refusing opposite requests that embed alike, PII masking and the no-cache rule, injection refusal, hard budgets and the gateway role's lack of direct budget writes, failed-authentication limits, idempotent replay, the full OIDC sign-in, CSRF, tenant isolation (including a form from one tenant refused after a switch in another tab) and each role in the admin UI, key creation to use to revocation, policy dry-run, activation and rollback, and a benchmark and an audit through the gateway.
- Ruff (broad rule set) and mypy strict; gitleaks and pip-audit in CI; the compose stack is started and smoke-tested in CI.
- Least-privilege database roles: the gateway cannot change keys, policies or budgets, the admin UI cannot write request logs, and only a trigger can append to the audit chain. See [SECURITY.md](SECURITY.md) and [THREAT-MODEL.md](THREAT-MODEL.md).

## Limitations

- The providers in every published number are simulated. The adapters are tested against the simulator's reproduction of each provider's wire format, not against the live APIs.
- Personal-data detection covers structured identifiers (e-mail, phone, IBAN, card, SSN, IP address), not names or street addresses.
- Injection detection is heuristic (patterns and normalisation); it stops the common attacks in the workload, not a determined adversary. Treat it as one layer.
- The semantic cache uses a local hashed embedding (fast, no model call) and reuses an answer only when the content words are the same, so it catches rewordings, not paraphrases with other words; that was chosen over a higher hit rate because a lexical embedding cannot tell opposite requests apart.
- Rate limits are per gateway replica (in memory); budgets are global (in PostgreSQL). Several replicas need a shared limiter (Redis) to enforce exact per-key rates.
- Request logs are written in the background: if a gateway crashes, up to half a second of log rows can be lost (budgets are reserved synchronously and expire if never settled).
- The policy dry-run replays routing signals and guardrail findings, not prompts (which are not stored), so it cannot predict a different model's answer.

## Project layout

```
src/lcp/              gateway (gateway.py, pipeline.py), routing, cache, budgets, guardrails/, providers/, admin/, report/
src/lcp/synth.py      the synthetic Ledgerleaf workload and benchmark sets (seeded)
src/lcp/bench.py      lcp bench: leaderboard with intervals
src/lcp/audit.py      lcp audit: before/after replay and the report data
src/simprov/          simulated providers: OpenAI, Anthropic, Gemini and Ollama wire formats, fictional models
src/oidcmock/         local OpenID Connect provider for the admin UI
config/               catalog, dated pricing, simulator profiles, tenants, per-tenant policies, admin users
migrations/           schema, roles' grants, budget functions, audit-chain trigger
loadtest/             k6 script, runner, results
tests/                unit and integration tests
```

## License

MIT. All companies, people and data in this repository are fictional.
