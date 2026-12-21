# Changelog

## 0.1.0 (2026-12-21)

First release.

- OpenAI-compatible gateway: `/v1/chat/completions` (JSON and SSE) and `/v1/embeddings`; adapters for the OpenAI, Anthropic, Gemini and Ollama APIs; bundled simulated providers with fictional models and a dated fictional price list.
- Hashed per-tenant API keys with route scopes; rate and concurrency limits; deadlines, retries with backoff and `Retry-After`, circuit breakers, fallback chains; idempotency keys.
- Routing strategies `cheapest`, `fastest`, `pinned` and `cascade`, with task signals, a small classifier, an explanation on every request and shadow traffic.
- Exact and semantic (pgvector) caches, tenant- or key-scoped with TTL; never for personal data, secrets, injection signals or tool calls.
- Token optimization (instruction de-duplication, history trimming, output caps, schema enforcement with one repair), measured per technique.
- Guardrails for personal data (mask and restore), injection and jailbreaks, secrets, topics, canaries, system-prompt leaks, links and schemas; actions allow, flag, mask, redact, block.
- Budgets per tenant, team and key, per day or month, in USD or tokens, with soft downgrade, hard block, alerts and forecasts.
- Admin UI with OIDC sign-in (bundled local IdP), owner/admin/viewer roles, dashboards, request explorer, keys, policy editor with validation and dry-run, review queue, shadow results, leaderboard and audit-chain verification.
- Hash-chained audit log; least-privilege database roles.
- `lcp bench` (deterministic scores with Wilson intervals, optional labelled LLM judge) and `lcp audit` (before/after replay, HTML and PDF report).
- OpenTelemetry traces (Jaeger) and Prometheus metrics; k6 load test.
