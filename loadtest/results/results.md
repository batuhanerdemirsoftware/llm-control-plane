k6 at 40 requests/s per phase, 30 s phases (failover: 60 s, outage in the middle).

| Phase | Requests | p50 ms | p95 ms | p99 ms | Failed |
|---|---|---|---|---|---|
| Direct to the simulator (bench-echo, ~1 ms model) | 1201 | 2.3 | 3.5 | 4.2 | 0.00% |
| Through the gateway, same model, no cache | 1201 | 4.9 | 6.6 | 8.0 | 0.00% |
| Through the gateway, exact-cache hits | 1201 | 2.0 | 3.0 | 3.6 | 0.00% |
| Through the gateway, orion-mini, no cache | 1201 | 362.5 | 670.1 | 1032.8 | 0.00% |
| Through the gateway, orion-mini, exact-cache hits | 1200 | 1.9 | 2.7 | 3.4 | 0.00% |
| Failover route, before the outage | 600 | 365.2 | 676.8 | 1070.9 | 0.17% |
| Failover route, sim-openai failing every call | 1200 | 454.1 | 837.5 | 1166.6 | 0.08% |
| Failover route, after the outage | 600 | 366.4 | 731.8 | 1282.4 | 0.00% |

Gateway overhead (gateway minus direct, same model): p50 2.6 ms, p95 3.0 ms.
During the outage 1200 requests were sent; 41 calls reached the failing provider (the rest were stopped by its open circuit breaker: 1234 skipped attempts) and 1237 requests were answered by the fallback model.
Failed provider attempts, all phases: sim-anthropic 504: 2, sim-openai 503: 4, sim-openai 504: 1 (the simulator's configured background error rates, retried or failed over).
Log items dropped by the background writer: 0.
