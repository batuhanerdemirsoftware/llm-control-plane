k6 at 40 requests/s per phase, 30 s phases (failover: 60 s, outage in the middle).

| Phase | Requests | p50 ms | p95 ms | p99 ms | Failed |
|---|---|---|---|---|---|
| Direct to the simulator (bench-echo, ~1 ms model) | 1201 | 2.5 | 3.8 | 4.5 | 0.00% |
| Through the gateway, same model, no cache | 1201 | 5.1 | 6.8 | 7.8 | 0.00% |
| Through the gateway, exact-cache hits | 1200 | 2.0 | 3.2 | 3.7 | 0.00% |
| Through the gateway, orion-mini, no cache | 1201 | 363.8 | 721.3 | 967.5 | 0.00% |
| Through the gateway, orion-mini, exact-cache hits | 1201 | 2.1 | 3.2 | 3.9 | 0.00% |
| Failover route, before the outage | 600 | 354.3 | 661.2 | 977.4 | 0.17% |
| Failover route, sim-openai failing every call | 1199 | 453.2 | 842.7 | 1160.6 | 0.08% |
| Failover route, after the outage | 600 | 369.4 | 698.1 | 916.0 | 0.00% |

Gateway overhead (gateway minus direct, same model): p50 2.6 ms, p95 3.0 ms.
During the outage 1199 requests were sent. 37 attempts reached the failing provider (counted by the simulator, which injects failures only during the outage); after that its circuit breaker answered 1195 calls without calling it, and 1177 requests were answered by the fallback model (gateway counters read by k6 when the outage started and ended, so requests in flight at those moments shift these two counts slightly).
Failed provider attempts, all phases: sim-anthropic 504: 2, sim-openai 503: 5, sim-openai 504: 1 (the simulator's configured background error rates, retried or failed over).
Log items dropped by the background writer: 0.
