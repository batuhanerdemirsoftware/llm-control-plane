// Load test: the gateway's own overhead, the cache's effect and failover under a provider outage.
// Run with ./loadtest/run.sh (it starts k6 in a container on the compose networks and writes the results).
import http from 'k6/http';
import { check } from 'k6';
import { Trend, Rate, Gauge } from 'k6/metrics';
import exec from 'k6/execution';

const GATEWAY = __ENV.GATEWAY || 'http://gateway:8000';
const SIM = __ENV.SIM || 'http://simprov:9000';
const KEY = JSON.parse(open('/keys/demo-keys.json'))['loadtest/k6'].key;
const RATE = Number(__ENV.RATE || 40);
const METRICS_TOKEN = open('/keys/metrics-token').trim();
// the gateway's own counters (final outcome per call), read when the outage starts and ends (deltas = the outage)
const outage = {
  fallbacksStart: new Gauge('outage_fallbacks_start'), fallbacksEnd: new Gauge('outage_fallbacks_end'),
  skippedStart: new Gauge('outage_breaker_skipped_start'), skippedEnd: new Gauge('outage_breaker_skipped_end'),
  failedStart: new Gauge('outage_provider_failures_start'), failedEnd: new Gauge('outage_provider_failures_end'),
};

function counters() {
  const text = http.get(`${GATEWAY}/metrics`, { headers: { authorization: `Bearer ${METRICS_TOKEN}` } }).body;
  const sum = (test) => text.split('\n').filter((l) => !l.startsWith('#') && test(l))
    .reduce((acc, l) => acc + Number(l.trim().split(' ').pop()), 0);
  return {
    fallbacks: sum((l) => l.startsWith('lcp_fallbacks_total')),
    skipped: sum((l) => l.startsWith('lcp_provider_errors_total') && l.includes('provider="sim-openai"') && l.includes('status="breaker_open"')),
    failed: sum((l) => l.startsWith('lcp_provider_errors_total') && l.includes('provider="sim-openai"') && !l.includes('status="breaker_open"')),
  };
}
const PHASE = Number(__ENV.PHASE_S || 30);

const PHASES = ['direct_echo', 'gateway_echo', 'gateway_echo_cached', 'gateway_mini', 'gateway_mini_cached',
  'failover_before', 'failover_outage', 'failover_after'];
const latency = new Trend('lcp_latency', true);
const failed = new Rate('lcp_failed');

function phase(name, start, extra = {}) {
  return {
    executor: 'constant-arrival-rate', rate: RATE, timeUnit: '1s', duration: `${PHASE}s`,
    preAllocatedVUs: RATE * 2, maxVUs: RATE * 20, startTime: `${start}s`, exec: name, tags: { phase: name }, ...extra,
  };
}

export const options = {
  scenarios: {
    direct_echo: phase('direct_echo', 0),
    gateway_echo: phase('gateway_echo', PHASE + 2),
    gateway_echo_cached: phase('gateway_echo_cached', 2 * (PHASE + 2)),
    gateway_mini: phase('gateway_mini', 3 * (PHASE + 2)),
    gateway_mini_cached: phase('gateway_mini_cached', 4 * (PHASE + 2)),
    failover: phase('failover', 5 * (PHASE + 2), { duration: `${2 * PHASE}s` }),
    // sim-openai fails every call for the middle of the failover phase
    outage_start: { executor: 'shared-iterations', iterations: 1, vus: 1, startTime: `${5 * (PHASE + 2) + PHASE / 2}s`, exec: 'outageStart' },
    outage_end: { executor: 'shared-iterations', iterations: 1, vus: 1, startTime: `${5 * (PHASE + 2) + 1.5 * PHASE}s`, exec: 'outageEnd' },
  },
  summaryTrendStats: ['p(50)', 'p(95)', 'p(99)', 'avg', 'count'],
  // a no-op threshold per phase makes k6 report each phase's numbers separately
  thresholds: Object.fromEntries(PHASES.flatMap((p) => [[`lcp_latency{phase:${p}}`, ['p(50)>=0']], [`lcp_failed{phase:${p}}`, ['rate>=0']]])),
};

const sims = { headers: { 'content-type': 'application/json', authorization: `Bearer ${__ENV.SIM_API_KEY}` } };
const gw = { headers: { 'content-type': 'application/json', authorization: `Bearer ${KEY}` } };

function body(model, unique) {
  const text = unique ? `Ticket ${__VU}-${__ITER}-${Date.now()}: How long do refunds take?` : 'How long do refunds take?';
  return JSON.stringify({ model, messages: [{ role: 'user', content: text }], max_tokens: 60 });
}

function record(res, phaseName) {
  const ok = check(res, { 'status 200': (r) => r.status === 200 });
  latency.add(res.timings.duration, { phase: phaseName });
  failed.add(!ok, { phase: phaseName });
}

export function direct_echo() { record(http.post(`${SIM}/sim-openai/v1/chat/completions`, body('bench-echo', true), sims), 'direct_echo'); }
export function gateway_echo() { record(http.post(`${GATEWAY}/v1/chat/completions`, body('echo', true), gw), 'gateway_echo'); }
export function gateway_echo_cached() { record(http.post(`${GATEWAY}/v1/chat/completions`, body('echo-cached', false), gw), 'gateway_echo_cached'); }
export function gateway_mini() { record(http.post(`${GATEWAY}/v1/chat/completions`, body('mini', true), gw), 'gateway_mini'); }
export function gateway_mini_cached() { record(http.post(`${GATEWAY}/v1/chat/completions`, body('mini-cached', false), gw), 'gateway_mini_cached'); }
export function failover() {
  const t = exec.instance.currentTestRunDuration / 1000 - 5 * (PHASE + 2);
  const part = t < PHASE / 2 ? 'failover_before' : t < 1.5 * PHASE ? 'failover_outage' : 'failover_after';
  record(http.post(`${GATEWAY}/v1/chat/completions`, body('failover', true), gw), part);
}

const admin = { headers: { 'content-type': 'application/json', authorization: `Bearer ${__ENV.SIM_ADMIN_TOKEN}` } };
export function outageStart() {
  const c = counters();
  outage.fallbacksStart.add(c.fallbacks); outage.skippedStart.add(c.skipped); outage.failedStart.add(c.failed);
  http.post(`${SIM}/_sim/faults`, JSON.stringify({ 'sim-openai': { error_rate: 1.0, status: 503 } }), admin);
}
export function outageEnd() {
  http.post(`${SIM}/_sim/faults`, JSON.stringify({}), admin);
  const c = counters();
  outage.fallbacksEnd.add(c.fallbacks); outage.skippedEnd.add(c.skipped); outage.failedEnd.add(c.failed);
}

export function handleSummary(data) {
  return { '/out/k6-summary.json': JSON.stringify(data, null, 1) };
}
