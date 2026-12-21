#!/bin/sh
# Run the k6 load test against the running compose stack and write loadtest/results/ (summary + Markdown table).
# Usage: ./loadtest/run.sh [rate per second, default 40] [seconds per phase, default 30]
set -eu
cd "$(dirname "$0")/.."
mkdir -p loadtest/results && chmod a+rwx loadtest/results
docker compose exec -T simprov python -c "import urllib.request,os; urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:9000/_sim/reset', method='POST', headers={'authorization': 'Bearer ' + os.environ['SIM_ADMIN_TOKEN']}))"
before=$(docker compose exec -T gateway python -m lcp.loadstats)
docker run --rm --user 10001 --network lcp_providers --network-alias k6 \
  --env-file .env -e RATE="${1:-40}" -e PHASE_S="${2:-30}" \
  -v "$PWD/loadtest/k6.js:/k6.js:ro" -v lcp_keys:/keys:ro -v "$PWD/loadtest/results:/out" \
  grafana/k6:1.4.2@sha256:3656673de3f30424e8ebcfa46acd9558d83b6a43612d0f668ffeac953950c6c7 run --quiet /k6.js
after=$(docker compose exec -T gateway python -m lcp.loadstats)
sim=$(docker compose exec -T simprov python -c "import urllib.request,os; print(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:9000/_sim/stats', headers={'authorization': 'Bearer ' + os.environ['SIM_ADMIN_TOKEN']})).read().decode())")
python3 loadtest/report.py loadtest/results/k6-summary.json "$before" "$after" "${1:-40}" "${2:-30}" "$sim" | tee loadtest/results/results.md
