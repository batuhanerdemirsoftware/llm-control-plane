.PHONY: up down obs test lint audit-deps secrets smoke bench audit demo load media clean

GITLEAKS = zricethezav/gitleaks:v8.30.1@sha256:c00b6bd0aeb3071cbcb79009cb16a60dd9e0a7c60e2be9ab65d25e6bc8abbb7f
DEV = docker run --rm --user "$(shell id -u):$(shell id -g)" -e HOME=/tmp -e XDG_CACHE_HOME=/tmp/c -e UV_CACHE_DIR=/tmp/uv \
      -e MYPY_CACHE_DIR=/tmp/mypy -e RUFF_CACHE_DIR=/tmp/ruff -v "$(PWD):/app" -w /app --entrypoint sh lcp:dev -c

up:          ## gateway :8760, admin UI :8761, IdP :8762 (simulated providers)
	test -f .env || cp .env.example .env
	docker compose up -d --build --wait

down:
	docker compose --profile obs --profile tools down

obs:         ## Jaeger :16686 and Prometheus :9090 (set OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4318 in .env first)
	docker compose --profile obs up -d --wait

test:        ## unit + integration tests against PostgreSQL, coverage gate 80 %
	docker compose --profile tests run --rm --build tests pytest --cov

lint:        ## ruff format, ruff, mypy --strict
	docker compose --profile tests build tests
	$(DEV) "ruff format --check . && ruff check . && mypy"

audit-deps:  ## known-vulnerability scan of the locked runtime dependencies
	docker compose --profile tests build tests
	$(DEV) "uv export --no-dev --no-emit-project --format requirements-txt > /tmp/r.txt && pip-audit --strict --require-hashes --disable-pip --ignore-vuln GHSA-rr9w-vmjp-9cg9 -r /tmp/r.txt"

secrets:     ## gitleaks over the whole git history
	docker run --rm -v "$(PWD):/repo" $(GITLEAKS) git /repo --redact --verbose --config /repo/.gitleaks.toml

smoke:       ## health, guardrails, auth, isolation, a short benchmark and audit against the running stack
	./scripts/smoke.sh

bench:       ## score every model and publish the leaderboard the router reads
	mkdir -p reports && chmod a+rwx reports
	docker compose --profile tools run --rm runner lcp bench

audit:       ## the before/after replay; report in ./reports/<run>/report.{html,pdf}
	mkdir -p reports && chmod a+rwx reports
	docker compose --profile tools run --rm runner lcp audit

demo:        ## five minutes of live traffic for the dashboards
	docker compose --profile tools run --rm runner lcp demo-traffic --minutes 5

load:        ## k6 load test; results in loadtest/results/
	./loadtest/run.sh

media:       ## re-capture screenshots, the GIF and the cover (Playwright in a container)
	./capture/run.sh

clean:
	docker compose --profile obs --profile tools --profile tests down -v
