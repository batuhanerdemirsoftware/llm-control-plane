#!/bin/sh
# Creates the databases, the pgvector extension and three least-privilege roles. Runs on the first start of
# the postgres container (docker-entrypoint-initdb.d) and in CI.
#
#   lcp_owner    owns schema `lcp`, runs the migrations; the audit-chain trigger runs with its rights
#   lcp_gateway  the data plane: reads keys, policies and budgets; writes request logs, cache entries, budget
#                usage and audit events; cannot change keys, policies, budgets or the audit log
#   lcp_admin    the control plane: manages keys, policies, budgets and the review queue; reads everything;
#                appends audit events; cannot change or delete them
set -eu

: "${LCP_OWNER_PASSWORD:?}" "${LCP_GATEWAY_PASSWORD:?}" "${LCP_ADMIN_PASSWORD:?}"

psql_admin() { psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" "$@"; }

psql_admin -d postgres -v owner_pw="$LCP_OWNER_PASSWORD" -v gw_pw="$LCP_GATEWAY_PASSWORD" -v admin_pw="$LCP_ADMIN_PASSWORD" <<'SQL'
SELECT format('CREATE ROLE lcp_owner LOGIN PASSWORD %L', :'owner_pw')
  WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'lcp_owner') \gexec
SELECT format('CREATE ROLE lcp_gateway LOGIN PASSWORD %L', :'gw_pw')
  WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'lcp_gateway') \gexec
SELECT format('CREATE ROLE lcp_admin LOGIN PASSWORD %L', :'admin_pw')
  WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'lcp_admin') \gexec
SQL

for db in lcp ${EXTRA_DATABASES:-}; do
  psql_admin -d postgres -tc "SELECT 1 FROM pg_database WHERE datname = '$db'" | grep -q 1 \
    || psql_admin -d postgres -c "CREATE DATABASE \"$db\""
  psql_admin -d "$db" \
    -c "CREATE EXTENSION IF NOT EXISTS vector" \
    -c "REVOKE ALL ON DATABASE \"$db\" FROM PUBLIC" \
    -c "REVOKE ALL ON SCHEMA public FROM PUBLIC" \
    -c "GRANT USAGE ON SCHEMA public TO lcp_owner, lcp_gateway, lcp_admin" \
    -c "GRANT CONNECT ON DATABASE \"$db\" TO lcp_owner, lcp_gateway, lcp_admin" \
    -c "CREATE SCHEMA IF NOT EXISTS lcp AUTHORIZATION lcp_owner" \
    -c "GRANT USAGE ON SCHEMA lcp TO lcp_gateway, lcp_admin"
done
psql_admin -d postgres -c "ALTER ROLE lcp_gateway SET statement_timeout = '5s'" \
                       -c "ALTER ROLE lcp_admin SET statement_timeout = '30s'"
