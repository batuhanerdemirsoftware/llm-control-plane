"""Schema, grants and the audit-chain trigger.

Revision ID: 0001
Revises:
"""

from __future__ import annotations

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

EMBED_DIM = 384

SCHEMA = f"""
create table lcp.tenants (
    id text primary key check (id ~ '^[a-z][a-z0-9-]{{1,40}}$'),
    name text not null,
    rpm integer check (rpm is null or rpm > 0),
    created_at timestamptz not null default now()
);

create table lcp.teams (
    id text primary key,
    tenant_id text not null references lcp.tenants(id),
    name text not null
);

create table lcp.api_keys (
    id text primary key check (id ~ '^[a-z0-9]{{8}}$'),
    tenant_id text not null references lcp.tenants(id),
    team_id text references lcp.teams(id),
    name text not null,
    secret_hash text not null,
    routes text[],
    rpm integer check (rpm is null or rpm > 0),
    created_by text not null,
    created_at timestamptz not null default now(),
    revoked_at timestamptz,
    revoked_by text,
    last_used_at timestamptz
);
create index on lcp.api_keys (tenant_id);

create table lcp.policies (
    tenant_id text not null references lcp.tenants(id),
    version integer not null,
    document text not null,
    note text not null default '',
    created_by text not null,
    created_at timestamptz not null default now(),
    is_active boolean not null default false,
    primary key (tenant_id, version)
);
create unique index policies_one_active on lcp.policies (tenant_id) where is_active;

create table lcp.budgets (
    id serial primary key,
    tenant_id text not null references lcp.tenants(id),
    scope text not null check (scope in ('tenant', 'team', 'key')),
    scope_id text not null,
    period text not null check (period in ('day', 'month')),
    metric text not null check (metric in ('usd', 'tokens')),
    soft_limit numeric check (soft_limit is null or soft_limit > 0),
    hard_limit numeric check (hard_limit is null or hard_limit > 0),
    created_by text not null,
    created_at timestamptz not null default now(),
    active boolean not null default true,
    check (soft_limit is not null or hard_limit is not null),
    check (soft_limit is null or hard_limit is null or soft_limit <= hard_limit)
);
create index on lcp.budgets (tenant_id) where active;

create table lcp.budget_usage (
    budget_id integer not null references lcp.budgets(id),
    period_start timestamptz not null,
    used numeric not null default 0,
    primary key (budget_id, period_start)
);

create table lcp.budget_reservations (
    id bigserial primary key,
    reservation uuid not null,
    budget_id integer not null references lcp.budgets(id),
    period_start timestamptz not null,
    amount numeric not null,
    expires_at timestamptz not null
);
create index on lcp.budget_reservations (budget_id, period_start);
create index on lcp.budget_reservations (reservation);

create table lcp.budget_alerts (
    budget_id integer not null references lcp.budgets(id),
    period_start timestamptz not null,
    kind text not null check (kind in ('soft', 'hard')),
    at timestamptz not null default now(),
    primary key (budget_id, period_start, kind)
);

create table lcp.requests (
    id uuid primary key,
    at timestamptz not null,
    tenant_id text not null,
    team_id text,
    key_id text,
    route text,
    strategy text,
    task text,
    model_requested text,
    model_served text,
    provider text,
    status text not null,
    http_status integer not null,
    error text,
    latency_ms double precision,
    ttft_ms double precision,
    prompt_tokens integer not null default 0,
    completion_tokens integer not null default 0,
    cost_usd numeric,
    cache text not null default 'off',
    cache_saved_usd numeric not null default 0,
    stream boolean not null default false,
    flagged boolean not null default false,
    shadow boolean not null default false,
    signals jsonb not null default '{{}}',
    decision jsonb not null default '{{}}',
    guardrails jsonb not null default '[]',
    optimization jsonb not null default '{{}}',
    trace_id text
);
create index on lcp.requests (tenant_id, at);
create index on lcp.requests (at);

create table lcp.review_queue (
    id bigserial primary key,
    request_id uuid not null,
    tenant_id text not null,
    at timestamptz not null default now(),
    rules text[] not null,
    status text not null default 'open' check (status in ('open', 'approved', 'dismissed')),
    decided_by text,
    decided_at timestamptz,
    note text
);
create index on lcp.review_queue (tenant_id, status);

create table lcp.shadow_results (
    id bigserial primary key,
    at timestamptz not null default now(),
    tenant_id text not null,
    route text not null,
    request_id uuid not null,
    primary_model text not null,
    candidate_model text not null,
    task text,
    primary_cost_usd numeric,
    candidate_cost_usd numeric,
    primary_latency_ms double precision,
    candidate_latency_ms double precision,
    agreement double precision,
    candidate_error text
);
create index on lcp.shadow_results (tenant_id, route, at);

create table lcp.cache_entries (
    id bigserial primary key,
    tenant_id text not null,
    scope_key text not null,
    context_hash text not null,
    prompt_hash text not null,
    embedding vector({EMBED_DIM}),
    meaning_key text,  -- semantic hits need an equal content-word set (lcp.embeddings.meaning_key)
    response jsonb not null,
    model text not null,
    cost_usd numeric not null default 0,
    created_at timestamptz not null default now(),
    expires_at timestamptz not null,
    hits integer not null default 0,
    source_request uuid not null
);
create index on lcp.cache_entries (tenant_id, scope_key, context_hash, prompt_hash);
create index on lcp.cache_entries using hnsw (embedding vector_cosine_ops);
create index on lcp.cache_entries (tenant_id, scope_key, context_hash, meaning_key);

create table lcp.idempotency (
    tenant_id text not null,
    key text not null,
    request_hash text not null,
    state text not null check (state in ('pending', 'done')),
    status_code integer,
    response jsonb,
    created_at timestamptz not null default now(),
    expires_at timestamptz not null,
    primary key (tenant_id, key)
);

create table lcp.quality_scores (
    run_id text not null,
    at timestamptz not null default now(),
    model text not null,
    task text not null,
    n integer not null,
    score double precision not null,
    ci_low double precision not null,
    ci_high double precision not null,
    cost_per_1k_usd numeric,
    p50_ms double precision,
    p95_ms double precision,
    simulated boolean not null,
    primary key (run_id, model, task)
);

-- ------------------------------------------------------------------ the tamper-evident audit log
-- Each event's hash covers its fields and the previous event's hash. The trigger assigns the sequence number
-- and both hashes, so neither application role can choose them, and the head row is only reachable through
-- the trigger (SECURITY DEFINER, owned by lcp_owner). Neither application role may update or delete events.
create table lcp.audit_events (
    seq bigint primary key default 0,
    at timestamptz not null default now(),
    tenant_id text,
    actor text not null,
    kind text not null,
    action text not null,
    request_id uuid,
    detail jsonb not null default '{{}}',
    prev_hash text not null default '',
    hash text not null default ''
);
create index on lcp.audit_events (tenant_id, at);

create table lcp.audit_head (
    id integer primary key check (id = 1),
    seq bigint not null,
    hash text not null
);
insert into lcp.audit_head values (1, 0, repeat('0', 64));

create function lcp.audit_canonical(e lcp.audit_events) returns text
language sql immutable as $$
    select concat_ws('|', e.seq::text, to_char(e.at at time zone 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.US"Z"'),
                     coalesce(e.tenant_id, ''), e.actor, e.kind, e.action, coalesce(e.request_id::text, ''),
                     e.detail::text, e.prev_hash)
$$;

create function lcp.audit_chain() returns trigger
language plpgsql security definer set search_path = lcp, pg_temp as $$
declare
    head record;
begin
    update lcp.audit_head set seq = seq + 1 where id = 1 returning seq, hash into head;
    new.seq := head.seq;
    new.at := clock_timestamp();
    new.prev_hash := head.hash;
    new.hash := encode(sha256(convert_to(lcp.audit_canonical(new), 'UTF8')), 'hex');
    update lcp.audit_head set hash = new.hash where id = 1;
    return new;
end
$$;

create trigger audit_chain before insert on lcp.audit_events
    for each row execute function lcp.audit_chain();

-- ------------------------------------------------------------------ budget reservations in one round trip
-- Reserve amounts[i] on budget ids[i] for every i, or on none of them. A budget with a hard limit is locked
-- (its usage row, FOR UPDATE) while its used + live reservations + amount is compared with the limit, so two
-- gateways cannot both take the last of a budget. Returns the 1-based index of the first budget that would go
-- over its hard limit (nothing is reserved then), or 0. The hard limit is read here, not passed in, and the
-- functions run as the owner (security definer): the gateway role can read usage but cannot write it directly,
-- so even a compromised gateway cannot reset spend or raise a limit.
create function lcp.reserve_budgets(res uuid, ids integer[], periods timestamptz[], amounts numeric[],
                                    ttl_s integer) returns integer
language plpgsql security definer set search_path = lcp, pg_temp as $$
declare
    i integer;
    current_used numeric;
    current_reserved numeric;
    limit_value numeric;
begin
    for i in 1 .. coalesce(array_length(ids, 1), 0) loop
        insert into lcp.budget_usage (budget_id, period_start) values (ids[i], periods[i])
            on conflict do nothing;
        select used into current_used from lcp.budget_usage
            where budget_id = ids[i] and period_start = periods[i] for update;
        select hard_limit into limit_value from lcp.budgets where id = ids[i];
        if limit_value is not null then
            select coalesce(sum(amount), 0) into current_reserved from lcp.budget_reservations
                where budget_id = ids[i] and period_start = periods[i] and expires_at > now();
            if current_used + current_reserved + greatest(amounts[i], 0) > limit_value then
                delete from lcp.budget_reservations where reservation = res;
                return i;
            end if;
        end if;
        insert into lcp.budget_reservations (reservation, budget_id, period_start, amount, expires_at)
            values (res, ids[i], periods[i], greatest(amounts[i], 0), now() + make_interval(secs => least(ttl_s, 3600)));
    end loop;
    return 0;
end
$$;

-- Replace a reservation with the actual amounts.
create function lcp.settle_budgets(res uuid, ids integer[], periods timestamptz[], actual numeric[])
returns void language plpgsql security definer set search_path = lcp, pg_temp as $$
declare
    i integer;
begin
    delete from lcp.budget_reservations where reservation = res;
    for i in 1 .. coalesce(array_length(ids, 1), 0) loop
        insert into lcp.budget_usage (budget_id, period_start, used) values (ids[i], periods[i], greatest(actual[i], 0))
            on conflict (budget_id, period_start) do update set used = lcp.budget_usage.used + excluded.used;
    end loop;
end
$$;
"""

GRANTS = """
revoke execute on all functions in schema lcp from public;
grant select on lcp.tenants, lcp.teams, lcp.policies, lcp.budgets, lcp.quality_scores to lcp_gateway;
grant select (id, tenant_id, team_id, name, secret_hash, routes, rpm, revoked_at), update (last_used_at)
    on lcp.api_keys to lcp_gateway;
grant select on lcp.budget_usage, lcp.budget_reservations to lcp_gateway;  -- writes only through the functions
grant select, insert on lcp.budget_alerts to lcp_gateway;
grant insert on lcp.requests, lcp.review_queue, lcp.shadow_results to lcp_gateway;
grant select (tenant_id, model_served, latency_ms, at, status) on lcp.requests to lcp_gateway;
grant select, insert, delete on lcp.cache_entries to lcp_gateway;
grant update (hits) on lcp.cache_entries to lcp_gateway;
grant select, insert, update, delete on lcp.idempotency to lcp_gateway;
grant insert on lcp.audit_events to lcp_gateway;
grant usage on sequence lcp.review_queue_id_seq, lcp.shadow_results_id_seq, lcp.cache_entries_id_seq to lcp_gateway;
grant execute on function lcp.reserve_budgets(uuid, integer[], timestamptz[], numeric[], integer),
    lcp.settle_budgets(uuid, integer[], timestamptz[], numeric[]) to lcp_gateway;

grant select on all tables in schema lcp to lcp_admin;
grant insert, update on lcp.tenants, lcp.teams, lcp.api_keys, lcp.policies, lcp.budgets to lcp_admin;
grant update (status, decided_by, decided_at, note) on lcp.review_queue to lcp_admin;
grant delete on lcp.cache_entries to lcp_admin;
grant insert on lcp.audit_events, lcp.quality_scores to lcp_admin;
grant usage on sequence lcp.budgets_id_seq to lcp_admin;
grant execute on function lcp.audit_canonical(lcp.audit_events) to lcp_admin, lcp_gateway;
revoke all on lcp.audit_head from public;
"""


def upgrade() -> None:
    op.execute(SCHEMA)
    op.execute(GRANTS)


def downgrade() -> None:
    op.execute("drop schema lcp cascade")
