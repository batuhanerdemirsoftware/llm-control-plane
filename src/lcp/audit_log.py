"""Verify the hash-chained audit log: recompute every event's hash in order.

An edited or deleted event in the middle breaks the chain at the next event. Deleting the newest events leaves
a shorter chain that still verifies; `audit_head` (written only by the trigger) keeps the last sequence number
and hash, so a mismatch between the head and the last event shows that too.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import psycopg

GENESIS = "0" * 64
_ROWS = (
    "select seq, prev_hash, hash, concat_ws('|', seq::text, "
    "to_char(at at time zone 'UTC', 'YYYY-MM-DD\"T\"HH24:MI:SS.US\"Z\"'), coalesce(tenant_id, ''), "
    "actor, kind, action, "
    "coalesce(request_id::text, ''), detail::text) as body from lcp.audit_events where seq > %s order by seq limit 5000"
)


@dataclass(frozen=True)
class ChainResult:
    """The outcome of a verification."""

    ok: bool
    events: int
    first_bad_seq: int | None
    message: str


def verify_rows(rows: list[tuple[int, str, str, str]], prev: str = GENESIS) -> tuple[int | None, str]:
    """Check (seq, prev_hash, hash, canonical body) rows in order; the first bad seq (or None) and the last hash."""
    for seq, prev_hash, digest, body in rows:
        expected = hashlib.sha256(f"{body}|{prev}".encode()).hexdigest()
        if prev_hash != prev or digest != expected:
            return seq, prev
        prev = digest
    return None, prev


def verify_chain(conninfo: str) -> ChainResult:
    """Verify the whole log (read-only)."""
    count = 0
    last_seq = 0
    prev = GENESIS
    with psycopg.connect(conninfo.replace("postgresql+psycopg://", "postgresql://")) as conn:
        while True:
            rows = [(r[0], r[1], r[2], r[3]) for r in conn.execute(_ROWS, (last_seq,)).fetchall()]
            if not rows:
                break
            bad, prev = verify_rows(rows, prev)
            if bad is not None:
                return ChainResult(False, count, bad, f"chain broken at event {bad}")
            count += len(rows)
            last_seq = rows[-1][0]
        head = conn.execute("select seq, hash from lcp.audit_head").fetchone()
    if head is not None and (head[0] != last_seq or head[1] != prev):
        return ChainResult(
            False, count, last_seq, f"the newest events are missing: head is event {head[0]}, log ends at {last_seq}"
        )
    return ChainResult(True, count, None, f"audit chain intact: {count} events, head {prev[:16]}")
