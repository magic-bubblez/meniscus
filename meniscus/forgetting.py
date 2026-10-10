"""Operator-surface forgetting: tombstone, purge, undo over the append-only ledger.

The ``retractions`` table is the audit truth; ``events.retraction_state`` is the
denormalized current state every read path filters on. Both are written in one
transaction so they can never disagree. Purge is the owner's single sovereign
exception to append-only: it destroys an event's content and derived rows while
keeping a hash-only stub so the source stream's sequence and the dedup property
(``content_hash``/``uid``) survive.

Forgetting is operator-surface only. It is never exposed as an MCP tool.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone

from meniscus import config
from meniscus.db import transactional
from meniscus.embedding_interface import EmbeddingInterface
from meniscus.exceptions import ModelUnavailableError, RetractionError
from meniscus.fact_retrieval import search_facts
from meniscus.meniscus_types import RetractionKind, RetractionState

# What a purged event's content is replaced with: the stub keeps identity
# (id, uid, content_hash, source, timestamp, source_id) and nothing readable.
PURGED_CONTENT_SENTINEL = ""

_CANDIDATE_SNIPPET_CHARS = 80


@dataclass(frozen=True)
class ForgetCandidate:
    """One source event offered for forgetting, resolved from a phrase."""

    event_id: int
    timestamp: str
    source: str
    snippet: str
    state: RetractionState


def _event_row(conn: sqlite3.Connection, event_id: int) -> sqlite3.Row:
    row = conn.execute(
        "SELECT id, uid, retraction_state FROM events WHERE id = ?", (event_id,)
    ).fetchone()
    if row is None:
        raise RetractionError(f"Event {event_id} not found.")
    return row


def _append_retraction(
    txn: sqlite3.Connection,
    row: sqlite3.Row,
    kind: RetractionKind,
    reason: str | None,
) -> None:
    txn.execute(
        "INSERT INTO retractions (event_id, event_uid, kind, reason, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (
            int(row["id"]),
            row["uid"],
            kind,
            reason,
            datetime.now(timezone.utc).isoformat(),
        ),
    )


def _require_state(row: sqlite3.Row, *allowed: RetractionState) -> RetractionState:
    state = RetractionState(row["retraction_state"])
    if state is RetractionState.PURGED:
        raise RetractionError(
            f"Event {int(row['id'])} is purged; a purge is terminal and cannot change."
        )
    if state not in allowed:
        raise RetractionError(
            f"Event {int(row['id'])} is {state}; expected {', '.join(allowed)}."
        )
    return state


def tombstone_event(
    conn: sqlite3.Connection, event_id: int, reason: str | None = None
) -> None:
    """Hide an event and everything derived from it, reversibly."""

    row = _event_row(conn, event_id)
    _require_state(row, RetractionState.ACTIVE)
    with transactional(conn) as txn:
        _append_retraction(txn, row, RetractionKind.TOMBSTONE, reason)
        txn.execute(
            "UPDATE events SET retraction_state = ? WHERE id = ?",
            (RetractionState.TOMBSTONED, event_id),
        )


def undo_tombstone(
    conn: sqlite3.Connection, event_id: int, reason: str | None = None
) -> None:
    """Lift a tombstone: append an undo retraction and restore visibility."""

    row = _event_row(conn, event_id)
    _require_state(row, RetractionState.TOMBSTONED)
    with transactional(conn) as txn:
        _append_retraction(txn, row, RetractionKind.UNDO, reason)
        txn.execute(
            "UPDATE events SET retraction_state = ? WHERE id = ?",
            (RetractionState.ACTIVE, event_id),
        )


def purge_event(
    conn: sqlite3.Connection, event_id: int, reason: str | None = None
) -> None:
    """Destroy an event's content and derived rows; keep a hash-only stub.

    Irreversible. Cascades: fact_embeddings (if the vec0 table exists),
    fact_entity_edges, facts (the facts_fts delete-trigger cleans the FTS
    index). The stub keeps content_hash/uid so re-ingesting the same content
    dedups instead of resurrecting the secret.
    """

    row = _event_row(conn, event_id)
    _require_state(row, RetractionState.ACTIVE, RetractionState.TOMBSTONED)
    fact_ids = [
        int(r["id"])
        for r in conn.execute(
            "SELECT id FROM facts WHERE event_id = ?", (event_id,)
        ).fetchall()
    ]
    with transactional(conn) as txn:
        if fact_ids:
            placeholders = ",".join("?" for _ in fact_ids)
            if _fact_embeddings_table_exists(txn):
                txn.execute(
                    f"DELETE FROM fact_embeddings WHERE fact_id IN ({placeholders})",
                    fact_ids,
                )
            txn.execute(
                f"DELETE FROM fact_entity_edges WHERE fact_id IN ({placeholders})",
                fact_ids,
            )
            txn.execute("DELETE FROM facts WHERE event_id = ?", (event_id,))
        _append_retraction(txn, row, RetractionKind.PURGE, reason)
        txn.execute(
            "UPDATE events SET content = ?, retraction_state = ? WHERE id = ?",
            (PURGED_CONTENT_SENTINEL, RetractionState.PURGED, event_id),
        )


def _fact_embeddings_table_exists(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'fact_embeddings'"
    ).fetchone()
    return row is not None


def list_retractions(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Every retraction, newest first, with each event's current state."""

    return conn.execute(
        "SELECT r.id, r.event_id, r.event_uid, r.kind, r.reason, r.created_at, "
        "e.retraction_state, e.source, e.timestamp "
        "FROM retractions r JOIN events e ON e.id = r.event_id "
        "ORDER BY r.id DESC"
    ).fetchall()


def resolve_forget_candidates(
    conn: sqlite3.Connection,
    phrase: str,
    embedding_model: EmbeddingInterface | None = None,
    limit: int = config.RETRIEVAL_DEFAULT_LIMIT,
) -> list[ForgetCandidate]:
    """Deterministically resolve a phrase to distinct source events.

    Reuses the existing three-door fact search (no LLM, no neighbours) and
    collapses matched facts to their distinct source events, best match first.
    """

    query_embedding: list[float] | None = None
    if embedding_model is not None:
        try:
            query_embedding = embedding_model.embed_query(phrase)
        except ModelUnavailableError:
            query_embedding = None

    facts = search_facts(conn, text=phrase, limit=limit, query_embedding=query_embedding)
    candidates: list[ForgetCandidate] = []
    seen: set[int] = set()
    for fact in facts:
        if fact.event_id in seen:
            continue
        seen.add(fact.event_id)
        row = conn.execute(
            "SELECT id, timestamp, source, content, retraction_state "
            "FROM events WHERE id = ?",
            (fact.event_id,),
        ).fetchone()
        if row is None:
            continue
        snippet = row["content"][:_CANDIDATE_SNIPPET_CHARS].replace("\n", " ")
        candidates.append(
            ForgetCandidate(
                event_id=int(row["id"]),
                timestamp=row["timestamp"],
                source=row["source"],
                snippet=snippet,
                state=RetractionState(row["retraction_state"]),
            )
        )
    return candidates
