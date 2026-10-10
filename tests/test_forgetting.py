from __future__ import annotations

import pytest

from meniscus.event_intake import ingest_event
from meniscus.exceptions import RetractionError
from meniscus.forgetting import (
    list_retractions,
    purge_event,
    resolve_forget_candidates,
    tombstone_event,
    undo_tombstone,
)
from meniscus.meniscus_types import ExtractionStatus, RetractionKind, RetractionState


def _make_event(conn, content, timestamp="2026-01-05T12:00:00+00:00", source="test"):
    (event_id,) = ingest_event(conn, content, source, timestamp=timestamp)
    conn.execute(
        "UPDATE events SET extraction_status = ? WHERE id = ?",
        (ExtractionStatus.COMPLETED, event_id),
    )
    conn.commit()
    return event_id


def _add_fact(conn, event_id, text):
    extraction_id = int(
        conn.execute(
            "INSERT INTO extractions (event_id, provider, model, prompt_version, extracted_at) "
            "VALUES (?, 'p', 'm', 'v', '2026-01-05T12:00:00+00:00')",
            (event_id,),
        ).lastrowid
    )
    fact_id = int(
        conn.execute(
            "INSERT INTO facts (event_id, extraction_id, text, position, created_at) "
            "VALUES (?, ?, ?, 0, '2026-01-05T12:00:00+00:00')",
            (event_id, extraction_id, text),
        ).lastrowid
    )
    conn.commit()
    return fact_id


def _state(conn, event_id):
    return conn.execute(
        "SELECT retraction_state FROM events WHERE id = ?", (event_id,)
    ).fetchone()["retraction_state"]


def test_tombstone_records_uid_and_flips_state(conn):
    event_id = _make_event(conn, "we chose postgres over mysql")
    tombstone_event(conn, event_id, reason="junk")
    assert _state(conn, event_id) == RetractionState.TOMBSTONED
    row = conn.execute("SELECT * FROM retractions").fetchone()
    assert row["event_id"] == event_id
    assert row["kind"] == RetractionKind.TOMBSTONE
    assert row["reason"] == "junk"
    uid = conn.execute("SELECT uid FROM events WHERE id = ?", (event_id,)).fetchone()["uid"]
    assert row["event_uid"] == uid


def test_tombstone_twice_raises(conn):
    event_id = _make_event(conn, "note")
    tombstone_event(conn, event_id)
    with pytest.raises(RetractionError):
        tombstone_event(conn, event_id)


def test_tombstone_missing_event_raises(conn):
    with pytest.raises(RetractionError):
        tombstone_event(conn, 999)


def test_undo_restores_and_appends_row(conn):
    event_id = _make_event(conn, "note")
    tombstone_event(conn, event_id)
    undo_tombstone(conn, event_id)
    assert _state(conn, event_id) == RetractionState.ACTIVE
    kinds = [r["kind"] for r in conn.execute("SELECT kind FROM retractions ORDER BY id")]
    assert kinds == [RetractionKind.TOMBSTONE, RetractionKind.UNDO]


def test_undo_of_active_event_raises(conn):
    event_id = _make_event(conn, "note")
    with pytest.raises(RetractionError):
        undo_tombstone(conn, event_id)


def test_purge_destroys_content_and_derived_rows_but_keeps_stub(conn):
    event_id = _make_event(conn, "AKIA-fake secret event body")
    fact_id = _add_fact(conn, event_id, "a distilled fact")
    before = conn.execute(
        "SELECT content_hash, uid, source, timestamp, source_id FROM events WHERE id = ?",
        (event_id,),
    ).fetchone()
    purge_event(conn, event_id, reason="secret")
    stub = conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
    assert stub["content"] == ""
    assert stub["retraction_state"] == RetractionState.PURGED
    assert stub["content_hash"] == before["content_hash"]
    assert stub["uid"] == before["uid"]
    assert conn.execute("SELECT COUNT(*) FROM facts WHERE event_id = ?", (event_id,)).fetchone()[0] == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM fact_entity_edges WHERE fact_id = ?", (fact_id,)
    ).fetchone()[0] == 0
    # the facts_fts delete-trigger removed the index entry
    assert conn.execute(
        "SELECT COUNT(*) FROM facts_fts WHERE facts_fts MATCH ?", ("distilled",)
    ).fetchone()[0] == 0
    # provenance rows survive (they carry no content)
    assert conn.execute(
        "SELECT COUNT(*) FROM extractions WHERE event_id = ?", (event_id,)
    ).fetchone()[0] == 1


def test_purge_preserves_dedup(conn):
    content = "the same secret-bearing chunk"
    event_id = _make_event(conn, content)
    purge_event(conn, event_id)
    assert ingest_event(conn, content, "test", timestamp="2026-01-05T12:00:00+00:00") == []


def test_purge_is_terminal(conn):
    event_id = _make_event(conn, "note")
    purge_event(conn, event_id)
    with pytest.raises(RetractionError):
        undo_tombstone(conn, event_id)
    with pytest.raises(RetractionError):
        tombstone_event(conn, event_id)
    with pytest.raises(RetractionError):
        purge_event(conn, event_id)


def test_purge_of_tombstoned_event_is_allowed(conn):
    event_id = _make_event(conn, "note")
    tombstone_event(conn, event_id)
    purge_event(conn, event_id)
    assert _state(conn, event_id) == RetractionState.PURGED


def test_list_retractions_newest_first(conn):
    a = _make_event(conn, "first")
    b = _make_event(conn, "second")
    tombstone_event(conn, a)
    tombstone_event(conn, b)
    rows = list_retractions(conn)
    assert [r["event_id"] for r in rows] == [b, a]


def test_resolve_forget_candidates_collapses_to_distinct_events(conn):
    a = _make_event(conn, "talked about kubernetes ingress", "2026-01-05T12:00:00+00:00")
    _add_fact(conn, a, "debugged the kubernetes ingress controller")
    _add_fact(conn, a, "kubernetes ingress needed a TLS cert")
    b = _make_event(conn, "unrelated gardening note", "2026-01-06T12:00:00+00:00")
    _add_fact(conn, b, "planted tomatoes in the garden")
    candidates = resolve_forget_candidates(conn, "kubernetes ingress")
    ids = [c.event_id for c in candidates]
    assert ids.count(a) == 1
    assert b not in ids
    assert candidates[0].snippet.startswith("talked about kubernetes")


def test_purge_deletes_embeddings_when_vec_available(conn):
    sqlite_vec = pytest.importorskip("sqlite_vec")
    import struct

    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS fact_embeddings "
        "USING vec0(fact_id INTEGER PRIMARY KEY, embedding float[4] distance_metric=cosine)"
    )
    event_id = _make_event(conn, "embedded secret event")
    fact_id = _add_fact(conn, event_id, "an embedded fact")
    conn.execute(
        "INSERT INTO fact_embeddings (fact_id, embedding) VALUES (?, ?)",
        (fact_id, struct.pack("4f", 0.1, 0.2, 0.3, 0.4)),
    )
    conn.commit()
    purge_event(conn, event_id)
    assert conn.execute(
        "SELECT COUNT(*) FROM fact_embeddings WHERE fact_id = ?", (fact_id,)
    ).fetchone()[0] == 0


from meniscus.fact_retrieval import episode, get_event, recent_facts, retrieve, search_facts


def _fact_setup(conn):
    a = _make_event(conn, "we migrated the auth service to oauth", "2026-01-05T12:00:00+00:00")
    fa = _add_fact(conn, a, "migrated the auth service to oauth tokens")
    b = _make_event(conn, "auth retro notes", "2026-01-05T12:10:00+00:00")
    fb = _add_fact(conn, b, "the oauth migration retro went well")
    return a, fa, b, fb


def test_tombstone_hides_from_search_and_retrieve(conn):
    a, _fa, b, _fb = _fact_setup(conn)
    tombstone_event(conn, a)
    assert {f.event_id for f in search_facts(conn, text="oauth")} == {b}
    assert {u.event_id for u in retrieve(conn, text="oauth")} == {b}


def test_tombstone_hides_from_recent_facts(conn):
    a, _fa, b, _fb = _fact_setup(conn)
    tombstone_event(conn, a)
    assert {f.event_id for f in recent_facts(conn)} == {b}


def test_tombstone_hides_from_get_event(conn):
    a, _fa, _b, _fb = _fact_setup(conn)
    tombstone_event(conn, a)
    assert get_event(conn, a) is None


def test_tombstone_hides_from_episode_reconstruction(conn):
    a, _fa, b, _fb = _fact_setup(conn)
    tombstone_event(conn, a)
    episodes = episode(conn, at="2026-01-05T12:10:00+00:00")
    event_ids = {ev.event_id for ep in episodes for ev in ep.events}
    assert a not in event_ids
    assert b in event_ids


def test_undo_restores_every_read_path(conn):
    a, _fa, _b, _fb = _fact_setup(conn)
    tombstone_event(conn, a)
    undo_tombstone(conn, a)
    assert a in {f.event_id for f in search_facts(conn, text="oauth")}
    assert get_event(conn, a) is not None


def test_entity_door_excludes_tombstoned(conn):
    a, fa, _b, _fb = _fact_setup(conn)
    conn.execute(
        "INSERT INTO entities (canonical_name, normalized_form, created_at) "
        "VALUES ('OAuth', 'oauth', '2026-01-05T12:00:00+00:00')"
    )
    entity_id = int(conn.execute("SELECT id FROM entities").fetchone()["id"])
    conn.execute(
        "INSERT INTO fact_entity_edges (fact_id, entity_id) VALUES (?, ?)", (fa, entity_id)
    )
    conn.commit()
    tombstone_event(conn, a)
    assert search_facts(conn, entity="OAuth") == []


def test_purged_event_invisible_to_reads(conn):
    a, _fa, _b, _fb = _fact_setup(conn)
    purge_event(conn, a)
    assert get_event(conn, a) is None
    assert a not in {f.event_id for f in recent_facts(conn)}


def test_pipeline_skips_tombstoned_pending_events(conn):
    (event_id,) = ingest_event(conn, "pending secret turn", "test")
    tombstone_event(conn, event_id)

    from meniscus.pipeline import process_pending_events

    class ExplodingModel:
        def generate_structured(self, prompt, response_model):  # pragma: no cover
            raise AssertionError("a tombstoned pending event must never reach the model")

    assert process_pending_events(conn, ExplodingModel(), None) == []
