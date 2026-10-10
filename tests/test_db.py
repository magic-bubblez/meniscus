from __future__ import annotations

import sqlite3

import pytest

from meniscus import db
from meniscus.exceptions import (
    EmbeddingBackendUnavailableError,
    EmbeddingDimensionMismatchError,
)


def test_get_db_path_env_override(tmp_path, monkeypatch):
    path = tmp_path / "nested" / "meniscus.db"
    monkeypatch.setenv("MENISCUS_DB_PATH", str(path))

    resolved = db.get_db_path()

    assert resolved == path.resolve()
    assert resolved.parent.exists()


def test_get_connection_wal_mode(db_path, monkeypatch):
    monkeypatch.setattr(db, "EMBEDDING_PROVIDER", "none")
    conn = db.get_connection(db_path)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    finally:
        conn.close()


def test_get_connection_foreign_keys_on(conn):
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_get_connection_row_factory(conn):
    conn.execute(
        "INSERT INTO events (source, content, timestamp, content_hash) "
        "VALUES ('test', 'content', '2026-01-01T00:00:00+00:00', 'hash-row')"
    )
    row = conn.execute("SELECT id FROM events WHERE content_hash = 'hash-row'").fetchone()
    assert row["id"] == 1


def test_init_db_creates_all_tables(conn):
    expected = {
        "events",
        "entities",
        "entity_aliases",
        "extractions",
        "facts",
        "fact_entity_edges",
        "facts_fts",
        "meta",
    }
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table', 'virtual table')"
    ).fetchall()
    names = {row["name"] for row in rows}
    assert expected <= names


def test_init_db_creates_all_indexes(conn):
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'").fetchall()
    names = {row["name"] for row in rows}
    assert {
        "idx_events_extraction_status",
        "idx_events_content_hash",
        "idx_events_timestamp",
        "idx_events_source_id",
        "idx_entities_normalized_form",
        "idx_entity_aliases_normalized_form",
        "idx_facts_event_id",
        "idx_fact_entity_edges_entity_id",
    } <= names


def test_init_db_idempotent(conn):
    db.init_db(conn)
    count = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    assert count == 0


def _make_legacy_events_fts(conn, *, drop_table: bool) -> None:
    """Recreate a pre-facts-only database: events indexed by an events_fts table."""

    conn.executescript(
        """
        CREATE VIRTUAL TABLE events_fts USING fts5(content);
        CREATE TRIGGER events_fts_insert AFTER INSERT ON events BEGIN
            INSERT INTO events_fts(rowid, content) VALUES (new.id, new.content);
        END;
        CREATE TRIGGER events_fts_delete AFTER DELETE ON events BEGIN
            INSERT INTO events_fts(events_fts, rowid, content)
                VALUES('delete', old.id, old.content);
        END;
        """
    )
    conn.execute("DELETE FROM meta WHERE key = 'schema_version'")
    if drop_table:
        conn.execute("DROP TABLE events_fts")


def _events_fts_objects(conn) -> list[str]:
    return [
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE name LIKE 'events_fts%'"
        )
    ]


def test_dangling_events_fts_triggers_break_inserts(conn):
    """The failure the migration exists to repair, so the fix cannot silently rot."""

    _make_legacy_events_fts(conn, drop_table=True)

    with pytest.raises(sqlite3.OperationalError, match="events_fts"):
        conn.execute(
            "INSERT INTO events (source, content, timestamp, content_hash) "
            "VALUES ('test', 'content', '2026-01-01T00:00:00+00:00', 'legacy')"
        )


def test_init_db_repairs_dangling_events_fts_triggers(conn):
    _make_legacy_events_fts(conn, drop_table=True)

    db.init_db(conn)

    conn.execute(
        "INSERT INTO events (source, content, timestamp, content_hash) "
        "VALUES ('test', 'content', '2026-01-01T00:00:00+00:00', 'legacy')"
    )
    assert _events_fts_objects(conn) == []


def test_init_db_drops_intact_legacy_events_fts(conn):
    """An untouched legacy index is dead weight once nothing writes to it."""

    _make_legacy_events_fts(conn, drop_table=False)

    db.init_db(conn)

    assert _events_fts_objects(conn) == []


def test_init_db_preserves_events_through_migration(conn):
    conn.execute(
        "INSERT INTO events (source, content, timestamp, content_hash) "
        "VALUES ('test', 'keep me', '2026-01-01T00:00:00+00:00', 'preserved')"
    )
    _make_legacy_events_fts(conn, drop_table=True)

    db.init_db(conn)

    row = conn.execute(
        "SELECT content FROM events WHERE content_hash = 'preserved'"
    ).fetchone()
    assert row[0] == "keep me"


def test_init_db_records_schema_version(conn):
    db.init_db(conn)

    version = conn.execute(
        "SELECT value FROM meta WHERE key = 'schema_version'"
    ).fetchone()[0]
    assert int(version) == db.SCHEMA_VERSION


def test_migrations_skipped_once_recorded(conn, monkeypatch):
    """A database already at the current version must not re-run migrations."""

    db.init_db(conn)

    def fail(_conn):
        raise AssertionError("migration re-ran on an up-to-date database")

    monkeypatch.setattr(db, "_MIGRATIONS", ((1, fail),))
    db.init_db(conn)


def test_transactional_commits_on_success(conn):
    with db.transactional(conn) as txn:
        txn.execute(
            "INSERT INTO entities (canonical_name, normalized_form, created_at) "
            "VALUES ('Python', 'python', '2026-01-01T00:00:00+00:00')"
        )
    assert conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0] == 1


def test_transactional_rolls_back_on_exception(conn):
    with pytest.raises(ValueError):
        with db.transactional(conn) as txn:
            txn.execute(
                "INSERT INTO entities (canonical_name, normalized_form, created_at) "
                "VALUES ('Python', 'python', '2026-01-01T00:00:00+00:00')"
            )
            raise ValueError("boom")
    assert conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0] == 0


def test_unique_constraints(conn):
    conn.execute(
        "INSERT INTO events (source, content, timestamp, content_hash) "
        "VALUES ('test', 'a', '2026-01-01T00:00:00+00:00', 'same')"
    )
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO events (source, content, timestamp, content_hash) "
            "VALUES ('test', 'b', '2026-01-01T00:00:00+00:00', 'same')"
        )


def test_init_db_records_configured_dimension(conn):
    row = conn.execute(
        "SELECT value FROM meta WHERE key = 'embedding_dimensions'"
    ).fetchone()
    assert row["value"] == str(db.EMBEDDING_DIMENSIONS)


def test_init_db_dimension_mismatch_raises(db_path, monkeypatch):
    monkeypatch.setattr(db, "EMBEDDING_PROVIDER", "none")
    monkeypatch.setattr(db, "EMBEDDING_DIMENSIONS", 768)
    conn = db.get_connection(db_path)
    db.init_db(conn)
    conn.close()

    monkeypatch.setattr(db, "EMBEDDING_DIMENSIONS", 384)
    conn = db.get_connection(db_path)
    try:
        with pytest.raises(EmbeddingDimensionMismatchError):
            db.init_db(conn)
    finally:
        conn.close()


def test_init_db_raises_when_provider_configured_and_sqlite_vec_missing(
    db_path, monkeypatch
):
    import sys

    monkeypatch.setattr(db, "EMBEDDING_PROVIDER", "local")
    # Genuinely simulate a missing extension: make `import sqlite_vec` fail.
    monkeypatch.setitem(sys.modules, "sqlite_vec", None)
    conn = db.get_connection(db_path)
    try:
        with pytest.raises(EmbeddingBackendUnavailableError):
            db.init_db(conn)
    finally:
        conn.close()


def test_init_db_skips_vec0_when_provider_none(conn):
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE name = 'fact_embeddings'"
    ).fetchone()
    assert row is None


def test_default_db_path_follows_meniscus_home(tmp_path, monkeypatch):
    from meniscus import home

    monkeypatch.delenv("MENISCUS_DB_PATH", raising=False)
    monkeypatch.setattr(home, "MENISCUS_HOME", tmp_path / "isolated-home")

    assert db.get_db_path() == tmp_path / "isolated-home" / "meniscus.db"


_OLD_SCHEMA = """
CREATE TABLE events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    content TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}',
    extraction_status TEXT NOT NULL DEFAULT 'pending',
    content_hash TEXT NOT NULL,
    source_id TEXT,
    UNIQUE(content_hash)
);
CREATE TABLE entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_name TEXT NOT NULL,
    normalized_form TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);
CREATE TABLE entity_aliases (
    entity_id INTEGER NOT NULL REFERENCES entities(id),
    alias TEXT NOT NULL,
    normalized_form TEXT NOT NULL UNIQUE
);
CREATE TABLE extractions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id INTEGER NOT NULL REFERENCES events(id),
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    extracted_at TEXT NOT NULL
);
CREATE TABLE facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id INTEGER NOT NULL REFERENCES events(id),
    extraction_id INTEGER NOT NULL REFERENCES extractions(id),
    text TEXT NOT NULL,
    position INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE fact_entity_edges (
    fact_id INTEGER NOT NULL REFERENCES facts(id),
    entity_id INTEGER NOT NULL REFERENCES entities(id),
    PRIMARY KEY (fact_id, entity_id)
);
CREATE VIRTUAL TABLE facts_fts USING fts5(text, content='facts', content_rowid='id');
CREATE TRIGGER facts_fts_insert AFTER INSERT ON facts BEGIN
    INSERT INTO facts_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER facts_fts_delete AFTER DELETE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, text) VALUES('delete', old.id, old.text);
END;
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
INSERT INTO meta (key, value) VALUES ('schema_version', '1');
"""


def _build_old_schema_db(path):
    connection = db.get_connection(path)
    connection.executescript(_OLD_SCHEMA)
    connection.execute(
        "INSERT INTO events (source, content, timestamp, content_hash) "
        "VALUES ('cli', 'hello', '2026-01-01T00:00:00+00:00', 'hash-1')"
    )
    connection.execute(
        "INSERT INTO extractions (event_id, provider, model, prompt_version, extracted_at) "
        "VALUES (1, 'openrouter', 'test-model', 'extract-v1', '2026-01-01T00:00:01+00:00')"
    )
    connection.execute(
        "INSERT INTO facts (event_id, extraction_id, text, position, created_at) "
        "VALUES (1, 1, 'fact zero', 0, '2026-01-01T00:00:01+00:00'), "
        "(1, 1, 'fact one', 1, '2026-01-01T00:00:01+00:00')"
    )
    connection.commit()
    connection.close()


def test_migration_002_backfills_content_derived_uids(db_path, monkeypatch):
    from meniscus.identity import extraction_uid, fact_uid

    monkeypatch.setattr(db, "EMBEDDING_PROVIDER", "none")
    _build_old_schema_db(db_path)

    connection = db.get_connection(db_path)
    db.init_db(connection)

    event = connection.execute("SELECT content_hash, uid FROM events").fetchone()
    assert event["uid"] == event["content_hash"]

    run = connection.execute(
        "SELECT uid, provider, model, prompt_version, extracted_at FROM extractions"
    ).fetchone()
    assert run["uid"] == extraction_uid(
        event["uid"], run["provider"], run["model"],
        run["prompt_version"], run["extracted_at"],
    )

    for fact in connection.execute("SELECT uid, position, text FROM facts"):
        assert fact["uid"] == fact_uid(run["uid"], fact["position"], fact["text"])

    for table in ("events", "extractions", "facts"):
        assert connection.execute(
            f"SELECT COUNT(*) FROM {table} WHERE uid IS NULL"
        ).fetchone()[0] == 0
    index_names = {
        row[0]
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type='index'")
    }
    assert {"idx_events_uid", "idx_extractions_uid", "idx_facts_uid"} <= index_names
    assert connection.execute(
        "SELECT value FROM meta WHERE key='schema_version'"
    ).fetchone()[0] == str(db.SCHEMA_VERSION)
    connection.close()


def test_migration_002_backs_up_populated_db_and_is_idempotent(db_path, monkeypatch, tmp_path):
    monkeypatch.setattr(db, "EMBEDDING_PROVIDER", "none")
    _build_old_schema_db(db_path)

    connection = db.get_connection(db_path)
    db.init_db(connection)
    backups = list(tmp_path.glob("*.bak"))
    assert len(backups) == 1  # populated DB was snapshotted before migrating

    # Second init: schema_version is current -> no migration, no second backup.
    db.init_db(connection)
    assert len(list(tmp_path.glob("*.bak"))) == 1

    # The backup is the pre-migration state: openable, rows intact, no uid column.
    backup_conn = sqlite3.connect(backups[0])
    assert backup_conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 2
    backup_cols = {r[1] for r in backup_conn.execute("PRAGMA table_info(facts)")}
    assert "uid" not in backup_cols
    backup_conn.close()
    connection.close()


def test_fresh_db_gets_uids_without_backup_files(db_path, monkeypatch, tmp_path):
    monkeypatch.setattr(db, "EMBEDDING_PROVIDER", "none")
    connection = db.get_connection(db_path)
    db.init_db(connection)
    assert list(tmp_path.glob("*.bak")) == []
    for table in ("events", "extractions", "facts"):
        cols = {r[1] for r in connection.execute(f"PRAGMA table_info({table})")}
        assert "uid" in cols, table
    connection.close()


def test_retraction_schema_present_on_fresh_db(conn):
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(events)").fetchall()}
    assert "retraction_state" in columns
    tables = {
        row["name"]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    }
    assert "retractions" in tables
    conn.execute(
        "INSERT INTO events (source, content, timestamp, content_hash, uid) "
        "VALUES ('t', 'c', '2026-01-05T12:00:00+00:00', 'h1', 'u1')"
    )
    state = conn.execute("SELECT retraction_state FROM events").fetchone()["retraction_state"]
    assert state == "active"


def test_retraction_kind_check_constraint(conn):
    conn.execute(
        "INSERT INTO events (source, content, timestamp, content_hash, uid) "
        "VALUES ('t', 'c', '2026-01-05T12:00:00+00:00', 'h2', 'u2')"
    )
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO retractions (event_id, event_uid, kind, created_at) "
            "VALUES (1, 'u2', 'bogus', '2026-01-05T12:00:00+00:00')"
        )
