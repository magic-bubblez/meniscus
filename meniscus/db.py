"""SQLite connection and schema management."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Generator

from meniscus.config import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_DISABLED,
    EMBEDDING_PROVIDER,
)
from meniscus.exceptions import (
    DatabaseError,
    EmbeddingBackendUnavailableError,
    EmbeddingDimensionMismatchError,
)
from meniscus.home import DATABASE_FILENAME
from meniscus.identity import extraction_uid, fact_uid

_VECTOR_MARKER = "-- VECTOR SEARCH"
_SCHEMA_VERSION_KEY = "schema_version"
_EMBEDDING_DIMENSIONS_KEY = "embedding_dimensions"
_UID_COLUMN = "uid"
_UID_TABLES: tuple[str, ...] = ("events", "extractions", "facts")
_BACKUP_TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"
_BACKUP_NAME_TEMPLATE = "{name}.pre-migration-v{version}.{stamp}.bak"


def get_db_path() -> Path:
    """Resolve the database path inside the active Meniscus home."""

    override = os.environ.get("MENISCUS_DB_PATH")
    if override:
        path = Path(override).expanduser().resolve()
    else:
        from meniscus.home import MENISCUS_HOME

        path = MENISCUS_HOME / DATABASE_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Create and configure a SQLite connection."""

    path = db_path if db_path is not None else get_db_path()
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    # Wait up to 5s for the single writer lock instead of erroring immediately —
    # lets a fast log write and the background processor coexist (WAL = 1 writer).
    conn.execute("PRAGMA busy_timeout=5000")
    conn.row_factory = sqlite3.Row
    return conn


def _find_schema() -> Path:
    """Locate schema.sql in installed-package or source-tree layout."""

    candidates = [
        Path(__file__).parent / "schema.sql",
        Path(__file__).parent.parent / "schema.sql",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise DatabaseError("schema.sql not found")


def _split_schema(schema_sql: str) -> tuple[str, str]:
    """Split schema into non-vector and vector sections."""

    if _VECTOR_MARKER not in schema_sql:
        raise DatabaseError("schema.sql missing VECTOR SEARCH marker")
    main_schema, vector_tail = schema_sql.split(_VECTOR_MARKER, 1)
    return main_schema, vector_tail


def init_db(conn: sqlite3.Connection) -> None:
    """Initialize schema and validate embedding backend/dimension invariants."""

    _validate_known_provider_dimension_config()

    schema_path = _find_schema()
    try:
        schema_sql = schema_path.read_text()
    except OSError as exc:
        raise DatabaseError(f"Could not read schema.sql: {exc}") from exc

    schema_sql = schema_sql.replace(
        "{EMBEDDING_DIMENSIONS}", str(EMBEDDING_DIMENSIONS)
    )
    main_schema, vector_schema = _split_schema(schema_sql)

    try:
        conn.executescript(main_schema)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        _migrate_schema(conn)
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to initialize schema: {exc}") from exc

    if EMBEDDING_PROVIDER != EMBEDDING_DISABLED:
        try:
            import sqlite_vec

            # Loadable extensions are disabled on a fresh connection; enable them
            # before loading sqlite-vec, then re-disable so nothing else can load
            # arbitrary extensions. (AttributeError here means this Python's
            # sqlite3 was built without extension support — also a real failure.)
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
        except Exception as exc:
            raise EmbeddingBackendUnavailableError(
                f"Embedding provider {EMBEDDING_PROVIDER!r} is configured but "
                "the sqlite-vec extension could not be loaded. Install "
                f'sqlite-vec, or set EMBEDDING_PROVIDER="{EMBEDDING_DISABLED}" to run in the '
                "deliberate disabled mode."
            ) from exc

        try:
            conn.executescript(_VECTOR_MARKER + vector_schema)
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to initialize vector schema: {exc}") from exc

    _validate_or_record_embedding_dimensions(conn)


def _migration_001_drop_events_fts(conn: sqlite3.Connection) -> None:
    """Remove the raw-event full-text index left behind by pre-facts-only databases.

    Older Meniscus databases indexed raw events in ``events_fts``.  The
    facts-only schema removed that virtual table and its triggers, but
    ``CREATE ... IF NOT EXISTS`` can only add to an existing database — it
    never removes what a newer schema dropped.  A database whose ``events_fts``
    table was removed while its triggers survived stays readable while every
    new event insert fails with ``no such table: main.events_fts``.

    The raw events themselves are untouched; only the obsolete index and its
    write hooks are removed.  Facts continue to be indexed by the current
    ``facts_fts`` triggers declared in ``schema.sql``.
    """

    conn.execute("DROP TRIGGER IF EXISTS events_fts_insert")
    conn.execute("DROP TRIGGER IF EXISTS events_fts_delete")
    conn.execute("DROP TABLE IF EXISTS events_fts")


# Ordered migrations that converge an existing database on the current schema.
# Append a new (version, migration) pair — never renumber or edit a shipped one —
# and raise SCHEMA_VERSION to match.
def _migration_002_content_derived_uids(conn: sqlite3.Connection) -> None:
    """Give events, extractions, and facts a content-derived global identity.

    Integer rowid PKs are device-local and collide when two replicas merge;
    the ``uid`` column (hex SHA-256 over the record's identity tuple — see
    ``meniscus/identity.py``) is the merge/export identity.  Integer PKs stay:
    they remain the internal FK keys and are required by facts_fts
    (content_rowid='id') and fact_embeddings (fact_id).

    Idempotent: skips the ADD COLUMN when schema.sql already declared the
    column (fresh databases), backfills only NULL uids, and creates the
    unique indexes with IF NOT EXISTS.
    """

    for table in _UID_TABLES:
        columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if _UID_COLUMN not in columns:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {_UID_COLUMN} TEXT")

    # Events: identity IS the existing unique content hash.
    conn.execute("UPDATE events SET uid = content_hash WHERE uid IS NULL")

    # Extractions: hash of (event uid, provider, model, prompt_version, extracted_at).
    extraction_rows = conn.execute(
        "SELECT x.id, e.uid AS event_uid, x.provider, x.model, "
        "x.prompt_version, x.extracted_at "
        "FROM extractions x JOIN events e ON e.id = x.event_id "
        "WHERE x.uid IS NULL"
    ).fetchall()
    conn.executemany(
        "UPDATE extractions SET uid = ? WHERE id = ?",
        (
            (
                extraction_uid(
                    row["event_uid"],
                    row["provider"],
                    row["model"],
                    row["prompt_version"],
                    row["extracted_at"],
                ),
                row["id"],
            )
            for row in extraction_rows
        ),
    )

    # Facts: hash of (extraction uid, position, text).
    fact_rows = conn.execute(
        "SELECT f.id, x.uid AS extraction_uid, f.position, f.text "
        "FROM facts f JOIN extractions x ON x.id = f.extraction_id "
        "WHERE f.uid IS NULL"
    ).fetchall()
    conn.executemany(
        "UPDATE facts SET uid = ? WHERE id = ?",
        (
            (fact_uid(row["extraction_uid"], row["position"], row["text"]), row["id"])
            for row in fact_rows
        ),
    )

    # Verify before locking in the unique indexes: every row has a uid and no
    # two rows share one.  A failure raises and rolls back the whole migration
    # transaction — the database is untouched and the pre-migration backup stands.
    for table in _UID_TABLES:
        null_count = conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE {_UID_COLUMN} IS NULL"
        ).fetchone()[0]
        if null_count:
            raise DatabaseError(
                f"uid migration failed: {null_count} {table} row(s) left without a uid"
            )
        duplicate = conn.execute(
            f"SELECT {_UID_COLUMN} FROM {table} "
            f"GROUP BY {_UID_COLUMN} HAVING COUNT(*) > 1 LIMIT 1"
        ).fetchone()
        if duplicate is not None:
            raise DatabaseError(
                f"uid migration failed: duplicate uid in {table}: {duplicate[0]} — "
                "two rows share an identity tuple; resolve manually before migrating"
            )

    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_events_uid ON events(uid)")
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_extractions_uid ON extractions(uid)"
    )
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_facts_uid ON facts(uid)")


def _migration_003_add_retractions(conn: sqlite3.Connection) -> None:
    """Add the denormalized visibility column behind the forget ledger.

    ``CREATE TABLE IF NOT EXISTS`` in schema.sql creates the ``retractions``
    table on any database, but cannot add a column to an existing ``events``
    table.  All pre-existing events are visible (``active``) by definition — no
    retraction has ever been recorded against them.  The index is created here
    rather than in schema.sql because schema.sql runs before migrations, when
    the column may not exist yet.
    """

    columns = {row[1] for row in conn.execute("PRAGMA table_info(events)").fetchall()}
    if "retraction_state" not in columns:
        conn.execute(
            "ALTER TABLE events ADD COLUMN retraction_state TEXT NOT NULL DEFAULT 'active'"
        )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_events_retraction_state "
        "ON events(retraction_state)"
    )


_MIGRATIONS: tuple[tuple[int, Callable[[sqlite3.Connection], None]], ...] = (
    (1, _migration_001_drop_events_fts),
    (2, _migration_002_content_derived_uids),
    (3, _migration_003_add_retractions),
)

SCHEMA_VERSION = max(version for version, _ in _MIGRATIONS)


def _database_file(conn: sqlite3.Connection) -> Path | None:
    """The on-disk file behind the main database, or None (e.g. :memory:)."""

    row = conn.execute("PRAGMA database_list").fetchone()
    file_path = row["file"] if row is not None else ""
    return Path(file_path) if file_path else None


def _backup_before_migration(conn: sqlite3.Connection, current_version: int) -> Path | None:
    """Snapshot the database file before migrating; None when there is nothing to lose.

    Uses the SQLite online backup API, which is WAL-safe — a plain file copy of
    the .db would miss pages still living in the -wal file.  Fresh databases
    (no events yet) are not backed up: every first init would otherwise litter
    a .bak alongside each new database, including in tests.
    """

    path = _database_file(conn)
    if path is None or not path.exists():
        return None
    has_events = conn.execute("SELECT EXISTS(SELECT 1 FROM events)").fetchone()[0]
    if not has_events:
        return None

    stamp = datetime.now(timezone.utc).strftime(_BACKUP_TIMESTAMP_FORMAT)
    backup_path = path.with_name(
        _BACKUP_NAME_TEMPLATE.format(name=path.name, version=current_version, stamp=stamp)
    )
    destination = sqlite3.connect(str(backup_path))
    try:
        conn.backup(destination)
    finally:
        destination.close()
    return backup_path


def _migrate_schema(conn: sqlite3.Connection) -> None:
    """Run every migration newer than the database's recorded schema version."""

    row = conn.execute(
        "SELECT value FROM meta WHERE key = ?", (_SCHEMA_VERSION_KEY,)
    ).fetchone()
    try:
        current = int(row[0]) if row is not None else 0
    except (TypeError, ValueError):
        current = 0

    if current >= SCHEMA_VERSION:
        return

    _backup_before_migration(conn, current)

    # SQLite makes DDL transactional, so a partially applied migration set can
    # never be recorded as complete.
    with transactional(conn) as txn:
        for version, migration in _MIGRATIONS:
            if version > current:
                migration(txn)
        txn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (_SCHEMA_VERSION_KEY, str(SCHEMA_VERSION)),
        )


def _validate_or_record_embedding_dimensions(conn: sqlite3.Connection) -> None:
    row = conn.execute(
        "SELECT value FROM meta WHERE key = ?", (_EMBEDDING_DIMENSIONS_KEY,)
    ).fetchone()
    if row is None:
        with transactional(conn) as txn:
            txn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                (_EMBEDDING_DIMENSIONS_KEY, str(EMBEDDING_DIMENSIONS)),
            )
        return

    stored = int(row["value"])
    if stored != EMBEDDING_DIMENSIONS:
        raise EmbeddingDimensionMismatchError(
            "Embedding dimension mismatch: config "
            f"EMBEDDING_DIMENSIONS={EMBEDDING_DIMENSIONS} but database was "
            f"created with {stored}. Recreate the database."
        )


def _validate_known_provider_dimension_config() -> None:
    """Fail before schema creation for built-in provider/config mismatches."""

    if EMBEDDING_PROVIDER == "local" and EMBEDDING_DIMENSIONS != 768:
        raise EmbeddingDimensionMismatchError(
            "Embedding provider 'local' (bge-base) produces 768-dimensional vectors, "
            f"but EMBEDDING_DIMENSIONS is {EMBEDDING_DIMENSIONS}. Set "
            "EMBEDDING_DIMENSIONS=768 before initializing the database."
        )


@contextmanager
def transactional(conn: sqlite3.Connection) -> Generator[sqlite3.Connection, None, None]:
    """Execute a block in an explicit transaction."""

    conn.execute("BEGIN")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
