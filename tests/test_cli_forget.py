from __future__ import annotations

from click.testing import CliRunner

from meniscus import db
from meniscus.cli.main import cli
from meniscus.event_intake import ingest_event
from meniscus.forgetting import tombstone_event
from meniscus.meniscus_types import ExtractionStatus


def _open_cli_db(tmp_path, monkeypatch):
    path = tmp_path / "cli.db"
    monkeypatch.setattr(db, "EMBEDDING_PROVIDER", "none")
    conn = db.get_connection(path)
    db.init_db(conn)
    return path, conn


def _make_event(conn, content, timestamp="2026-01-05T12:00:00+00:00", source="test"):
    (event_id,) = ingest_event(conn, content, source, timestamp=timestamp)
    conn.execute(
        "UPDATE events SET extraction_status = ? WHERE id = ?",
        (ExtractionStatus.COMPLETED, event_id),
    )
    conn.commit()
    return event_id


def test_list_events_hides_tombstoned(tmp_path, monkeypatch):
    path, conn = _open_cli_db(tmp_path, monkeypatch)
    kept = _make_event(conn, "kept event")
    hidden = _make_event(conn, "hidden event")
    tombstone_event(conn, hidden)
    result = CliRunner().invoke(
        cli, ["list", "events"], env={"MENISCUS_DB_PATH": str(path)}
    )
    assert result.exit_code == 0
    assert "kept event" in result.output
    assert "hidden event" not in result.output
    assert str(kept) in result.output


def test_show_event_hides_tombstoned(tmp_path, monkeypatch):
    path, conn = _open_cli_db(tmp_path, monkeypatch)
    hidden = _make_event(conn, "hidden event")
    tombstone_event(conn, hidden)
    result = CliRunner().invoke(
        cli, ["show", "event", str(hidden)], env={"MENISCUS_DB_PATH": str(path)}
    )
    assert result.exit_code == 1
    assert "forgotten" in result.output


def test_list_forgotten_shows_retractions(tmp_path, monkeypatch):
    path, conn = _open_cli_db(tmp_path, monkeypatch)
    hidden = _make_event(conn, "hidden event")
    tombstone_event(conn, hidden, reason="junk")
    result = CliRunner().invoke(
        cli, ["list", "forgotten"], env={"MENISCUS_DB_PATH": str(path)}
    )
    assert result.exit_code == 0
    assert str(hidden) in result.output
    assert "tombstone" in result.output
    assert "junk" in result.output


def test_list_forgotten_empty(tmp_path, monkeypatch):
    path, _conn = _open_cli_db(tmp_path, monkeypatch)
    result = CliRunner().invoke(
        cli, ["list", "forgotten"], env={"MENISCUS_DB_PATH": str(path)}
    )
    assert result.exit_code == 0
    assert "Nothing forgotten" in result.output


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


def _event_state(path, event_id):
    conn = db.get_connection(path)
    try:
        return conn.execute(
            "SELECT retraction_state, content FROM events WHERE id = ?", (event_id,)
        ).fetchone()
    finally:
        conn.close()


def test_forget_integer_tombstones_after_confirm(tmp_path, monkeypatch):
    path, conn = _open_cli_db(tmp_path, monkeypatch)
    event_id = _make_event(conn, "an event to forget")
    result = CliRunner().invoke(
        cli, ["forget", str(event_id)], input="y\n", env={"MENISCUS_DB_PATH": str(path)}
    )
    assert result.exit_code == 0, result.output
    assert "an event to forget" in result.output  # preview shown
    assert _event_state(path, event_id)["retraction_state"] == "tombstoned"


def test_forget_integer_abort_leaves_event_active(tmp_path, monkeypatch):
    path, conn = _open_cli_db(tmp_path, monkeypatch)
    event_id = _make_event(conn, "kept after abort")
    result = CliRunner().invoke(
        cli, ["forget", str(event_id)], input="n\n", env={"MENISCUS_DB_PATH": str(path)}
    )
    assert _event_state(path, event_id)["retraction_state"] == "active"


def test_forget_purge_requires_typed_word(tmp_path, monkeypatch):
    path, conn = _open_cli_db(tmp_path, monkeypatch)
    event_id = _make_event(conn, "sk-fake-secret-contents")
    # wrong word → nothing happens
    CliRunner().invoke(
        cli,
        ["forget", str(event_id), "--purge"],
        input="nope\n",
        env={"MENISCUS_DB_PATH": str(path)},
    )
    assert _event_state(path, event_id)["retraction_state"] == "active"
    # typed 'purge' → content destroyed
    result = CliRunner().invoke(
        cli,
        ["forget", str(event_id), "--purge"],
        input="purge\n",
        env={"MENISCUS_DB_PATH": str(path)},
    )
    assert result.exit_code == 0, result.output
    row = _event_state(path, event_id)
    assert row["retraction_state"] == "purged"
    assert row["content"] == ""


def test_forget_undo_restores(tmp_path, monkeypatch):
    path, conn = _open_cli_db(tmp_path, monkeypatch)
    event_id = _make_event(conn, "to restore")
    CliRunner().invoke(
        cli, ["forget", str(event_id)], input="y\n", env={"MENISCUS_DB_PATH": str(path)}
    )
    result = CliRunner().invoke(
        cli, ["forget", "--undo", str(event_id)], env={"MENISCUS_DB_PATH": str(path)}
    )
    assert result.exit_code == 0, result.output
    assert _event_state(path, event_id)["retraction_state"] == "active"


def test_forget_undo_rejects_phrase_target(tmp_path, monkeypatch):
    path, _conn = _open_cli_db(tmp_path, monkeypatch)
    result = CliRunner().invoke(
        cli, ["forget", "--undo", "not-a-number"], env={"MENISCUS_DB_PATH": str(path)}
    )
    assert result.exit_code != 0


def test_forget_purge_and_undo_are_mutually_exclusive(tmp_path, monkeypatch):
    path, _conn = _open_cli_db(tmp_path, monkeypatch)
    result = CliRunner().invoke(
        cli, ["forget", "--undo", "--purge", "1"], env={"MENISCUS_DB_PATH": str(path)}
    )
    assert result.exit_code != 0


def test_forget_phrase_lists_candidates_and_tombstones_selection(tmp_path, monkeypatch):
    path, conn = _open_cli_db(tmp_path, monkeypatch)
    a = _make_event(conn, "kubernetes ingress debugging session")
    _add_fact(conn, a, "debugged the kubernetes ingress controller")
    b = _make_event(conn, "gardening notes", "2026-01-06T12:00:00+00:00")
    _add_fact(conn, b, "planted tomatoes in the garden")
    result = CliRunner().invoke(
        cli,
        ["forget", "kubernetes ingress"],
        input="1\ny\n",
        env={"MENISCUS_DB_PATH": str(path)},
    )
    assert result.exit_code == 0, result.output
    assert "kubernetes ingress debugging" in result.output
    assert _event_state(path, a)["retraction_state"] == "tombstoned"
    assert _event_state(path, b)["retraction_state"] == "active"


def test_forget_phrase_quit_changes_nothing(tmp_path, monkeypatch):
    path, conn = _open_cli_db(tmp_path, monkeypatch)
    a = _make_event(conn, "kubernetes ingress debugging session")
    _add_fact(conn, a, "debugged the kubernetes ingress controller")
    CliRunner().invoke(
        cli,
        ["forget", "kubernetes ingress"],
        input="q\n",
        env={"MENISCUS_DB_PATH": str(path)},
    )
    assert _event_state(path, a)["retraction_state"] == "active"


def test_forget_phrase_no_matches(tmp_path, monkeypatch):
    path, _conn = _open_cli_db(tmp_path, monkeypatch)
    result = CliRunner().invoke(
        cli, ["forget", "zzz nothing matches"], env={"MENISCUS_DB_PATH": str(path)}
    )
    assert result.exit_code == 0
    assert "No matching events" in result.output
