"""Tests for the belief-database schema version guard."""

import sqlite3
from contextlib import closing

import pytest

from worker_bee.schema import (
    SCHEMA_MINOR_VERSION,
    SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    SchemaVersionError,
    check_connection_schema_version,
    check_schema_version,
    detect_schema_version,
    parse_schema_version,
)


def _make_db(path, *, network_meta_version=None, user_version=0):
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE nodes (id TEXT PRIMARY KEY, text TEXT NOT NULL)")
    if network_meta_version is not None:
        conn.execute("CREATE TABLE network_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute(
            "INSERT INTO network_meta (key, value) VALUES ('schema_version', ?)",
            (network_meta_version,),
        )
    conn.execute(f"PRAGMA user_version = {int(user_version)}")
    conn.commit()
    conn.close()
    return path


def _connect(db):
    """Open ``db`` and close it on exit (the context manager only commits)."""
    return closing(sqlite3.connect(str(db)))


def test_schema_version_constant_is_declared_and_supported():
    assert isinstance(SCHEMA_VERSION, int)
    assert isinstance(SCHEMA_MINOR_VERSION, int)
    assert (SCHEMA_VERSION, SCHEMA_MINOR_VERSION) in SUPPORTED_SCHEMA_VERSIONS


def test_parse_schema_version_reduces_to_major_and_minor():
    assert parse_schema_version("1") == (1, 0)
    assert parse_schema_version("1.0") == (1, 0)
    assert parse_schema_version("1.0.3") == (1, 0)
    assert parse_schema_version("2.7") == (2, 7)


def test_parse_schema_version_rejects_unparsable_versions():
    for version in ("", "unversioned", "x1", "1.0-beta", "v1.0"):
        with pytest.raises(SchemaVersionError, match="not a number"):
            parse_schema_version(version)


def test_detect_schema_version_reads_network_meta(tmp_path):
    db = _make_db(tmp_path / "reasons.db", network_meta_version="1.0")
    with _connect(db) as conn:
        assert detect_schema_version(conn) == "1.0"


def test_detect_schema_version_falls_back_to_user_version(tmp_path):
    db = _make_db(tmp_path / "reasons.db", user_version=1)
    with _connect(db) as conn:
        assert detect_schema_version(conn) == "1"


def test_detect_schema_version_reports_unversioned_database(tmp_path):
    db = _make_db(tmp_path / "reasons.db")
    with _connect(db) as conn:
        assert detect_schema_version(conn) is None


def test_check_schema_version_accepts_supported_database(tmp_path):
    db = _make_db(
        tmp_path / "reasons.db", network_meta_version=f"{SCHEMA_VERSION}.{SCHEMA_MINOR_VERSION}"
    )
    assert check_schema_version(db) == (SCHEMA_VERSION, SCHEMA_MINOR_VERSION)


def test_check_schema_version_allows_unversioned_database(tmp_path):
    db = _make_db(tmp_path / "reasons.db")
    assert check_schema_version(db) is None


def test_check_schema_version_rejects_unknown_schema(tmp_path):
    db = _make_db(tmp_path / "reasons.db", network_meta_version="999.0")
    with pytest.raises(SchemaVersionError, match="999.0"):
        check_schema_version(db)


def test_check_schema_version_rejects_minor_drift(tmp_path):
    # A column-level change bumps the minor component; the guard has to notice
    # it rather than comparing only the major component.
    db = _make_db(tmp_path / "reasons.db", network_meta_version="1.1")
    with pytest.raises(SchemaVersionError, match="1.1"):
        check_schema_version(db)


def test_check_schema_version_rejects_non_numeric_schema(tmp_path):
    db = _make_db(tmp_path / "reasons.db", network_meta_version="unversioned")
    with pytest.raises(SchemaVersionError, match="not a number"):
        check_schema_version(db)


def test_check_schema_version_does_not_create_missing_database(tmp_path):
    db = tmp_path / "missing.db"
    assert check_schema_version(db) is None
    assert not db.exists()


def test_check_schema_version_rejects_non_database_file(tmp_path):
    db = tmp_path / "reasons.db"
    db.write_text("this is not a sqlite database\n" * 100)
    with pytest.raises(SchemaVersionError, match="not a readable SQLite database"):
        check_schema_version(db)


def test_check_schema_version_probes_wal_database(tmp_path):
    # A WAL-backed store (what ``reasons`` creates) must not be rejected just
    # because the read-only probe cannot recover the journal.
    from reasons.storage import Storage

    db = tmp_path / "reasons.db"
    store = Storage(str(db))
    store.conn.close()

    assert check_schema_version(db) == (SCHEMA_VERSION, SCHEMA_MINOR_VERSION)


def test_check_schema_version_falls_back_when_read_only_probe_fails(tmp_path, monkeypatch):
    # A WAL store that needs recovery cannot be opened read-only.  That is a
    # readable database, so the guard retries with write access instead of
    # reporting a schema error.
    import worker_bee.schema as schema

    db = _make_db(tmp_path / "reasons.db", network_meta_version="1.0")
    real_connect = schema._connect

    def flaky_connect(path, mode):
        if mode == "ro":
            raise sqlite3.OperationalError("unable to open database file")
        return real_connect(path, mode)

    monkeypatch.setattr(schema, "_connect", flaky_connect)
    assert schema.check_schema_version(db) == (1, 0)


def test_check_schema_version_reports_unreadable_database(tmp_path, monkeypatch):
    # When neither probe can read the file, the guard reports a schema error.
    import worker_bee.schema as schema

    db = _make_db(tmp_path / "reasons.db", network_meta_version="1.0")

    def broken_connect(path, mode):
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(schema, "_connect", broken_connect)
    with pytest.raises(SchemaVersionError, match="not a readable SQLite database"):
        schema.check_schema_version(db)


def test_check_connection_schema_version_reuses_open_connection(tmp_path):
    db = _make_db(tmp_path / "reasons.db", network_meta_version="1.0")
    with _connect(db) as conn:
        assert check_connection_schema_version(conn, db) == (1, 0)


def test_check_connection_schema_version_reports_non_database_file(tmp_path):
    db = tmp_path / "reasons.db"
    db.write_text("this is not a sqlite database\n" * 100)
    with _connect(db) as conn:
        with pytest.raises(SchemaVersionError, match="not a readable SQLite database"):
            check_connection_schema_version(conn, db)


def test_check_schema_version_accepts_reasons_storage_database(tmp_path):
    from reasons.storage import SCHEMA_VERSION as REASONS_SCHEMA_VERSION
    from reasons.storage import Storage

    db = tmp_path / "reasons.db"
    store = Storage(str(db))
    store.conn.close()

    # Pin the assumption the whole guard rests on: the tier worker-bee supports
    # is the tier the installed ``ftl-reasons`` advertises (its public
    # ``SCHEMA_VERSION`` constant, which is what fills the ``network_meta`` row).
    # A bump in ``ftl-reasons`` fails here and forces an explicit decision in
    # worker_bee/schema.py instead of a silent drift.
    assert parse_schema_version(REASONS_SCHEMA_VERSION) == (
        SCHEMA_VERSION,
        SCHEMA_MINOR_VERSION,
    )
    with _connect(db) as conn:
        reported = detect_schema_version(conn)
    assert reported == REASONS_SCHEMA_VERSION
    assert check_schema_version(db) == (SCHEMA_VERSION, SCHEMA_MINOR_VERSION)


def test_extract_rejects_unknown_schema_version(tmp_path):
    from worker_bee.extractor import extract

    db = _make_db(tmp_path / "reasons.db", network_meta_version="999.0")
    with pytest.raises(SchemaVersionError):
        extract(db)


def test_trace_belief_rejects_unknown_schema_version(tmp_path):
    from worker_bee.tracer import trace_belief

    db = _make_db(tmp_path / "reasons.db", network_meta_version="999.0")
    with pytest.raises(SchemaVersionError):
        trace_belief(db, "some-belief")


def test_review_unreviewed_rejects_unknown_schema_version(tmp_path):
    from worker_bee.reviewer import review_unreviewed

    db = _make_db(tmp_path / "reasons.db", network_meta_version="999.0")
    with pytest.raises(SchemaVersionError):
        review_unreviewed(db, dry_run=True)


def test_verify_unverified_rejects_unknown_schema_version(tmp_path):
    from worker_bee.verifier import verify_unverified

    db = _make_db(tmp_path / "reasons.db", network_meta_version="999.0")
    with pytest.raises(SchemaVersionError):
        verify_unverified(db)


def test_filter_acceptance_gates_rejects_unknown_schema_version(tmp_path):
    from worker_bee.extractor import filter_acceptance_gates

    db = _make_db(tmp_path / "reasons.db", network_meta_version="999.0")
    with pytest.raises(SchemaVersionError):
        filter_acceptance_gates(db, [{"belief_id": "some-belief"}])


def test_belief_store_readers_reject_unknown_schema_version(tmp_path):
    from worker_bee.tools import BeliefStore

    db = str(_make_db(tmp_path / "reasons.db", network_meta_version="999.0"))
    # Build the store without _ensure_db so the guard itself is what fails.
    store = BeliefStore.__new__(BeliefStore)
    store.local_path = db
    store.hive_path = db

    with pytest.raises(SchemaVersionError):
        store._get_ids(db)
    with pytest.raises(SchemaVersionError):
        store.id_exists_in_hive("some-belief")
    with pytest.raises(SchemaVersionError):
        store.id_exists_in_local("some-belief")


def test_belief_store_readers_accept_supported_schema(tmp_path):
    import worker_bee.tools as tools

    db = str(_make_db(tmp_path / "reasons.db", network_meta_version="1.0"))
    conn = sqlite3.connect(db)
    conn.execute("INSERT INTO nodes (id, text) VALUES ('known-node', 'A belief')")
    conn.commit()
    conn.close()

    store = tools.BeliefStore.__new__(tools.BeliefStore)
    store.local_path = db
    store.hive_path = db

    assert store._get_ids(db) == {"known-node"}
    assert store.id_exists_in_hive("known-node") is True
    assert store.id_exists_in_local("known-node") is True
    assert store.id_exists_in_hive("other-belief") is False
    assert store.id_exists_in_local("other-belief") is False


def test_belief_tool_surfaces_schema_error_instead_of_traceback(tmp_path):
    # A schema failure during belief-store configuration must reach the model
    # as a tool error, not escape as an uncaught traceback.
    import worker_bee.tools as tools

    db = str(_make_db(tmp_path / "reasons.db", network_meta_version="999.0"))
    tools._belief_store = tools.BeliefStore.__new__(tools.BeliefStore)
    tools._belief_store.local_path = db
    tools._belief_store.hive_path = db
    try:
        result = tools.execute_tool("add_belief", {"id": "x", "text": "y"})
    finally:
        tools._belief_store = tools.BeliefStore()
    assert not result.ok
    assert "schema version" in result


def test_set_belief_db_rejects_unknown_schema_version(tmp_path):
    # Guarding at configuration time means an unsupported store is reported
    # before the session starts issuing belief queries, and the CLI top level
    # (``cli.main``) already renders the exception as ``Error: ...`` on stderr.
    import worker_bee.tools as tools

    local = str(_make_db(tmp_path / "brain.db", network_meta_version="1.0"))
    hive = str(_make_db(tmp_path / "hive.db", network_meta_version="999.0"))
    try:
        with pytest.raises(SchemaVersionError, match="999.0"):
            tools.set_belief_db(hive, brain_path=local)
    finally:
        tools.set_belief_db(None)


def test_cli_renders_schema_error_without_traceback(tmp_path, capsys):
    # The loud failure has to stay operator-friendly: an unsupported belief
    # database exits 1 with an ``Error: ...`` line, not a raw traceback.
    from worker_bee.cli import main

    db = _make_db(tmp_path / "reasons.db", network_meta_version="999.0")
    assert main(["extract", str(db)]) == 1

    captured = capsys.readouterr()
    assert captured.err.startswith("Error: ")
    assert "schema version" in captured.err
    assert "Traceback" not in captured.err


