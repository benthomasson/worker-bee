"""Tests for the belief-database schema version guard."""

import sqlite3

import pytest

from worker_bee.schema import (
    SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    SchemaVersionError,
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


def test_schema_version_constant_is_declared_and_supported():
    assert isinstance(SCHEMA_VERSION, int)
    assert SCHEMA_VERSION in SUPPORTED_SCHEMA_VERSIONS


def test_parse_schema_version_reduces_to_major_component():
    assert parse_schema_version("1") == 1
    assert parse_schema_version("1.0") == 1


def test_detect_schema_version_reads_network_meta(tmp_path):
    db = _make_db(tmp_path / "reasons.db", network_meta_version="1.0")
    with sqlite3.connect(str(db)) as conn:
        assert detect_schema_version(conn) == "1.0"


def test_detect_schema_version_falls_back_to_user_version(tmp_path):
    db = _make_db(tmp_path / "reasons.db", user_version=1)
    with sqlite3.connect(str(db)) as conn:
        assert detect_schema_version(conn) == "1"


def test_detect_schema_version_reports_unversioned_database(tmp_path):
    db = _make_db(tmp_path / "reasons.db")
    with sqlite3.connect(str(db)) as conn:
        assert detect_schema_version(conn) is None


def test_check_schema_version_accepts_supported_database(tmp_path):
    db = _make_db(tmp_path / "reasons.db", network_meta_version=f"{SCHEMA_VERSION}.0")
    assert check_schema_version(db) == SCHEMA_VERSION


def test_check_schema_version_allows_unversioned_database(tmp_path):
    db = _make_db(tmp_path / "reasons.db")
    assert check_schema_version(db) is None


def test_check_schema_version_rejects_unknown_schema(tmp_path):
    db = _make_db(tmp_path / "reasons.db", network_meta_version="999.0")
    with pytest.raises(SchemaVersionError, match="999.0"):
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


def test_check_schema_version_accepts_reasons_storage_database(tmp_path):
    from reasons.storage import Storage

    db = tmp_path / "reasons.db"
    store = Storage(str(db))
    store.conn.close()

    # Pin the assumption the whole guard rests on: ``reasons`` records a schema
    # *tier* in network_meta, not its package version, so it reduces to the
    # major component worker-bee supports.
    with sqlite3.connect(str(db)) as conn:
        reported = detect_schema_version(conn)
    assert reported is not None
    assert parse_schema_version(reported) == SCHEMA_VERSION
    assert check_schema_version(db) == SCHEMA_VERSION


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


def test_get_verify_result_rejects_unknown_schema_version(tmp_path):
    from worker_bee.fixer import _get_verify_result

    db = _make_db(tmp_path / "reasons.db", network_meta_version="999.0")
    with pytest.raises(SchemaVersionError):
        _get_verify_result(str(db), "some-belief")
