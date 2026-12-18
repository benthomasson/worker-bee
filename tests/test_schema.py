"""Tests for the lazily provisioned ftl-reasons schema."""

import hashlib
import sqlite3

import pytest

from worker_bee.schema import _has_required_tables, _missing_schema, ensure_schema


def _provisioned_db(tmp_path, name="reasons.db"):
    """Create an empty file and let ensure_schema provision it."""
    db_path = tmp_path / name
    db_path.touch()
    ensure_schema(db_path)
    return db_path


def _tables(db_path):
    conn = sqlite3.connect(str(db_path))
    try:
        return {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
    finally:
        conn.close()


def _digest(db_path):
    return hashlib.sha256(db_path.read_bytes()).hexdigest()


def test_has_required_tables_is_false_for_empty_file(tmp_path):
    db_path = tmp_path / "empty.db"
    db_path.touch()

    assert _has_required_tables(db_path) is False
    assert _missing_schema(db_path) == ["nodes", "justifications", "nogoods"]


def test_has_required_tables_is_true_for_provisioned_db(tmp_path):
    db_path = _provisioned_db(tmp_path)

    assert _has_required_tables(db_path) is True
    assert _missing_schema(db_path) == []


def test_has_required_tables_is_false_when_a_table_is_missing(tmp_path):
    db_path = _provisioned_db(tmp_path)
    conn = sqlite3.connect(str(db_path))
    conn.execute("DROP TABLE nogoods")
    conn.commit()
    conn.close()

    assert _has_required_tables(db_path) is False
    assert _missing_schema(db_path) == ["nogoods"]


def test_missing_schema_reports_columns_that_queries_select(tmp_path):
    """A stale table that exists but lacks a queried column is not provisioned."""
    db_path = tmp_path / "stale.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE nodes (id TEXT, text TEXT, truth_value TEXT)")
    conn.commit()
    conn.close()

    missing = _missing_schema(db_path)

    assert "nodes.source" in missing
    assert "nodes.source_hash" in missing
    assert "justifications" in missing
    assert _has_required_tables(db_path) is False


def test_ensure_schema_does_not_modify_a_provisioned_db(tmp_path):
    db_path = _provisioned_db(tmp_path)
    before = _digest(db_path)

    ensure_schema(db_path)

    assert _digest(db_path) == before


def test_ensure_schema_bootstraps_empty_file(tmp_path):
    db_path = tmp_path / "brain.db"
    db_path.touch()

    ensure_schema(db_path)

    assert {"nodes", "justifications", "nogoods"} <= _tables(db_path)


def test_ensure_schema_raises_for_missing_db_without_creating_it(tmp_path):
    db_path = tmp_path / "nonexistent.db"

    with pytest.raises(FileNotFoundError):
        ensure_schema(db_path)

    assert not db_path.exists()


def test_missing_schema_reports_sentinels_for_uninspectable_paths(tmp_path):
    """The sentinel entries document why a path cannot be inspected at all."""
    assert _missing_schema(tmp_path / "absent.db") == ["<missing database file>"]

    garbage = tmp_path / "garbage.db"
    garbage.write_bytes(b"this is not a sqlite database")
    assert _missing_schema(garbage) == ["nodes", "justifications", "nogoods"]


def test_ensure_schema_warns_and_does_not_raise_for_a_non_sqlite_file(tmp_path, caplog):
    """A garbage file must not raise out of a read path."""
    db_path = tmp_path / "garbage.db"
    db_path.write_bytes(b"this is not a sqlite database")
    before = _digest(db_path)

    with caplog.at_level("WARNING", logger="worker_bee.schema"):
        ensure_schema(db_path)

    assert "cannot provision" in caplog.text
    assert _digest(db_path) == before


def test_ensure_schema_tolerates_a_storage_without_close(tmp_path, monkeypatch):
    """Provisioning must not depend on Storage exposing ``close()``."""
    import sys
    import types

    calls = []

    class _StorageWithoutClose:
        def __init__(self, path):
            calls.append(path)
            conn = sqlite3.connect(path)
            conn.executescript(
                'CREATE TABLE IF NOT EXISTS nodes ('
                'id TEXT, text TEXT, truth_value TEXT, source TEXT, '
                'source_hash TEXT, created_at TEXT, reviewed_at TEXT, verified_at TEXT);'
                'CREATE TABLE IF NOT EXISTS justifications ('
                'node_id TEXT, antecedents_json TEXT);'
                'CREATE TABLE IF NOT EXISTS nogoods (id TEXT, nodes_json TEXT);'
            )
            conn.commit()
            conn.close()

    fake = types.ModuleType("reasons.storage")
    fake.Storage = _StorageWithoutClose
    monkeypatch.setitem(sys.modules, "reasons.storage", fake)

    db_path = tmp_path / "brain.db"
    db_path.touch()

    ensure_schema(db_path)

    assert calls == [str(db_path)]
    assert {"nodes", "justifications", "nogoods"} <= _tables(db_path)


def test_ensure_schema_warns_when_storage_cannot_repair_a_table(tmp_path, caplog):
    """Storage's migrations are bounded; unrepairable staleness must be reported."""
    db_path = tmp_path / "brain.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE nodes (id TEXT, text TEXT, truth_value TEXT)")
    conn.commit()
    conn.close()

    with caplog.at_level("WARNING", logger="worker_bee.schema"):
        ensure_schema(db_path)

    assert "still missing" in caplog.text
    # The missing tables were still added, so the DB is more usable than before.
    assert {"justifications", "nogoods"} <= _tables(db_path)
