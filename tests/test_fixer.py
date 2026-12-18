"""Tests for the fixer's belief-database reads.

``fix_belief`` drives a full LLM edit loop, so only the SQLite reader it depends
on is exercised here -- but that reader was previously untested, which left the
fixer path without any coverage of the schema-version guard.
"""

import json
import sqlite3

import pytest

from worker_bee.fixer import _get_verify_result
from worker_bee.schema import SchemaVersionError


def _make_db(path, *, metadata_json=None, network_meta_version=None):
    conn = sqlite3.connect(str(path))
    conn.execute(
        "CREATE TABLE nodes (id TEXT PRIMARY KEY, text TEXT NOT NULL, "
        "metadata_json TEXT)"
    )
    if metadata_json is not None:
        conn.execute(
            "INSERT INTO nodes (id, text, metadata_json) VALUES (?, ?, ?)",
            ("fix-me", "The code supports this claim.", json.dumps(metadata_json)),
        )
    if network_meta_version is not None:
        conn.execute(
            "CREATE TABLE network_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO network_meta (key, value) VALUES ('schema_version', ?)",
            (network_meta_version,),
        )
    conn.commit()
    conn.close()
    return path


def test_get_verify_result_returns_stored_verify_result(tmp_path):
    verify_result = {"verified": True, "confidence": "high", "evidence": "line 12"}
    db = _make_db(
        tmp_path / "reasons.db",
        metadata_json={"verify_result": verify_result},
        network_meta_version="1.0",
    )

    assert _get_verify_result(str(db), "fix-me") == verify_result


def test_get_verify_result_returns_empty_for_unknown_belief(tmp_path):
    db = _make_db(tmp_path / "reasons.db", network_meta_version="1.0")

    assert _get_verify_result(str(db), "missing-belief") == {}


def test_get_verify_result_rejects_unknown_schema_version(tmp_path):
    db = _make_db(
        tmp_path / "reasons.db",
        metadata_json={"verify_result": {"verified": True}},
        network_meta_version="999.0",
    )

    with pytest.raises(SchemaVersionError):
        _get_verify_result(str(db), "fix-me")
