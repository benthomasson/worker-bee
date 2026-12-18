"""Tests for the reviewer module."""

import json
import sqlite3

import pytest

from worker_bee.reviewer import _parse_review_response, ReviewResult


def test_parse_review_response_valid():
    response = """Here are my findings:

```json
[
  {
    "id": "node-a",
    "accurate": true,
    "well_scoped": true,
    "error_type": null,
    "comment": "Accurately describes the function"
  },
  {
    "id": "node-b",
    "accurate": false,
    "well_scoped": false,
    "error_type": "overgeneralized",
    "comment": "Source says sometimes, not always"
  }
]
```"""
    results = _parse_review_response(response)
    assert len(results) == 2

    assert results[0].id == "node-a"
    assert results[0].accurate is True
    assert results[0].error_type is None

    assert results[1].id == "node-b"
    assert results[1].accurate is False
    assert results[1].error_type == "overgeneralized"


def test_parse_review_response_no_json():
    results = _parse_review_response("No JSON here at all.")
    assert results == []


def test_parse_review_response_thinking_then_json():
    response = """<think>
Let me analyze these beliefs...
</think>

[
  {
    "id": "node-a",
    "accurate": true,
    "well_scoped": true,
    "error_type": null,
    "comment": "Correct"
  }
]"""
    results = _parse_review_response(response)
    assert len(results) == 1
    assert results[0].id == "node-a"
    assert results[0].accurate is True


def test_parse_review_response_missing_fields():
    response = '[{"id": "node-a"}]'
    results = _parse_review_response(response)
    assert len(results) == 1
    assert results[0].accurate is True
    assert results[0].well_scoped is True
    assert results[0].error_type is None
    assert results[0].comment == ""


@pytest.fixture
def reasons_db(tmp_path):
    """Create a reasons.db with unreviewed beliefs and source files."""
    db_path = tmp_path / "reasons.db"

    from reasons.storage import Storage
    store = Storage(str(db_path))

    src = tmp_path / "example.py"
    src.write_text("def hello():\n    return 'world'\n")

    store.conn.execute(
        "INSERT INTO nodes (id, text, truth_value, source, created_at) VALUES (?, ?, ?, ?, ?)",
        ("hello-returns-world", "hello() returns 'world'", "IN", str(src), "2026-01-01T00:00:00"),
    )
    store.conn.execute(
        "INSERT INTO nodes (id, text, truth_value, source, created_at, reviewed_at) VALUES (?, ?, ?, ?, ?, ?)",
        ("already-reviewed", "something", "IN", str(src), "2026-01-01T00:00:00", "2026-01-02T00:00:00"),
    )
    store.conn.commit()
    store.conn.close()
    return db_path


def test_review_dry_run(reasons_db, capsys):
    from worker_bee.reviewer import review_unreviewed
    results = review_unreviewed(reasons_db, dry_run=True)
    assert results == []
    captured = capsys.readouterr()
    assert "hello-returns-world" in captured.out


def test_review_bootstraps_uninitialized_db(tmp_path):
    """Reviewing an empty brain.db provisions the schema instead of failing."""
    from worker_bee.reviewer import review_unreviewed

    db_path = tmp_path / "reasons.db"
    db_path.touch()

    assert review_unreviewed(db_path, dry_run=True) == []

    conn = sqlite3.connect(str(db_path))
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    conn.close()
    assert "nodes" in tables


def test_review_missing_db_fails_fast(tmp_path):
    """A mistyped path must not silently become a new empty database."""
    from worker_bee.reviewer import review_unreviewed

    db_path = tmp_path / "nonexistent.db"
    with pytest.raises(FileNotFoundError):
        review_unreviewed(db_path, dry_run=True)
    assert not db_path.exists()


def test_update_db_sets_reviewed_at(reasons_db):
    from worker_bee.reviewer import _update_db, ReviewResult

    results = [
        ReviewResult(
            id="hello-returns-world",
            accurate=True,
            well_scoped=True,
            error_type=None,
            comment="Correct",
        )
    ]
    _update_db(str(reasons_db), results)

    conn = sqlite3.connect(str(reasons_db))
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT reviewed_at, metadata_json FROM nodes WHERE id = ?",
                       ("hello-returns-world",)).fetchone()
    assert row["reviewed_at"] != ""
    metadata = json.loads(row["metadata_json"])
    assert metadata["review_result"]["accurate"] is True
    assert metadata["review_result"]["reviewer"] == "worker-bee"
    conn.close()


def test_update_db_retracts_inaccurate(reasons_db):
    from worker_bee.reviewer import _update_db, ReviewResult

    results = [
        ReviewResult(
            id="hello-returns-world",
            accurate=False,
            well_scoped=False,
            error_type="fabricated",
            comment="Not what the source says",
        )
    ]
    _update_db(str(reasons_db), results, retract_inaccurate=True)

    conn = sqlite3.connect(str(reasons_db))
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT truth_value, retracted_at FROM nodes WHERE id = ?",
                       ("hello-returns-world",)).fetchone()
    assert row["truth_value"] == "OUT"
    assert row["retracted_at"] != ""
    conn.close()


def test_update_db_no_retract_by_default(reasons_db):
    from worker_bee.reviewer import _update_db, ReviewResult

    results = [
        ReviewResult(
            id="hello-returns-world",
            accurate=False,
            well_scoped=False,
            error_type="fabricated",
            comment="Not what the source says",
        )
    ]
    _update_db(str(reasons_db), results)

    conn = sqlite3.connect(str(reasons_db))
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT truth_value FROM nodes WHERE id = ?",
                       ("hello-returns-world",)).fetchone()
    assert row["truth_value"] == "IN"
    conn.close()
