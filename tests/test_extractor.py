"""Tests for the extractor module."""

import hashlib
import json
import sqlite3

import pytest

from worker_bee.extractor import extract, filter_acceptance_gates


@pytest.fixture
def reasons_db(tmp_path):
    """Create a minimal reasons.db with the real schema."""
    db_path = tmp_path / "reasons.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript("""
        CREATE TABLE nodes (
            id TEXT PRIMARY KEY,
            text TEXT NOT NULL,
            truth_value TEXT NOT NULL DEFAULT 'IN',
            supporting_justification INTEGER DEFAULT NULL,
            source TEXT DEFAULT '',
            source_url TEXT DEFAULT '',
            source_hash TEXT DEFAULT '',
            text_hash TEXT DEFAULT '',
            date TEXT DEFAULT '',
            metadata_json TEXT DEFAULT '{}',
            created_at TEXT DEFAULT '',
            updated_at TEXT DEFAULT '',
            reviewed_at TEXT DEFAULT '',
            verified_at TEXT DEFAULT '',
            retracted_at TEXT DEFAULT ''
        );

        CREATE TABLE justifications (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            node_id TEXT NOT NULL REFERENCES nodes(id),
            type TEXT NOT NULL,
            antecedents_json TEXT NOT NULL DEFAULT '[]',
            outlist_json TEXT NOT NULL DEFAULT '[]',
            label TEXT DEFAULT '',
            content_hash TEXT DEFAULT ''
        );

        CREATE TABLE nogoods (
            id TEXT PRIMARY KEY,
            nodes_json TEXT NOT NULL DEFAULT '[]',
            discovered TEXT DEFAULT '',
            resolution TEXT DEFAULT ''
        );
    """)
    conn.close()
    return db_path


def test_extract_empty_db(reasons_db):
    issues = extract(reasons_db)
    assert issues == []


def test_extract_missing_db(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract(tmp_path / "nonexistent.db")


def test_extract_bootstraps_schema_of_uninitialized_db(tmp_path):
    """A freshly touched db (e.g. a new brain.db) must not fail with no such table."""
    db_path = tmp_path / "reasons.db"
    db_path.touch()

    assert extract(db_path) == []

    conn = sqlite3.connect(str(db_path))
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    conn.close()
    assert {"nodes", "justifications", "nogoods"} <= tables


def test_extract_works_on_bootstrapped_schema(tmp_path):
    db_path = tmp_path / "reasons.db"
    db_path.touch()
    extract(db_path)  # bootstrap

    conn = sqlite3.connect(str(db_path))
    conn.executemany(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        [("node-a", "Node A", "IN"), ("node-b", "Node B", "OUT")],
    )
    conn.execute(
        "INSERT INTO justifications (node_id, type, antecedents_json) VALUES (?, ?, ?)",
        ("node-a", "SL", json.dumps(["node-b"])),
    )
    conn.commit()
    conn.close()

    issues = extract(db_path, types=["gated"])
    assert [issue["belief_id"] for issue in issues] == ["node-a"]


def test_extract_migrates_partial_schema(tmp_path):
    """A db with only a nodes table gets the missing tables added by ftl-reasons."""
    db_path = tmp_path / "brain.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE nodes (id TEXT, text TEXT, truth_value TEXT, source TEXT, "
        "source_hash TEXT, created_at TEXT, reviewed_at TEXT, verified_at TEXT)"
    )
    conn.commit()
    conn.close()

    assert extract(db_path) == []

    conn = sqlite3.connect(str(db_path))
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    conn.close()
    assert {"justifications", "nogoods"} <= tables


def test_filter_acceptance_gates_bootstraps_schema(tmp_path):
    db_path = tmp_path / "reasons.db"
    db_path.touch()
    issues = [{"belief_id": "node-a"}]

    assert filter_acceptance_gates(db_path, issues) == []

    conn = sqlite3.connect(str(db_path))
    assert conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0] == 0
    conn.close()


def test_filter_acceptance_gates_skips_provisioning_for_an_empty_issue_list(tmp_path):
    """Gating nothing must not mutate the database."""
    db_path = tmp_path / "reasons.db"
    db_path.touch()
    before = hashlib.sha256(db_path.read_bytes()).hexdigest()

    assert filter_acceptance_gates(db_path, []) == []

    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before


def test_extract_leaves_an_already_provisioned_db_untouched(reasons_db):
    """Schema bootstrapping must not rewrite a database that already has it."""
    before = hashlib.sha256(reasons_db.read_bytes()).hexdigest()

    assert extract(reasons_db) == []

    assert hashlib.sha256(reasons_db.read_bytes()).hexdigest() == before


def test_extract_gated(reasons_db):
    conn = sqlite3.connect(str(reasons_db))
    conn.execute(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        ("node-a", "Node A is true", "IN"),
    )
    conn.execute(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        ("node-b", "Node B is true", "OUT"),
    )
    conn.execute(
        "INSERT INTO justifications (node_id, type, antecedents_json) VALUES (?, ?, ?)",
        ("node-a", "SL", json.dumps(["node-b"])),
    )
    conn.commit()
    conn.close()

    issues = extract(reasons_db, types=["gated"])
    assert len(issues) == 1
    assert issues[0]["type"] == "gated"
    assert issues[0]["belief_id"] == "node-a"
    assert "node-b" in issues[0]["description"]


def test_extract_gated_skips_verified_nodes(reasons_db):
    conn = sqlite3.connect(str(reasons_db))
    conn.executemany(
        "INSERT INTO nodes (id, text, truth_value, verified_at) VALUES (?, ?, ?, ?)",
        [
            ("unverified", "Unverified node", "IN", ""),
            ("null-verified", "NULL timestamp node", "IN", None),
            ("verified", "Verified node", "IN", "2026-01-02T00:00:00+00:00"),
            ("out", "Blocked antecedent", "OUT", ""),
        ],
    )
    conn.executemany(
        "INSERT INTO justifications (node_id, type, antecedents_json) VALUES (?, ?, ?)",
        [
            ("unverified", "SL", json.dumps(["out"])),
            ("null-verified", "SL", json.dumps(["out"])),
            ("verified", "SL", json.dumps(["out"])),
        ],
    )
    conn.commit()
    conn.close()

    issues = extract(reasons_db, types=["gated"])

    assert [issue["belief_id"] for issue in issues] == ["unverified", "null-verified"]


def test_extract_gated_combines_out_antecedents_across_justifications(reasons_db):
    conn = sqlite3.connect(str(reasons_db))
    conn.executemany(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        [
            ("node-a", "Node A", "IN"),
            ("node-b", "Node B", "OUT"),
            ("node-c", "Node C", "OUT"),
        ],
    )
    conn.executemany(
        "INSERT INTO justifications (node_id, type, antecedents_json) VALUES (?, ?, ?)",
        [
            ("node-a", "SL", json.dumps(["node-a"])),
            ("node-a", "SL", json.dumps(["node-c", "node-b", "node-c"])),
            ("node-a", "SL", json.dumps(["node-b"])),
        ],
    )
    conn.commit()
    conn.close()

    issues = extract(reasons_db, types=["gated"])

    assert len(issues) == 1
    assert issues[0]["description"] == (
        "Node is IN but antecedent(s) node-c, node-b are OUT"
    )


def test_extract_gated_skips_all_in(reasons_db):
    conn = sqlite3.connect(str(reasons_db))
    conn.execute(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        ("node-a", "Node A", "IN"),
    )
    conn.execute(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        ("node-b", "Node B", "IN"),
    )
    conn.execute(
        "INSERT INTO justifications (node_id, type, antecedents_json) VALUES (?, ?, ?)",
        ("node-a", "SL", json.dumps(["node-b"])),
    )
    conn.commit()
    conn.close()

    issues = extract(reasons_db, types=["gated"])
    assert len(issues) == 0


def test_filter_acceptance_gates_handles_missing_out_null_and_empty(reasons_db):
    conn = sqlite3.connect(str(reasons_db))
    conn.executemany(
        "INSERT INTO nodes (id, text, truth_value, reviewed_at, verified_at) VALUES (?, ?, ?, ?, ?)",
        [
            ("accepted", "Accepted", "IN", "2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00"),
            ("out", "Out", "OUT", "2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00"),
            ("null-time", "Null", "IN", None, "2026-01-02T00:00:00+00:00"),
            ("empty-time", "Empty", "IN", "", "2026-01-02T00:00:00+00:00"),
        ],
    )
    conn.commit()
    conn.close()
    issues = [
        {"belief_id": "accepted"}, {"belief_id": "out"},
        {"belief_id": "null-time"}, {"belief_id": "empty-time"},
        {"belief_id": "missing"},
        {"belief_id": "accepted vs out", "type": "contradiction"},
        {"belief_id": "accepted vs accepted", "type": "contradiction"},
    ]
    assert filter_acceptance_gates(reasons_db, issues, require_reviewed=True, require_verified=True) == [
        issues[0], issues[6]
    ]


@pytest.mark.parametrize(
    ("require_reviewed", "require_verified", "expected"),
    [
        (True, False, ["accepted", "review-only"]),
        (False, True, ["accepted", "verify-only"]),
        (False, False, ["accepted", "review-only", "verify-only", "out"]),
    ],
)
def test_filter_acceptance_gates_independent_requirements(
    reasons_db, require_reviewed, require_verified, expected
):
    with sqlite3.connect(str(reasons_db)) as conn:
        conn.executemany(
            "INSERT INTO nodes (id, text, truth_value, reviewed_at, verified_at) "
            "VALUES (?, ?, ?, ?, ?)",
            [
                ("accepted", "Accepted", "IN", "2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00"),
                ("review-only", "Review", "IN", "2026-01-01T00:00:00+00:00", ""),
                ("verify-only", "Verify", "IN", "", "2026-01-02T00:00:00+00:00"),
                ("out", "Out", "OUT", "2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00"),
            ],
        )
    issues = [{"belief_id": belief_id} for belief_id in ["accepted", "review-only", "verify-only", "out"]]
    result = filter_acceptance_gates(
        reasons_db, issues, require_reviewed=require_reviewed, require_verified=require_verified
    )
    assert [issue["belief_id"] for issue in result] == expected


def test_filter_acceptance_gates_preserves_order_and_requires_iso_timestamps(reasons_db):
    with sqlite3.connect(str(reasons_db)) as conn:
        conn.execute(
            "INSERT INTO nodes (id, text, truth_value, reviewed_at, verified_at) VALUES (?, ?, ?, ?, ?)",
            ("valid", "Valid", "IN", " 2026-01-01T00:00:00+00:00 ", "2026-01-02T00:00:00+00:00"),
        )
        conn.execute(
            "INSERT INTO nodes (id, text, truth_value, reviewed_at, verified_at) VALUES (?, ?, ?, ?, ?)",
            ("invalid", "Invalid", "IN", "not-a-timestamp", "2026-01-02T00:00:00+00:00"),
        )
    issues = [{"belief_id": "missing"}, {"belief_id": "valid"}, {"belief_id": "invalid"}]
    assert filter_acceptance_gates(reasons_db, issues) == [issues[1]]


def test_filter_acceptance_gates_missing_db_fails_fast(tmp_path):
    with pytest.raises(FileNotFoundError):
        filter_acceptance_gates(tmp_path / "missing.db", [{"belief_id": "node"}])


def test_extract_contradiction(reasons_db):
    conn = sqlite3.connect(str(reasons_db))
    conn.execute(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        ("node-a", "Yes", "IN"),
    )
    conn.execute(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        ("node-b", "No", "IN"),
    )
    conn.execute(
        "INSERT INTO nogoods (id, nodes_json) VALUES (?, ?)",
        ("nogood-a-b", json.dumps(["node-a", "node-b"])),
    )
    conn.commit()
    conn.close()

    issues = extract(reasons_db, types=["contradiction"])
    assert len(issues) == 1
    assert issues[0]["type"] == "contradiction"
    assert "node-a" in issues[0]["belief_id"]
    assert "node-b" in issues[0]["belief_id"]


def test_extract_contradiction_skips_resolved(reasons_db):
    conn = sqlite3.connect(str(reasons_db))
    conn.execute(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        ("node-a", "Yes", "IN"),
    )
    conn.execute(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        ("node-b", "No", "OUT"),
    )
    conn.execute(
        "INSERT INTO nogoods (id, nodes_json) VALUES (?, ?)",
        ("nogood-a-b", json.dumps(["node-a", "node-b"])),
    )
    conn.commit()
    conn.close()

    issues = extract(reasons_db, types=["contradiction"])
    assert len(issues) == 0


def test_extract_unreviewed(reasons_db):
    conn = sqlite3.connect(str(reasons_db))
    conn.execute(
        "INSERT INTO nodes (id, text, truth_value, created_at, reviewed_at) "
        "VALUES (?, ?, ?, ?, ?)",
        ("node-a", "Derived thing", "IN", "2026-01-01T00:00:00", ""),
    )
    conn.commit()
    conn.close()

    issues = extract(reasons_db, types=["unreviewed"])
    assert len(issues) == 1
    assert issues[0]["type"] == "unreviewed"


def test_extract_unreviewed_skips_reviewed(reasons_db):
    conn = sqlite3.connect(str(reasons_db))
    conn.execute(
        "INSERT INTO nodes (id, text, truth_value, created_at, reviewed_at) "
        "VALUES (?, ?, ?, ?, ?)",
        ("node-a", "Reviewed thing", "IN", "2026-01-01T00:00:00", "2026-01-02T00:00:00"),
    )
    conn.commit()
    conn.close()

    issues = extract(reasons_db, types=["unreviewed"])
    assert len(issues) == 0


def test_extract_type_filter(reasons_db):
    conn = sqlite3.connect(str(reasons_db))
    conn.execute(
        "INSERT INTO nodes (id, text, truth_value, created_at, reviewed_at) "
        "VALUES (?, ?, ?, ?, ?)",
        ("node-a", "Derived", "IN", "2026-01-01T00:00:00", ""),
    )
    conn.commit()
    conn.close()

    issues = extract(reasons_db, types=["gated"])
    assert len(issues) == 0
