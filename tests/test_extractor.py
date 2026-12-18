"""Tests for the extractor module."""

import io
import json
import logging
import sqlite3

import pytest

from worker_bee.diagnostics import configure_logging, reset_logging

from worker_bee.extractor import (
    ACCEPTANCE_GATES_SQL,
    COUNT_IN_MEMBERS_SQL,
    FIND_GATED_SQL,
    access_paths,
    extract,
    filter_acceptance_gates,
)
from worker_bee.query_plan import (
    QueryPlanStep,
    assert_uses_index,
    explain_query_plan,
    plan_indexes,
    scanned_tables,
)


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


def test_normalize_iso_rewrites_z_designator():
    from worker_bee.extractor import _normalize_iso

    assert _normalize_iso("2026-01-01T00:00:00Z") == "2026-01-01T00:00:00+00:00"
    assert _normalize_iso("2026-01-01T00:00:00+00:00") == "2026-01-01T00:00:00+00:00"
    assert _normalize_iso("2026-01-01T00:00:00") == "2026-01-01T00:00:00"
    assert _normalize_iso("2026-01-01T00:00:00z") == "2026-01-01T00:00:00z"
    assert _normalize_iso(None) is None
    assert _normalize_iso(1234) == 1234


def test_filter_acceptance_gates_accepts_z_suffix_timestamps(reasons_db):
    """Trailing 'Z' must be accepted on Python 3.10 where fromisoformat rejects it."""
    with sqlite3.connect(str(reasons_db)) as conn:
        conn.execute(
            "INSERT INTO nodes (id, text, truth_value, reviewed_at, verified_at) "
            "VALUES (?, ?, ?, ?, ?)",
            ("zulu", "Zulu", "IN", "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"),
        )
    issues = [{"belief_id": "zulu"}]
    assert filter_acceptance_gates(
        reasons_db, issues, require_reviewed=True, require_verified=True
    ) == [issues[0]]


def test_iso_to_ts_parses_z_suffix():
    from worker_bee.extractor import _iso_to_ts

    assert _iso_to_ts("2026-01-01T00:00:00Z") == _iso_to_ts("2026-01-01T00:00:00+00:00")
    assert _iso_to_ts("2026-01-01T00:00:00Z") > 0.0
    assert _iso_to_ts("2026-01-01T00:00:00") > 0.0
    assert _iso_to_ts("not-a-timestamp") == 0.0
    assert _iso_to_ts(None) == 0.0
    assert _iso_to_ts(1234) == 0.0


def test_extract_stale_handles_z_suffix_created_at(reasons_db, tmp_path):
    """A future 'Z' created_at must not be treated as epoch 0 (always stale)."""
    source = tmp_path / "source.md"
    source.write_text("content")

    conn = sqlite3.connect(str(reasons_db))
    conn.execute(
        "INSERT INTO nodes (id, text, truth_value, source, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        ("node-a", "Future belief", "IN", str(source), "2999-01-01T00:00:00Z"),
    )
    conn.commit()
    conn.close()

    assert extract(reasons_db, types=["stale"]) == []


@pytest.fixture
def extractor_warnings():
    """Collect WARNING records emitted by the extractor module logger."""
    records: list[logging.LogRecord] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _Collect()
    extractor_logger = logging.getLogger("worker_bee.extractor")
    previous_level = extractor_logger.level
    extractor_logger.setLevel(logging.WARNING)
    extractor_logger.addHandler(handler)
    try:
        yield records
    finally:
        extractor_logger.removeHandler(handler)
        extractor_logger.setLevel(previous_level)


@pytest.mark.parametrize(
    "antecedents_json",
    [json.dumps({"node-b": "OUT"}), json.dumps("node-b"), json.dumps(3), json.dumps(None)],
)
def test_extract_gated_skips_non_list_antecedents(
    reasons_db, antecedents_json, extractor_warnings
):
    conn = sqlite3.connect(str(reasons_db))
    conn.execute(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        ("node-a", "Node A", "IN"),
    )
    conn.execute(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        ("node-b", "Node B", "OUT"),
    )
    conn.execute(
        "INSERT INTO justifications (node_id, type, antecedents_json) VALUES (?, ?, ?)",
        ("node-a", "SL", antecedents_json),
    )
    conn.commit()
    conn.close()

    assert extract(reasons_db, types=["gated"]) == []
    assert any(
        "antecedents_json" in record.getMessage()
        for record in extractor_warnings
        if record.levelno == logging.WARNING
    )


@pytest.mark.parametrize(
    "nodes_json",
    [json.dumps({"node-a": "IN", "node-b": "IN"}), json.dumps("node-a"), json.dumps(5), json.dumps(None)],
)
def test_extract_contradiction_skips_non_list_members(
    reasons_db, nodes_json, extractor_warnings
):
    conn = sqlite3.connect(str(reasons_db))
    conn.executemany(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        [("node-a", "Yes", "IN"), ("node-b", "No", "IN")],
    )
    conn.execute(
        "INSERT INTO nogoods (id, nodes_json) VALUES (?, ?)",
        ("nogood-malformed", nodes_json),
    )
    conn.commit()
    conn.close()

    assert extract(reasons_db, types=["contradiction"]) == []
    assert any(
        "nodes_json" in record.getMessage()
        for record in extractor_warnings
        if record.levelno == logging.WARNING
    )


@pytest.mark.parametrize(
    "antecedents_json",
    ['{"node-b":', '["node-b"', "not json", '{"node-b": "OUT"}'],
)
def test_extract_gated_skips_unparseable_antecedents(
    reasons_db, antecedents_json, extractor_warnings
):
    conn = sqlite3.connect(str(reasons_db))
    conn.execute(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        ("node-a", "Node A", "IN"),
    )
    conn.execute(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        ("node-b", "Node B", "OUT"),
    )
    conn.execute(
        "INSERT INTO justifications (node_id, type, antecedents_json) VALUES (?, ?, ?)",
        ("node-a", "SL", antecedents_json),
    )
    conn.commit()
    conn.close()

    assert extract(reasons_db, types=["gated"]) == []
    assert any(
        "antecedents_json" in record.getMessage()
        for record in extractor_warnings
        if record.levelno == logging.WARNING
    )


@pytest.mark.parametrize(
    "nodes_json",
    ['{"node-a":', '["node-a",', "not json", '{"node-a": "IN"}'],
)
def test_extract_contradiction_skips_unparseable_members(
    reasons_db, nodes_json, extractor_warnings
):
    conn = sqlite3.connect(str(reasons_db))
    conn.executemany(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        [("node-a", "Yes", "IN"), ("node-b", "No", "IN")],
    )
    conn.execute(
        "INSERT INTO nogoods (id, nodes_json) VALUES (?, ?)",
        ("nogood-broken", nodes_json),
    )
    conn.commit()
    conn.close()

    assert extract(reasons_db, types=["contradiction"]) == []
    assert any(
        "nodes_json" in record.getMessage()
        for record in extractor_warnings
        if record.levelno == logging.WARNING
    )


@pytest.mark.parametrize(
    "antecedents_json",
    [json.dumps([{"id": "node-b"}]), json.dumps([1, 2]), json.dumps(["node-b", None])],
)
def test_extract_gated_skips_non_string_antecedents(
    reasons_db, antecedents_json, extractor_warnings
):
    conn = sqlite3.connect(str(reasons_db))
    conn.execute(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        ("node-a", "Node A", "IN"),
    )
    conn.execute(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        ("node-b", "Node B", "OUT"),
    )
    conn.execute(
        "INSERT INTO justifications (node_id, type, antecedents_json) VALUES (?, ?, ?)",
        ("node-a", "SL", antecedents_json),
    )
    conn.commit()
    conn.close()

    assert extract(reasons_db, types=["gated"]) == []
    assert any(
        "antecedents_json" in record.getMessage()
        for record in extractor_warnings
        if record.levelno == logging.WARNING
    )


@pytest.mark.parametrize(
    "nodes_json",
    [json.dumps([{"id": "node-a"}, {"id": "node-b"}]), json.dumps([1, 2]), json.dumps(["node-a", None])],
)
def test_extract_contradiction_skips_non_string_members(
    reasons_db, nodes_json, extractor_warnings
):
    conn = sqlite3.connect(str(reasons_db))
    conn.executemany(
        "INSERT INTO nodes (id, text, truth_value) VALUES (?, ?, ?)",
        [("node-a", "Yes", "IN"), ("node-b", "No", "IN")],
    )
    conn.execute(
        "INSERT INTO nogoods (id, nodes_json) VALUES (?, ?)",
        ("nogood-nonstring", nodes_json),
    )
    conn.commit()
    conn.close()

    assert extract(reasons_db, types=["contradiction"]) == []
    assert any(
        "nodes_json" in record.getMessage()
        for record in extractor_warnings
        if record.levelno == logging.WARNING
    )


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


def test_access_paths_explains_every_extractor_statement(reasons_db):
    paths = access_paths(reasons_db)

    assert set(paths) == {
        "acceptance_gates", "gated", "gated_out", "nogoods", "count_in_members",
        "stale", "unreviewed",
    }
    for name, steps in paths.items():
        assert steps, f"{name} produced no query plan"
        assert all(isinstance(step, QueryPlanStep) for step in steps)


def test_access_paths_narrows_to_requested_types(reasons_db):
    paths = access_paths(reasons_db, types=["unreviewed"])

    # Acceptance gating applies to any extraction result, so its lookup stays;
    # tables no requested extract type reads are not planned.
    assert set(paths) == {"acceptance_gates", "unreviewed"}

    assert set(access_paths(reasons_db, types=[])) == {
        "acceptance_gates", "gated", "gated_out", "nogoods", "count_in_members",
        "stale", "unreviewed",
    }


def test_acceptance_gate_lookup_searches_the_id_index(reasons_db):
    conn = sqlite3.connect(str(reasons_db))
    try:
        steps = assert_uses_index(
            conn,
            ACCEPTANCE_GATES_SQL.format(placeholders="?, ?"),
            ("node-a", "node-b"),
        )
    finally:
        conn.close()

    # Which index SQLite names for the primary key is version specific, so only
    # the structural claim (index search, no full scan) is asserted.
    assert plan_indexes(steps)
    assert scanned_tables(steps) == []


def test_contradiction_lookups_search_the_id_index(reasons_db):
    conn = sqlite3.connect(str(reasons_db))
    try:
        steps = assert_uses_index(
            conn,
            COUNT_IN_MEMBERS_SQL.format(placeholders="?, ?"),
            ("node-a", "node-b"),
        )
    finally:
        conn.close()

    assert plan_indexes(steps)
    assert scanned_tables(steps) == []


def test_gated_extraction_joins_on_the_node_id_index(reasons_db):
    conn = sqlite3.connect(str(reasons_db))
    try:
        steps = explain_query_plan(conn, FIND_GATED_SQL)
    finally:
        conn.close()

    # The nodes lookup is an index search; the justifications side is read in
    # rowid order, which the plan may report as a scan of that table (via its
    # alias), depending on SQLite's chosen join order.
    assert plan_indexes(steps)
    assert "nodes" not in scanned_tables(steps)


def test_access_paths_missing_db(tmp_path):
    with pytest.raises(FileNotFoundError):
        access_paths(tmp_path / "nonexistent.db")


def test_extract_reports_access_paths_at_debug(reasons_db):
    stream = io.StringIO()
    configure_logging("debug", stream=stream)
    try:
        issues = extract(reasons_db)
    finally:
        reset_logging()

    assert issues == []
    # Assert that a plan was reported per planned statement rather than matching
    # SQLite's version-specific plan wording.
    written = stream.getvalue()
    for name in ("acceptance_gates", "gated", "nogoods", "stale", "unreviewed"):
        assert f"{name} access path:" in written


def test_extract_survives_partial_database_at_debug(tmp_path):
    """An unplannable statement must not turn the diagnostic into a failure."""
    db_path = tmp_path / "partial.db"
    # nodes lacks verified_at, so the acceptance-gate statement cannot be
    # planned; the unreviewed statement itself is satisfied by this schema.
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE nodes (id TEXT, text TEXT, source TEXT, truth_value TEXT, "
        "created_at TEXT, reviewed_at TEXT)"
    )
    conn.close()

    stream = io.StringIO()
    configure_logging("debug", stream=stream)
    try:
        issues = extract(db_path, types=["unreviewed"])
    finally:
        reset_logging()

    assert issues == []
    assert "access path unavailable" in stream.getvalue()


def test_extract_plans_only_the_requested_types_at_debug(tmp_path):
    """Tables a requested type does not read must not be planned."""
    db_path = tmp_path / "nodes_only.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE nodes (id TEXT PRIMARY KEY, text TEXT, source TEXT, "
        "truth_value TEXT, verified_at TEXT, created_at TEXT, reviewed_at TEXT)"
    )
    conn.close()

    stream = io.StringIO()
    configure_logging("debug", stream=stream)
    try:
        issues = extract(db_path, types=["unreviewed"])
    finally:
        reset_logging()

    assert issues == []
    written = stream.getvalue()
    assert "unreviewed access path:" in written
    # justifications/nogoods do not exist here, so planning the gated or
    # contradiction statements would have warned about a missing table.
    assert "access path unavailable" not in written
    assert "gated access path:" not in written
