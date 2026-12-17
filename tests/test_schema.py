"""Tests for schema-resolved read identifiers.

The belief-store read paths must not depend on the physical spelling of tables
and columns: identifiers are resolved from the live schema, a renamed
identifier is followed, and a genuinely absent one raises a diagnosable error
instead of a bare ``sqlite3.OperationalError``.
"""

import json
import sqlite3

import pytest

from worker_bee.schema import ReadSchema, SchemaError, read_schema


CANONICAL_SCHEMA = """
    CREATE TABLE nodes (
        id TEXT PRIMARY KEY,
        text TEXT NOT NULL,
        truth_value TEXT NOT NULL DEFAULT 'IN',
        source TEXT DEFAULT '',
        source_hash TEXT DEFAULT '',
        created_at TEXT DEFAULT '',
        reviewed_at TEXT DEFAULT '',
        verified_at TEXT DEFAULT ''
    );
    CREATE TABLE justifications (
        rowid INTEGER PRIMARY KEY AUTOINCREMENT,
        node_id TEXT NOT NULL REFERENCES nodes(id),
        type TEXT NOT NULL,
        antecedents_json TEXT NOT NULL DEFAULT '[]'
    );
    CREATE TABLE nogoods (
        id TEXT PRIMARY KEY,
        nodes_json TEXT NOT NULL DEFAULT '[]'
    );
"""

# Same logical content, different physical identifiers: `node` (not `nodes`),
# `belief_id` (not `id`), `truth` (not `truth_value`), `antecedents` /
# `node_list` (not the *_json spellings).
RENAMED_SCHEMA = """
    CREATE TABLE node (
        belief_id TEXT PRIMARY KEY,
        text TEXT NOT NULL,
        truth TEXT NOT NULL DEFAULT 'IN',
        source TEXT DEFAULT '',
        source_hash TEXT DEFAULT '',
        created_at TEXT DEFAULT '',
        reviewed_at TEXT DEFAULT '',
        verified_at TEXT DEFAULT ''
    );
    CREATE TABLE justification (
        rowid INTEGER PRIMARY KEY AUTOINCREMENT,
        node_id TEXT NOT NULL REFERENCES node(belief_id),
        type TEXT NOT NULL,
        antecedents TEXT NOT NULL DEFAULT '[]'
    );
    CREATE TABLE nogood (
        id TEXT PRIMARY KEY,
        node_list TEXT NOT NULL DEFAULT '[]'
    );
"""


def _make_db(path, schema):
    conn = sqlite3.connect(str(path))
    conn.executescript(schema)
    conn.commit()
    return conn


def _seed(conn, *, schema="canonical"):
    if schema == "canonical":
        conn.execute(
            "INSERT INTO nodes (id, text, truth_value, source, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            ("kept", "Kept node", "IN", "s.md", "2026-01-01T00:00:00"),
        )
        conn.execute(
            "INSERT INTO nodes (id, text, truth_value, source, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            ("dropped", "Dropped node", "OUT", "s.md", "2026-01-01T00:00:00"),
        )
        conn.execute(
            "INSERT INTO justifications (node_id, type, antecedents_json) VALUES (?, ?, ?)",
            ("kept", "SL", json.dumps(["dropped"])),
        )
        conn.execute(
            "INSERT INTO nogoods (id, nodes_json) VALUES (?, ?)",
            ("ng", json.dumps(["kept", "dropped"])),
        )
    else:
        conn.execute(
            "INSERT INTO node (belief_id, text, truth, source, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            ("kept", "Kept node", "IN", "s.md", "2026-01-01T00:00:00"),
        )
        conn.execute(
            "INSERT INTO node (belief_id, text, truth, source, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            ("dropped", "Dropped node", "OUT", "s.md", "2026-01-01T00:00:00"),
        )
        conn.execute(
            "INSERT INTO justification (node_id, type, antecedents) VALUES (?, ?, ?)",
            ("kept", "SL", json.dumps(["dropped"])),
        )
        conn.execute(
            "INSERT INTO nogood (id, node_list) VALUES (?, ?)",
            ("ng", json.dumps(["kept", "dropped"])),
        )
    conn.commit()


# ---------------------------------------------------------------------------
# Resolution primitives
# ---------------------------------------------------------------------------


def test_read_schema_resolves_canonical_identifiers(tmp_path):
    conn = _make_db(tmp_path / "reasons.db", CANONICAL_SCHEMA)
    schema = read_schema(conn)

    assert schema.table("nodes") == "nodes"
    assert schema.table("justifications") == "justifications"
    assert schema.table("nogoods") == "nogoods"
    assert schema.column("nodes", "truth_value") == "truth_value"
    conn.close()


def test_select_aliases_physical_columns_back_to_logical_names(tmp_path):
    """Row keys stay stable when the physical column is spelled differently."""
    conn = _make_db(tmp_path / "reasons.db", RENAMED_SCHEMA)
    _seed(conn, schema="renamed")
    conn.row_factory = sqlite3.Row
    schema = read_schema(conn)

    fields = schema.select(("nodes", "id"), ("nodes", "truth_value"))
    row = conn.execute(
        f"SELECT {fields} FROM {schema.table_ref('nodes')} "
        f"WHERE {schema.column_ref('nodes', 'id')} = ?",
        ("kept",),
    ).fetchone()

    assert row["id"] == "kept"
    assert row["truth_value"] == "IN"
    conn.close()


def test_equal_physical_name_keeps_plain_column_reference(tmp_path):
    conn = _make_db(tmp_path / "reasons.db", CANONICAL_SCHEMA)
    schema = read_schema(conn)

    assert schema.column_ref("nodes", "id") == '"id"'
    assert schema.column_ref("nodes", "id", "n") == 'n."id"'
    assert schema.select(("nodes", "id")) == '"id" AS "id"'
    conn.close()


def test_infers_aliases_but_qualified_fields_still_resolve(tmp_path):
    conn = _make_db(tmp_path / "reasons.db", RENAMED_SCHEMA)
    schema = read_schema(conn)

    fields = schema.select(
        ("justifications", "node_id", "j"),
        ("nodes", "id", "n"),
    )
    assert fields == 'j."node_id" AS "node_id", n."belief_id" AS "id"'
    conn.close()


def test_missing_table_raises_schema_error_listing_available(tmp_path):
    conn = _make_db(tmp_path / "reasons.db", CANONICAL_SCHEMA)
    schema = read_schema(conn)

    with pytest.raises(SchemaError) as excinfo:
        schema.table("nogood_members")

    message = str(excinfo.value)
    assert "nogood_members" in message
    assert "available tables" in message
    conn.close()


def test_missing_column_raises_schema_error_listing_available(tmp_path):
    conn = _make_db(tmp_path / "reasons.db", CANONICAL_SCHEMA)
    schema = read_schema(conn)

    with pytest.raises(SchemaError) as excinfo:
        schema.column("nodes", "retracted_reason")

    message = str(excinfo.value)
    assert "nodes.retracted_reason" in message
    assert "available columns" in message
    conn.close()


def test_read_schema_is_a_snapshot_dataclass():
    schema = ReadSchema(tables={"nodes": "nodes"}, columns={"nodes": {"id": "id"}})
    assert schema.table("nodes") == "nodes"
    assert schema.column("nodes", "id") == "id"


# ---------------------------------------------------------------------------
# End-to-end: read paths follow a renamed schema
# ---------------------------------------------------------------------------


def test_filter_acceptance_gates_follows_renamed_schema(tmp_path):
    from worker_bee.extractor import filter_acceptance_gates

    db = tmp_path / "reasons.db"
    conn = _make_db(db, RENAMED_SCHEMA)
    _seed(conn, schema="renamed")
    conn.execute(
        "UPDATE node SET reviewed_at = ?, verified_at = ? WHERE belief_id = ?",
        ("2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00", "kept"),
    )
    conn.commit()
    conn.close()

    issues = [{"belief_id": "kept"}, {"belief_id": "dropped"}]
    assert filter_acceptance_gates(db, issues) == [issues[0]]


def test_extract_follows_renamed_schema(tmp_path):
    from worker_bee.extractor import extract

    db = tmp_path / "reasons.db"
    conn = _make_db(db, RENAMED_SCHEMA)
    _seed(conn, schema="renamed")
    conn.close()

    types = sorted(issue["type"] for issue in extract(db))
    assert types == ["gated", "unreviewed"]

    gated = [i for i in extract(db, types=["gated"])]
    assert gated == [
        {
            "id": "gated-0",
            "type": "gated",
            "belief_id": "kept",
            "belief_text": "Kept node",
            "source_files": ["s.md"],
            "description": "Node is IN but antecedent(s) dropped are OUT",
        }
    ]


def test_find_contradictions_follows_renamed_schema(tmp_path):
    from worker_bee.extractor import extract

    db = tmp_path / "reasons.db"
    conn = _make_db(db, RENAMED_SCHEMA)
    _seed(conn, schema="renamed")
    # Make both nogood members IN so the contradiction is reported.
    conn.execute("UPDATE node SET truth = 'IN' WHERE belief_id = 'dropped'")
    conn.commit()
    conn.close()

    contradictions = extract(db, types=["contradiction"])
    assert [issue["type"] for issue in contradictions] == ["contradiction"]
    assert contradictions[0]["belief_id"] == "kept vs dropped"


def test_trace_belief_follows_renamed_schema(tmp_path):
    from worker_bee.tracer import trace_belief

    db = tmp_path / "reasons.db"
    conn = _make_db(db, RENAMED_SCHEMA)
    _seed(conn, schema="renamed")
    conn.close()

    # No source file on disk: the trace still resolves the belief itself.
    result = trace_belief(db, "kept")
    assert result.belief_id == "kept"
    assert result.belief_text == "Kept node"
    assert result.source == "s.md"


def test_find_unverified_gated_follows_renamed_schema(tmp_path):
    from worker_bee.verifier import _find_unverified_gated

    db = tmp_path / "reasons.db"
    conn = _make_db(db, RENAMED_SCHEMA)
    _seed(conn, schema="renamed")
    conn.close()

    assert _find_unverified_gated(str(db)) == ["kept"]


def test_extract_reports_missing_schema_identifier(tmp_path):
    """A schema too old or new to serve a read path fails diagnosably."""
    from worker_bee.extractor import extract

    db = tmp_path / "reasons.db"
    conn = _make_db(
        db,
        "CREATE TABLE nodes (id TEXT PRIMARY KEY, text TEXT NOT NULL);",
    )
    conn.close()

    with pytest.raises(SchemaError) as excinfo:
        extract(db)
    message = str(excinfo.value)
    assert "belief store schema has no" in message
    assert "available" in message
