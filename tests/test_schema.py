"""Tests for schema-resolved read identifiers.

The belief-store read paths must not depend on the physical spelling of tables
and columns: identifiers are resolved from the live schema, a renamed
identifier is followed, and a genuinely absent one raises a diagnosable error
instead of a bare ``sqlite3.OperationalError``.
"""

import json
import sqlite3

import pytest

from tests.schema_fixtures import (
    CANONICAL_SCHEMA,
    RENAMED_SCHEMA,
    make_db as _make_db,
    seed as _seed,
)
from worker_bee.schema import ReadSchema, SchemaError, read_schema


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


def test_nodes_json_does_not_resolve_to_bare_nodes_column(tmp_path):
    """A `nodes` column is not accepted as the nogoods member list.

    Accepting it would silently match an unrelated physical `nodes` column
    instead of the logical member list.
    """
    conn = _make_db(
        tmp_path / "reasons.db",
        """
        CREATE TABLE nodes (
            id TEXT PRIMARY KEY,
            text TEXT NOT NULL,
            truth_value TEXT NOT NULL DEFAULT 'IN'
        );
        CREATE TABLE nogoods (
            id TEXT PRIMARY KEY,
            nodes TEXT NOT NULL DEFAULT '[]'
        );
        """,
    )
    schema = read_schema(conn)

    with pytest.raises(SchemaError) as excinfo:
        schema.column("nogoods", "nodes_json")

    assert "nogoods.nodes_json" in str(excinfo.value)
    conn.close()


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


def test_extract_reports_missing_column_identifier(tmp_path):
    """A missing column (not just a missing table) is also diagnosed."""
    from worker_bee.extractor import extract

    db = tmp_path / "reasons.db"
    conn = _make_db(
        db,
        """
        CREATE TABLE nodes (
            id TEXT PRIMARY KEY,
            text TEXT NOT NULL,
            truth_value TEXT NOT NULL DEFAULT 'IN',
            source TEXT DEFAULT '',
            created_at TEXT DEFAULT ''
        );
        CREATE TABLE justifications (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            node_id TEXT NOT NULL REFERENCES nodes(id),
            type TEXT NOT NULL,
            antecedents_json TEXT NOT NULL DEFAULT '[]'
        );
        """,
    )
    conn.close()

    # `nogoods` is absent entirely; drop it from the requested types so the
    # missing *column* (nodes.verified_at) is what the read path trips on.
    with pytest.raises(SchemaError) as excinfo:
        extract(db, types=["gated"])
    message = str(excinfo.value)
    assert "nodes.verified_at" in message
    assert "available columns" in message


def test_review_unreviewed_follows_renamed_schema(tmp_path, capsys):
    from worker_bee.reviewer import review_unreviewed

    db = tmp_path / "reasons.db"
    conn = _make_db(db, RENAMED_SCHEMA)
    _seed(conn, schema="renamed")
    conn.close()

    # dry_run prints the batch instead of dispatching, so this exercises the
    # schema-resolved read path without an LLM call.
    assert review_unreviewed(db, dry_run=True) == []
    assert "kept" in capsys.readouterr().out


def test_fixer_verify_result_follows_renamed_schema(tmp_path):
    from worker_bee.fixer import _get_verify_result

    db = tmp_path / "reasons.db"
    conn = _make_db(db, RENAMED_SCHEMA)
    _seed(conn, schema="renamed")
    conn.execute(
        "UPDATE node SET metadata = ? WHERE belief_id = ?",
        (json.dumps({"verify_result": {"verified": True}}), "kept"),
    )
    conn.commit()
    conn.close()

    assert _get_verify_result(str(db), "kept") == {"verified": True}
    assert _get_verify_result(str(db), "missing") == {}


def test_belief_store_reads_follow_renamed_schema(tmp_path):
    from worker_bee.tools import BeliefStore

    db = tmp_path / "reasons.db"
    conn = _make_db(db, RENAMED_SCHEMA)
    _seed(conn, schema="renamed")
    conn.close()

    # Construct without paths so the store does not initialize the canonical
    # reasons schema over the renamed one under test.
    store = BeliefStore()
    store.local_path = str(db)
    store.hive_path = None

    assert store._get_ids(str(db)) == {"kept", "dropped"}
    assert store.id_exists_in_local("kept") is True
    assert store.id_exists_in_local("missing") is False
    assert store.id_exists_in_hive("kept") is False

