"""Tests for query-plan (access-path) observation."""

import sqlite3

import pytest

from worker_bee import query_plan


@pytest.fixture
def conn():
    connection = sqlite3.connect(":memory:")
    connection.executescript("""
        CREATE TABLE nodes (
            id TEXT PRIMARY KEY,
            truth_value TEXT NOT NULL DEFAULT 'IN',
            reviewed_at TEXT DEFAULT ''
        );
        CREATE TABLE logs (
            id INTEGER PRIMARY KEY,
            message TEXT
        );
        CREATE INDEX idx_logs_message ON logs(message);
    """)
    yield connection
    connection.close()


def test_plan_step_parses_index_and_scan_details():
    search = query_plan.QueryPlanStep(1, 0, "SEARCH nodes USING INDEX idx_nodes_id (id=?)")
    covering = query_plan.QueryPlanStep(1, 0, "SEARCH nodes USING COVERING INDEX idx_nodes (id=?)")
    covering_scan = query_plan.QueryPlanStep(1, 0, "SCAN nodes USING COVERING INDEX sqlite_autoindex_nodes_1")
    scan = query_plan.QueryPlanStep(1, 0, "SCAN nodes")

    assert search.uses_index is True
    assert search.is_scan is False
    assert search.index_name == "idx_nodes_id"
    assert covering.index_name == "idx_nodes"
    assert covering_scan.is_scan is True
    assert covering_scan.uses_index is False
    assert scan.uses_index is False
    assert scan.is_scan is True


def test_explain_query_plan_reports_primary_key_search(conn):
    steps = query_plan.explain_query_plan(
        conn, "SELECT id FROM nodes WHERE id = ?", ("a",)
    )

    assert [step.index_name for step in steps] == ["sqlite_autoindex_nodes_1"]
    assert steps[0].uses_index is True
    assert steps[0].is_scan is False


def test_explain_query_plan_reports_full_table_scan(conn):
    steps = query_plan.explain_query_plan(conn, "SELECT id FROM nodes")

    # SQLite may satisfy id-only reads from a covering index, but a SCAN is
    # still a full traversal: it is not an index search.
    assert steps[0].is_scan is True
    assert steps[0].searches_index is False
    assert steps[0].uses_index is False
    assert query_plan.plan_indexes(steps) == []
    assert query_plan.scanned_tables(steps) == ["nodes"]


def test_explain_query_plan_does_not_execute_the_statement(conn):
    """Planning compiles the statement; it must not run it."""
    def explode():
        raise AssertionError("statement was executed")

    conn.create_function("explode", 0, explode)
    steps = query_plan.explain_query_plan(conn, "SELECT explode() AS value")

    assert steps
    assert conn.execute("SELECT COUNT(*) FROM logs").fetchone()[0] == 0


def test_explain_query_plan_rejects_non_plannable_statements(conn):
    with pytest.raises(ValueError):
        query_plan.explain_query_plan(conn, "DELETE FROM nodes")


def test_assert_uses_index_returns_plan_for_indexed_lookup(conn):
    steps = query_plan.assert_uses_index(
        conn,
        "SELECT id FROM logs WHERE message = ?",
        ("hello",),
        index="idx_logs_message",
    )

    assert query_plan.plan_indexes(steps) == ["idx_logs_message"]


def test_assert_uses_index_rejects_full_table_scan(conn):
    with pytest.raises(AssertionError) as excinfo:
        query_plan.assert_uses_index(conn, "SELECT id FROM logs")

    assert "SCAN logs" in str(excinfo.value)


def test_assert_uses_index_rejects_unexpected_index(conn):
    with pytest.raises(AssertionError) as excinfo:
        query_plan.assert_uses_index(
            conn, "SELECT id FROM logs WHERE message = ?", ("x",), index="other_idx"
        )

    assert "other_idx" in str(excinfo.value)


def test_describe_plan_joins_step_details():
    steps = [
        query_plan.QueryPlanStep(1, 0, "SCAN logs"),
        query_plan.QueryPlanStep(2, 0, "SEARCH nodes USING INDEX idx_nodes (id=?)"),
    ]

    assert query_plan.describe_plan(steps) == (
        "SCAN logs; SEARCH nodes USING INDEX idx_nodes (id=?)"
    )
