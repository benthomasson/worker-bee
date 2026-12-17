"""Observe which access path SQLite chooses for a statement.

Nothing in worker-bee asserted how SQLite resolves a query, so an access path
that quietly degraded into a full table scan (missing index, wrong column
order, expression the index cannot serve) was invisible.  This module runs
``EXPLAIN QUERY PLAN`` and exposes the resulting plan instead of executing the
statement, which makes access-path quality observable.

``EXPLAIN QUERY PLAN`` only compiles the statement: SQLite returns one row per
plan step (``id``, ``parent``, ``notused``, ``detail``) and never runs it.
"""

from __future__ import annotations

import re
import sqlite3

from worker_bee.diagnostics import get_logger

logger = get_logger(__name__)

# Details that identify a full table scan.  SQLite words this per join order,
# e.g. "SCAN nodes" or "SCAN nodes USING INDEX idx_nodes_truth".
_SCAN_RE = re.compile(r"\bSCAN\b")
_SCAN_TABLE_RE = re.compile(r"\bSCAN\s+(\w+)")
# "SEARCH nodes USING INDEX idx_nodes_truth (truth_value=?)" or
# "SEARCH nodes USING COVERING INDEX idx_nodes_truth (truth_value=?)".
_SEARCH_RE = re.compile(r"\bSEARCH\b")
_INDEX_RE = re.compile(r"\bUSING\s+(?:COVERING\s+)?INDEX\s+(\S+)")
# Statements EXPLAIN QUERY PLAN accepts but does not plan.
_NON_PLANNABLE = (
    "insert", "update", "delete", "replace", "create", "drop", "alter", "vacuum",
)


class QueryPlanStep:
    """One row of an ``EXPLAIN QUERY PLAN`` result."""

    __slots__ = ("id", "parent", "detail")

    def __init__(self, id: int, parent: int, detail: str) -> None:
        self.id = id
        self.parent = parent
        self.detail = detail

    @property
    def is_scan(self) -> bool:
        """Whether the step scans a table rather than searching an index."""
        return bool(_SCAN_RE.search(self.detail))

    @property
    def searches_index(self) -> bool:
        """Whether the step is a ``SEARCH`` (index lookup, not a scan).

        A ``SCAN ... USING COVERING INDEX`` step still reads the whole table (or
        index); naming an index does not make it a search.
        """
        return bool(_SEARCH_RE.search(self.detail))

    @property
    def index_name(self) -> str | None:
        """The index this step names, or ``None``.

        A ``SCAN ... USING COVERING INDEX`` names an index but still traverses
        all of it, so pair this with :attr:`searches_index` (or use
        :attr:`uses_index`) before concluding the plan is index-driven.
        """
        match = _INDEX_RE.search(self.detail)
        return match.group(1) if match else None

    @property
    def uses_index(self) -> bool:
        """Whether the step searches through an index."""
        return self.searches_index and self.index_name is not None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QueryPlanStep):
            return NotImplemented
        return (self.id, self.parent, self.detail) == (
            other.id, other.parent, other.detail,
        )

    def __repr__(self) -> str:
        return (
            f"QueryPlanStep(id={self.id}, parent={self.parent}, "
            f"detail={self.detail!r})"
        )


def explain_query_plan(
    conn: sqlite3.Connection,
    sql: str,
    params: tuple | list = (),
) -> list[QueryPlanStep]:
    """Return the access path SQLite would use for *sql*.

    The statement is compiled, not executed.  ``params`` must match *sql* so
    that parameter binding is planned exactly as it would be at run time.
    """
    stripped = sql.lstrip().lower()
    if stripped.startswith(_NON_PLANNABLE):
        raise ValueError(f"statement cannot be planned: {sql.strip()[:40]!r}")
    rows = conn.execute(f"EXPLAIN QUERY PLAN {sql}", tuple(params)).fetchall()
    steps = [QueryPlanStep(id=row[0], parent=row[1], detail=row[3]) for row in rows]
    logger.debug("query plan for %r: %s", sql.strip()[:60], describe_plan(steps))
    return steps


def describe_plan(steps: list[QueryPlanStep]) -> str:
    """Render a plan as a compact, human-readable access-path summary."""
    return "; ".join(step.detail for step in steps)


def plan_indexes(steps: list[QueryPlanStep]) -> list[str]:
    """Return the names of the indexes a plan searches through, in plan order."""
    return [step.index_name for step in steps if step.uses_index]


def scanned_tables(steps: list[QueryPlanStep]) -> list[str]:
    """Return the tables a plan reaches by scanning them in full."""
    tables: list[str] = []
    for step in steps:
        match = _SCAN_TABLE_RE.search(step.detail)
        if match:
            tables.append(match.group(1))
    return tables


def assert_uses_index(
    conn: sqlite3.Connection,
    sql: str,
    params: tuple | list = (),
    *,
    index: str | None = None,
) -> list[QueryPlanStep]:
    """Assert the statement reaches its data through an index.

    When *index* is given that specific index must appear in the plan.
    Returns the plan so callers can inspect the full access path.
    """
    steps = explain_query_plan(conn, sql, params)
    indexes = plan_indexes(steps)
    if not indexes:
        raise AssertionError(
            f"expected an index access path, got: {describe_plan(steps) or '<empty plan>'}"
        )
    if index is not None and index not in indexes:
        raise AssertionError(
            f"expected index {index!r}, got {indexes!r} ({describe_plan(steps)})"
        )
    return steps
