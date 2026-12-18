"""Resolve belief-store SQL identifiers from the live database schema.

The read paths in :mod:`worker_bee.extractor`, :mod:`worker_bee.tracer`,
:mod:`worker_bee.verifier`, :mod:`worker_bee.reviewer`, :mod:`worker_bee.fixer`,
and :mod:`worker_bee.tools` used to embed fixed table and column names in their
SQL.  Any schema change (a renamed table, an aliased column) then surfaced only
as an opaque ``sqlite3.OperationalError`` raised from deep inside a query, and a
genuinely absent identifier was indistinguishable from a typo.

This module resolves every identifier from ``sqlite_master`` and ``PRAGMA
table_info`` instead, so that:

* a renamed or aliased identifier is followed rather than assumed, and
* a missing identifier raises :class:`SchemaError` naming the identifier and
  listing what the database actually provides.

Select lists alias each physical column back to its logical name, so row
access in the callers (``row["truth_value"]``) is stable regardless of the
physical spelling.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

# Logical table name -> accepted physical spellings, canonical first.  Keeping
# the alternatives here (instead of inside each query) is what lets the schema
# evolve: a renamed identifier needs a new spelling, not a query rewrite.
_TABLE_ALIASES: dict[str, tuple[str, ...]] = {
    "nodes": ("nodes", "node"),
    "justifications": ("justifications", "justification"),
    "nogoods": ("nogoods", "nogood"),
}

# Logical column name -> accepted physical spellings, canonical first.
_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "id": ("id", "belief_id"),
    "text": ("text", "belief_text"),
    "source": ("source",),
    "source_hash": ("source_hash",),
    "created_at": ("created_at",),
    "updated_at": ("updated_at",),
    "reviewed_at": ("reviewed_at",),
    "verified_at": ("verified_at",),
    "truth_value": ("truth_value", "truth"),
    "node_id": ("node_id",),
    "antecedents_json": ("antecedents_json", "antecedents"),
    # Deliberately no bare "nodes" spelling: in a nogoods table that would be
    # ambiguous with the unrelated nodes table/column vocabulary.
    "nodes_json": ("nodes_json", "node_list"),
    "metadata_json": ("metadata_json", "metadata"),
}


class SchemaError(RuntimeError):
    """A table or column required by a read path is absent from the schema."""


def _quote_identifier(name: str) -> str:
    """Quote an SQLite identifier, escaping embedded double quotes."""
    return '"' + name.replace('"', '""') + '"'


def _table_alias(table: str) -> tuple[str, ...]:
    return _TABLE_ALIASES.get(table, (table,))


def _column_alias(column: str) -> tuple[str, ...]:
    return _COLUMN_ALIASES.get(column, (column,))


def _physical_tables(conn: sqlite3.Connection) -> dict[str, str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'"
    ).fetchall()
    return {str(row[0]).lower(): str(row[0]) for row in rows}


def _physical_columns(conn: sqlite3.Connection, table: str) -> dict[str, str]:
    # PRAGMA arguments cannot be bound as host parameters, so the table name is
    # quoted instead.  It always originates from sqlite_master, never from input.
    rows = conn.execute(f"PRAGMA table_info({_quote_identifier(table)})").fetchall()
    return {str(row[1]).lower(): str(row[1]) for row in rows}


@dataclass(frozen=True)
class ReadSchema:
    """Resolved physical identifiers for one connection's schema."""

    tables: dict[str, str] = field(default_factory=dict)
    columns: dict[str, dict[str, str]] = field(default_factory=dict)

    def table(self, table: str) -> str:
        """Return the physical name of ``table``.

        Raises:
            SchemaError: when no accepted spelling of the table exists.
        """
        for candidate in _table_alias(table):
            physical = self.tables.get(candidate.lower())
            if physical is not None:
                return physical
        available = ", ".join(sorted(self.tables.values())) or "(none)"
        raise SchemaError(
            f"belief store schema has no table for '{table}' "
            f"(available tables: {available})"
        )

    def column(self, table: str, column: str) -> str:
        """Return the physical name of ``table.column``.

        Raises:
            SchemaError: when no accepted spelling of the column exists.
        """
        physical_table = self.table(table)
        columns = self.columns.get(physical_table, {})
        for candidate in _column_alias(column):
            physical = columns.get(candidate.lower())
            if physical is not None:
                return physical
        available = ", ".join(sorted(columns.values())) or "(none)"
        raise SchemaError(
            f"belief store schema has no column for '{table}.{column}' "
            f"(available columns in '{physical_table}': {available})"
        )

    def table_ref(self, table: str, alias: str | None = None) -> str:
        """Quoted physical table name, optionally with an alias."""
        reference = _quote_identifier(self.table(table))
        return f"{reference} AS {alias}" if alias else reference

    def column_ref(self, table: str, column: str, alias: str | None = None) -> str:
        """Quoted physical column reference, optionally qualified by ``alias``."""
        reference = _quote_identifier(self.column(table, column))
        return f"{alias}.{reference}" if alias else reference

    def select(self, *fields: tuple) -> str:
        """Build an aliased select list from ``(table, column[, alias])`` fields.

        Every physical column is aliased back to its logical name so callers can
        index rows by the logical name whatever the schema calls it.
        """
        parts = []
        for spec in fields:
            table, column = spec[0], spec[1]
            alias = spec[2] if len(spec) > 2 else None
            parts.append(
                f"{self.column_ref(table, column, alias)} AS {_quote_identifier(column)}"
            )
        return ", ".join(parts)


def read_schema(conn: sqlite3.Connection) -> ReadSchema:
    """Snapshot the table and column identifiers visible to ``conn``."""
    tables = _physical_tables(conn)
    columns = {
        physical: _physical_columns(conn, physical)
        for physical in tables.values()
    }
    return ReadSchema(tables=tables, columns=columns)
