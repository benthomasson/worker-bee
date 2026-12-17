"""Tests for the shared SQLite pragma configuration.

Every connection the package opens must be configured for concurrent,
multi-process use: WAL journaling, a busy timeout, and the WAL-appropriate
synchronous level.  These tests pin that behaviour down at the helper and at
the module level, so a future ``sqlite3.connect`` cannot quietly reintroduce
the "database is locked" / interleaved-write failure mode.
"""

import re
import sqlite3
import threading
from pathlib import Path

import pytest

from worker_bee import sqlite_utils
from worker_bee.extractor import extract

PACKAGE_DIR = Path(sqlite_utils.__file__).parent


def _pragma(conn, name: str):
    return conn.execute(f"PRAGMA {name}").fetchone()[0]


@pytest.fixture
def belief_db(tmp_path):
    """A minimal belief database using the real reasons schema subset."""
    db_path = tmp_path / "reasons.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE nodes (
            id TEXT PRIMARY KEY,
            text TEXT NOT NULL,
            truth_value TEXT NOT NULL DEFAULT 'IN',
            source TEXT DEFAULT '',
            source_hash TEXT DEFAULT '',
            metadata_json TEXT DEFAULT '{}',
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
    )
    conn.close()
    return db_path


# ---------------------------------------------------------------------------
# connect() / configure()
# ---------------------------------------------------------------------------


def test_connect_enables_wal_journal(tmp_path):
    conn = sqlite_utils.connect(tmp_path / "beliefs.db")
    try:
        assert _pragma(conn, "journal_mode").lower() == "wal"
    finally:
        conn.close()


def test_connect_sets_positive_busy_timeout(tmp_path):
    conn = sqlite_utils.connect(tmp_path / "beliefs.db")
    try:
        assert _pragma(conn, "busy_timeout") == sqlite_utils.BUSY_TIMEOUT_MS
        assert sqlite_utils.BUSY_TIMEOUT_MS > 0
    finally:
        conn.close()


def test_connect_sets_wal_safe_synchronous_level(tmp_path):
    conn = sqlite_utils.connect(tmp_path / "beliefs.db")
    try:
        # 1 == NORMAL, the WAL-recommended level.
        assert _pragma(conn, "synchronous") == 1
    finally:
        conn.close()


def test_wal_mode_persists_for_later_connections(tmp_path):
    """WAL is recorded in the database header, not per connection."""
    db_path = tmp_path / "beliefs.db"
    sqlite_utils.connect(db_path).close()
    raw = sqlite3.connect(str(db_path))
    try:
        assert _pragma(raw, "journal_mode").lower() == "wal"
    finally:
        raw.close()


def test_connect_waits_out_a_competing_writer(tmp_path):
    """A second connection must queue behind a write transaction, not fail."""
    db_path = tmp_path / "beliefs.db"
    holder = sqlite_utils.connect(db_path)
    holder.execute("CREATE TABLE nodes (id TEXT)")
    holder.commit()

    holder.execute("BEGIN IMMEDIATE")
    holder.execute("INSERT INTO nodes VALUES ('holder')")

    outcome: dict[str, object] = {}

    def _write_from_second_process_like_connection():
        try:
            waiter = sqlite_utils.connect(db_path)
            try:
                waiter.execute("INSERT INTO nodes VALUES ('waiter')")
                waiter.commit()
            finally:
                waiter.close()
        except Exception as exc:  # pragma: no cover - only on regression
            outcome["error"] = exc

    thread = threading.Thread(target=_write_from_second_process_like_connection)
    thread.start()
    try:
        # Hold the lock long enough that a zero-timeout connection would give up.
        thread.join(timeout=0.2)
        holder.commit()
    finally:
        thread.join(timeout=10)
        holder.close()

    assert "error" not in outcome, outcome.get("error")
    check = sqlite3.connect(str(db_path))
    try:
        ids = {row[0] for row in check.execute("SELECT id FROM nodes")}
    finally:
        check.close()
    assert ids == {"holder", "waiter"}


def test_read_only_connect_leaves_the_journal_mode_alone(tmp_path):
    """A shared hive must not be converted to WAL by a reader."""
    db_path = tmp_path / "hive.db"
    sqlite3.connect(str(db_path)).close()  # default rollback journal

    conn = sqlite_utils.connect(db_path, read_only=True)
    try:
        assert _pragma(conn, "journal_mode").lower() == "delete"
        # The busy timeout still applies, so readers queue behind writers.
        assert _pragma(conn, "busy_timeout") == sqlite_utils.BUSY_TIMEOUT_MS
    finally:
        conn.close()


def test_configure_ignores_pragmas_a_read_only_database_rejects():
    """A read-only hive can still be read: failed pragmas are not fatal."""

    class _RefusingConnection:
        def __init__(self):
            self.statements = []

        def execute(self, statement, *args):
            self.statements.append(statement)
            if "journal_mode" in statement or "synchronous" in statement:
                raise sqlite3.OperationalError("attempt to write a readonly database")
            return self

    conn = _RefusingConnection()
    assert sqlite_utils.configure(conn) is conn
    assert "PRAGMA journal_mode = WAL" in conn.statements
    assert "PRAGMA busy_timeout = 5000" in conn.statements


# ---------------------------------------------------------------------------
# Module-level usage
# ---------------------------------------------------------------------------


def test_extract_leaves_database_in_wal_mode(belief_db):
    """Extraction reads through the shared helper, so WAL/busy_timeout apply."""
    assert extract(belief_db) == []

    raw = sqlite3.connect(str(belief_db))
    try:
        assert _pragma(raw, "journal_mode").lower() == "wal"
    finally:
        raw.close()


def test_belief_store_configures_wal_for_the_reasons_api(tmp_path):
    """The local brain must be WAL before the reasons API writes to it."""
    from reasons.api import init_db

    from worker_bee.tools import BeliefStore

    db_path = tmp_path / "brain.db"
    init_db(db_path=str(db_path))
    BeliefStore(local_path=str(db_path))

    raw = sqlite3.connect(str(db_path))
    try:
        assert _pragma(raw, "journal_mode").lower() == "wal"
    finally:
        raw.close()


def test_no_module_bypasses_the_shared_connection_helper():
    """Guard against a stray ``sqlite3.connect`` reintroducing the bug."""
    offenders = []
    for path in sorted(PACKAGE_DIR.glob("*.py")):
        if path.name == "sqlite_utils.py":
            continue
        source = path.read_text(encoding="utf-8")
        if re.search(r"sqlite3\.connect\s*\(", source):
            offenders.append(path.name)
    assert offenders == [], f"use worker_bee.sqlite_utils.connect instead: {offenders}"
