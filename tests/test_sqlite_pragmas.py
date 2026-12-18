"""Tests for the shared SQLite pragma configuration.

Read-write connections the package opens are configured for concurrent,
multi-process use: WAL journaling, a busy timeout, and the WAL-appropriate
synchronous level.  Read-only connections (the extractor, fixer, tracer and
verifier scans) get the same busy timeout but must not rewrite the database
header.  These tests pin that behaviour down at the helper and at the module
level, so a future ``sqlite3.connect`` cannot quietly reintroduce the
"database is locked" / interleaved-write failure mode or convert a shared hive
to WAL as a side effect of reading it.
"""

import ast
import os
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

    attempting = threading.Event()
    finished = threading.Event()
    outcome: dict[str, object] = {}

    def _write_from_second_process_like_connection():
        try:
            waiter = sqlite_utils.connect(db_path)
            try:
                attempting.set()
                waiter.execute("INSERT INTO nodes VALUES ('waiter')")
                waiter.commit()
            finally:
                waiter.close()
        except Exception as exc:  # pragma: no cover - only on regression
            outcome["error"] = exc
        finally:
            finished.set()

    thread = threading.Thread(target=_write_from_second_process_like_connection)
    thread.start()
    released = False
    try:
        # Wait until the second connection is definitely about to write, then
        # confirm it is blocked rather than failing fast on the lock.
        assert attempting.wait(timeout=10), "writer thread never started"
        assert not finished.wait(timeout=0.5), "second write did not queue"
        holder.commit()
        released = True
    finally:
        if not released:
            # Release the lock so the writer thread cannot block the teardown.
            holder.rollback()
        thread.join(timeout=10)
        holder.close()

    assert not thread.is_alive()
    assert "error" not in outcome, outcome.get("error")
    check = sqlite3.connect(str(db_path))
    try:
        ids = {row[0] for row in check.execute("SELECT id FROM nodes")}
    finally:
        check.close()
    assert ids == {"holder", "waiter"}


def test_too_short_busy_timeout_fails_fast_on_a_competing_writer(tmp_path):
    """The wait above comes from the busy timeout, not from luck."""
    db_path = tmp_path / "beliefs.db"
    holder = sqlite_utils.connect(db_path)
    holder.execute("CREATE TABLE nodes (id TEXT)")
    holder.commit()

    holder.execute("BEGIN IMMEDIATE")
    holder.execute("INSERT INTO nodes VALUES ('holder')")
    waiter = sqlite_utils.connect(db_path, busy_timeout_ms=0)
    try:
        assert _pragma(waiter, "busy_timeout") == 0
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            waiter.execute("INSERT INTO nodes VALUES ('waiter')")
    finally:
        waiter.close()
        holder.rollback()
        holder.close()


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

    raw = sqlite3.connect(str(db_path))
    try:
        assert _pragma(raw, "journal_mode").lower() == "delete"
    finally:
        raw.close()


def test_read_only_connect_refuses_to_create_a_missing_database(tmp_path):
    """A wrong hive path must be an error, not a silently created empty file."""
    missing = tmp_path / "hive.db"

    with pytest.raises(sqlite3.OperationalError):
        sqlite_utils.connect(missing, read_only=True)

    assert not missing.exists()


_NOT_ROOT = not hasattr(os, "geteuid") or os.geteuid() != 0


@pytest.mark.skipif(not _NOT_ROOT, reason="root ignores file permissions")
def test_read_only_connect_reads_a_filesystem_read_only_hive(tmp_path):
    """A hive on a read-only mount must be readable, not just pragma-tolerant."""
    db_path = tmp_path / "hive.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE nodes (id TEXT)")
    conn.execute("INSERT INTO nodes VALUES ('shared')")
    conn.commit()
    conn.close()
    db_path.chmod(0o444)
    tmp_path.chmod(0o555)
    try:
        conn = sqlite_utils.connect(db_path, read_only=True)
        try:
            assert conn.execute("SELECT id FROM nodes").fetchall() == [("shared",)]
            # Genuinely read-only, not merely "we skipped the pragmas".
            with pytest.raises(sqlite3.OperationalError):
                conn.execute("INSERT INTO nodes VALUES ('nope')")
        finally:
            conn.close()
    finally:
        tmp_path.chmod(0o755)
        db_path.chmod(0o644)


def test_read_only_connect_query_parameters_are_escaped(tmp_path):
    """A hive path with URL-significant characters still opens read-only."""
    db_path = tmp_path / "hive ?#%&.db"
    sqlite3.connect(str(db_path)).close()

    conn = sqlite_utils.connect(db_path, read_only=True)
    try:
        assert _pragma(conn, "journal_mode").lower() == "delete"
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
    # Durability of a database that stayed in rollback-journal mode is intact.
    assert "PRAGMA synchronous = NORMAL" not in conn.statements


# ---------------------------------------------------------------------------
# Module-level usage
# ---------------------------------------------------------------------------


def test_extract_does_not_convert_the_database_to_wal(belief_db):
    """Extraction is a read path: it must not rewrite the shared header."""
    assert extract(belief_db) == []

    raw = sqlite3.connect(str(belief_db))
    try:
        assert _pragma(raw, "journal_mode").lower() == "delete"
    finally:
        raw.close()


def test_tracer_and_fixer_reads_do_not_convert_the_database_to_wal(belief_db):
    """The other read paths must leave the journal mode alone too."""
    from worker_bee.fixer import _get_verify_result
    from worker_bee.tracer import trace_belief

    trace_belief(belief_db, "unknown-belief")
    assert _get_verify_result(str(belief_db), "unknown-belief") == {}

    raw = sqlite3.connect(str(belief_db))
    try:
        assert _pragma(raw, "journal_mode").lower() == "delete"
    finally:
        raw.close()


def test_verifier_scan_does_not_convert_the_database_to_wal(belief_db):
    """The verifier's scan is a read path; its writes go through the API."""
    from worker_bee.verifier import _find_unverified_gated

    assert _find_unverified_gated(str(belief_db)) == []

    raw = sqlite3.connect(str(belief_db))
    try:
        assert _pragma(raw, "journal_mode").lower() == "delete"
    finally:
        raw.close()


def test_filter_acceptance_gates_closes_its_connection(belief_db, monkeypatch):
    """The read connection must be closed, not merely transaction-committed."""
    from worker_bee import extractor

    entities = []
    real_connect = extractor.sqlite_utils.connect

    def tracking_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        entities.append(conn)
        return conn

    monkeypatch.setattr(extractor.sqlite_utils, "connect", tracking_connect)
    issues = [{"belief_id": "unknown-belief"}]
    assert extractor.filter_acceptance_gates(belief_db, issues) == []
    assert len(entities) == 1

    # A closed sqlite3 connection raises on use; an open one does not.
    with pytest.raises(sqlite3.ProgrammingError):
        entities[0].execute("SELECT 1")


def test_belief_store_configures_wal_for_the_reasons_api(tmp_path):
    """The local brain must be WAL before the reasons API writes to it."""
    from worker_bee.tools import BeliefStore

    db_path = tmp_path / "brain.db"
    # Some existing database still in the default rollback-journal mode.
    raw = sqlite3.connect(str(db_path))
    raw.execute("CREATE TABLE nodes (id TEXT PRIMARY KEY)")
    raw.commit()
    assert _pragma(raw, "journal_mode").lower() == "delete"
    raw.close()

    store = BeliefStore(local_path=str(db_path))
    assert store.local_path == str(db_path)

    raw = sqlite3.connect(str(db_path))
    try:
        assert _pragma(raw, "journal_mode").lower() == "wal"
    finally:
        raw.close()


def test_belief_store_does_not_convert_the_hive_to_wal(tmp_path):
    """Only the writable local layer is converted; the shared hive is not."""
    from worker_bee.tools import BeliefStore

    hive_path = tmp_path / "hive.db"
    local_path = tmp_path / "brain.db"
    # A pre-existing hive in the default rollback-journal mode.
    hive = sqlite3.connect(str(hive_path))
    hive.execute("CREATE TABLE nodes (id TEXT PRIMARY KEY)")
    hive.execute("INSERT INTO nodes VALUES ('hive-shared-fact')")
    hive.commit()
    hive.close()

    BeliefStore(local_path=str(local_path), hive_path=str(hive_path))

    raw = sqlite3.connect(str(hive_path))
    try:
        assert _pragma(raw, "journal_mode").lower() == "delete"
    finally:
        raw.close()


def _sqlite3_module_names(tree: ast.Module) -> set[str]:
    """Names bound to the ``sqlite3`` module by this source file."""
    names = {"sqlite3"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "sqlite3":
                    names.add(alias.asname or alias.name)
    return names


def _stray_connect_sites(source: str) -> list[int]:
    """Line numbers calling ``<sqlite3>.connect(...)`` directly in *source*.

    Parsing rather than regex-matching means a mention of ``sqlite3.connect(``
    inside a comment or docstring is not a false positive, while an aliased
    import (``import sqlite3 as s``) is still caught.
    """
    tree = ast.parse(source)
    module_names = _sqlite3_module_names(tree)
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "connect"
            and isinstance(func.value, ast.Name)
            and func.value.id in module_names
        ):
            lines.append(node.lineno)
    return sorted(lines)


def test_no_module_bypasses_the_shared_connection_helper():
    """Guard against a stray ``sqlite3.connect`` reintroducing the bug."""
    offenders = []
    for path in sorted(PACKAGE_DIR.glob("*.py")):
        if path.name == "sqlite_utils.py":
            continue
        source = path.read_text(encoding="utf-8")
        offenders.extend(
            f"{path.name}:{line}" for line in _stray_connect_sites(source)
        )
    assert offenders == [], (
        f"use worker_bee.sqlite_utils.connect instead: {offenders}"
    )


def test_the_connection_guard_catches_direct_and_aliased_connects():
    """The guard itself must not be silently vacuous."""
    assert _stray_connect_sites("import sqlite3\nsqlite3.connect('a.db')\n") == [2]
    assert _stray_connect_sites("import sqlite3 as s\ns.connect('a.db')\n") == [2]
    # A docstring/comment mentioning the call is not an offender.
    assert _stray_connect_sites(
        '"""Never call sqlite3.connect() here."""\n# sqlite3.connect("x")\n'
    ) == []
    # The shared helper's own call is not an offender.
    assert _stray_connect_sites(
        "from worker_bee import sqlite_utils\n"
        "conn = sqlite_utils.connect('a.db')\n"
    ) == []
