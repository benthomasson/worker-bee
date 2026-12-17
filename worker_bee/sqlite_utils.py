"""Shared SQLite connection setup for the belief databases.

Several CLI invocations may work on the same belief database at once, so every
connection this package opens is configured for multi-process safety before it
is used:

* ``PRAGMA journal_mode = WAL`` lets a reader proceed while another process
  holds a write transaction, instead of blocking (or failing) for the whole
  duration of that transaction.
* ``PRAGMA busy_timeout`` makes a connection that finds a lock wait/retry for a
  bounded time rather than failing immediately with ``database is locked``.
* ``PRAGMA synchronous = NORMAL`` is the recommended (and still crash-safe)
  pairing with WAL, since the write-ahead log makes a per-commit fsync of the
  main database redundant.

The pragmas are applied with ``PRAGMA`` statements rather than by opening with
``file:...?mode=ro`` URIs so that read-only hive databases keep working.  A
database backed by a read-only file cannot record a journal-mode change, so
failures to apply a pragma are logged and ignored: a read-only reader is still
perfectly usable, and WAL (when it can be set at all) is a persistent property
of the database file, so the first read-write connection normally wins.  For
the same reason a caller that only reads the shared hive passes
``read_only=True``, which applies the busy timeout but leaves the journal mode
untouched.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from worker_bee.diagnostics import get_logger

logger = get_logger(__name__)

# Long enough for a competing writer to finish a short transaction, short
# enough that a genuinely stuck process does not hang the CLI forever.
BUSY_TIMEOUT_MS = 5000


def connect(
    db_path: str | Path,
    *,
    busy_timeout_ms: int = BUSY_TIMEOUT_MS,
    read_only: bool = False,
) -> sqlite3.Connection:
    """Open *db_path* configured for concurrent multi-process access.

    ``read_only`` opens the database without attempting the pragmas that
    rewrite the database header, so a shared hive layer is only read and never
    converted to WAL by a reader.  Readers of a database that is already in WAL
    mode get the WAL semantics from the file header, so nothing is lost.
    """
    conn = sqlite3.connect(str(db_path), timeout=busy_timeout_ms / 1000)
    configure(conn, busy_timeout_ms=busy_timeout_ms, read_only=read_only)
    return conn


def configure(
    conn: sqlite3.Connection,
    *,
    busy_timeout_ms: int = BUSY_TIMEOUT_MS,
    read_only: bool = False,
) -> sqlite3.Connection:
    """Apply the shared PRAGMAs to an already-open connection."""
    conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)}")
    if read_only:
        # No header changes for the shared hive: leave its journal mode alone.
        return conn
    _apply_pragma(conn, "PRAGMA synchronous = NORMAL")
    # Switching to WAL rewrites the database header, so it needs write access.
    _apply_pragma(conn, "PRAGMA journal_mode = WAL")
    return conn


def _apply_pragma(conn: sqlite3.Connection, statement: str) -> None:
    """Run a pragma, tolerating databases that cannot record it."""
    try:
        conn.execute(statement)
    except sqlite3.OperationalError as exc:
        logger.debug("sqlite: %s failed: %s", statement, exc)
