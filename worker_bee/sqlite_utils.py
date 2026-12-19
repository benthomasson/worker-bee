"""Shared SQLite connection setup for the belief databases.

Several CLI invocations may work on the same belief database at once, so every
*read-write* connection this package opens is configured for multi-process
safety before it is used:

* ``PRAGMA journal_mode = WAL`` lets a reader proceed while another process
  holds a write transaction, instead of blocking (or failing) for the whole
  duration of that transaction.
* ``PRAGMA busy_timeout`` makes a connection that finds a lock wait/retry for a
  bounded time rather than failing immediately with ``database is locked``.
* ``PRAGMA synchronous = NORMAL`` is the recommended (and still crash-safe)
  pairing with WAL, since the write-ahead log makes a per-commit fsync of the
  main database redundant.

``journal_mode = WAL`` rewrites the database header and is therefore a
persistent mutation of the database file, so it is only performed by callers
that already own writes to that file (the local brain).  That is a deliberate
exception to the "every belief mutation goes through the ftl-reasons API"
rule: this module configures the SQLite *file* (journal mode, ``synchronous``)
around the API rather than writing belief data itself, and it never runs on a
database this process does not own.  Modules that the
architecture treats as read-only -- the extractor, fixer, tracer, reviewer's
candidate scan and the verifier's scans -- pass ``read_only=True`` instead.
Such a connection is opened with a ``file:...?mode=ro`` URI, which means:

* the database is opened read-only at the filesystem level, so a hive on a
  read-only mount (or owned by another user) is readable rather than failing on
  the first write attempt;
* a missing database path raises ``sqlite3.OperationalError`` instead of
  silently creating an empty database;
* the journal mode, ``synchronous`` level and header of the file are left
  untouched.  A database that is *already* in WAL mode still gives readers WAL
  semantics, because the mode lives in the file header.

Note that WAL necessarily creates ``-wal`` and ``-shm`` sidecar files next to
the database; SQLite removes them when the last connection closes cleanly, so
callers must close their connections (read-only or not) and must not copy only
the main database file around while it is open.  A database that is already in
WAL mode also needs a writable *directory* for its ``-shm`` file even for a
reader, which is a SQLite limitation rather than something this helper can
avoid.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from urllib.parse import quote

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
    """Open *db_path* for concurrent multi-process access.

    With ``read_only`` the database is opened through a ``mode=ro`` URI: the
    file is not writable by this connection, a missing path is an error rather
    than a newly created database, and the header (journal mode) is left alone.
    Without it the connection is read-write and is converted to WAL.
    """
    timeout = busy_timeout_ms / 1000
    if read_only:
        # A query-parameter URI is the only way to ask SQLite for a genuinely
        # read-only open; the path is percent-encoded so that a hive name with
        # URI-significant characters still resolves.
        uri = f"file:{quote(Path(db_path).absolute().as_posix())}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=timeout)
    else:
        conn = sqlite3.connect(str(db_path), timeout=timeout)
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
    # Convert to WAL first.  ``synchronous = NORMAL`` is only the recommended
    # pairing with WAL; applying it to a database that stayed in rollback mode
    # (because the conversion failed, e.g. a read-only file) would silently
    # weaken durability, so it is skipped unless the conversion took effect.
    if _enable_wal(conn):
        _apply_pragma(conn, "PRAGMA synchronous = NORMAL")
    else:
        # This is the read-write path: a connection that stayed in rollback
        # mode gives up reader/writer concurrency, so surface the degradation
        # instead of letting the caller assume the configuration took effect.
        logger.warning(
            "sqlite: read-write connection is not in WAL mode; "
            "concurrent readers and writers may block or fail"
        )
    return conn


def _enable_wal(conn: sqlite3.Connection) -> bool:
    """Convert the database to WAL, reporting whether it is now in WAL mode."""
    try:
        row = conn.execute("PRAGMA journal_mode = WAL").fetchone()
    except sqlite3.OperationalError as exc:
        logger.debug("sqlite: PRAGMA journal_mode = WAL failed: %s", exc)
        return False
    return bool(row) and str(row[0]).lower() == "wal"


def _apply_pragma(conn: sqlite3.Connection, statement: str) -> None:
    """Run a pragma, tolerating databases that cannot record it."""
    try:
        conn.execute(statement)
    except sqlite3.OperationalError as exc:
        logger.debug("sqlite: %s failed: %s", statement, exc)
