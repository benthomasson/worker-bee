"""Bootstrap the belief-database schema that worker-bee reads from.

Worker-bee is only a *consumer* of the ftl-reasons schema, but it must not
assume that a database initialized by ``ftl-reasons`` already exists: a fresh
``brain.db`` is an empty file, and ``sqlite3.connect()`` happily creates one.
Readers therefore check the schema first and provision it through ftl-reasons
instead of failing with ``no such table: nodes``.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

# Tables worker-bee queries directly: the extractor reads nodes, justifications
# and nogoods, while the tracer and reviewer read nodes.
_REQUIRED_TABLES = ("nodes", "justifications", "nogoods")


def ensure_schema(db_path: str | Path) -> None:
    """Create the ftl-reasons schema when *db_path* does not have it yet.

    Provisioning is delegated to ``reasons.storage.Storage``, which runs
    ``CREATE TABLE IF NOT EXISTS`` plus in-place column migrations, so
    worker-bee owns no DDL of its own.  ``reasons.api.init_db`` is deliberately
    not used because it refuses to touch a database that already exists, which
    is exactly the state of a just-created ``brain.db``.

    The check opens the database read-only, so an already provisioned database
    is never modified by a reader.  A missing file is an error rather than a new
    database, so a mistyped path cannot silently acquire an empty store.
    """
    path = Path(db_path)
    if _has_required_tables(path):
        return
    if not path.is_file():
        raise FileNotFoundError(f"Database not found: {path}")

    from reasons.storage import Storage

    Storage(path).close()


def _has_required_tables(db_path: Path) -> bool:
    """Return whether every table worker-bee queries already exists."""
    if not db_path.is_file():
        return False
    try:
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error:
        return False
    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
    except sqlite3.Error:
        return False
    finally:
        conn.close()
    return set(_REQUIRED_TABLES) <= tables
