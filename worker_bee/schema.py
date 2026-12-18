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

from worker_bee.diagnostics import get_logger

logger = get_logger(__name__)

# Tables and columns worker-bee queries directly: the extractor reads nodes,
# justifications and nogoods, while the tracer, reviewer and verifier read
# nodes and the verifier's gated scan reads justifications.
#
# Columns matter, not just table names: ``reasons.storage.Storage`` runs
# ``CREATE TABLE IF NOT EXISTS`` plus a bounded set of column migrations, so a
# table created by an older writer can survive provisioning while still
# missing a column that worker-bee selects.
_REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "nodes": (
        "id",
        "text",
        "truth_value",
        "source",
        "source_hash",
        "created_at",
        "reviewed_at",
        "verified_at",
    ),
    "justifications": ("node_id", "antecedents_json"),
    "nogoods": ("id", "nodes_json"),
}


def ensure_schema(db_path: str | Path) -> None:
    """Create the ftl-reasons schema when *db_path* does not have it yet.

    Provisioning is delegated to ``reasons.storage.Storage``, which runs
    ``CREATE TABLE IF NOT EXISTS`` plus in-place column migrations, so
    worker-bee owns no DDL of its own.  ``reasons.api.init_db`` is deliberately
    not used because it refuses to touch a database that already exists, which
    is exactly the state of a just-created ``brain.db``.

    The check opens the database read-only, so an already provisioned database
    is never modified by a reader.  A missing file is an error rather than a new
    database, so a mistyped path cannot silently acquire an empty store.  A file
    that is not a SQLite database is logged and left untouched rather than
    raising out of a read path.

    The function is idempotent and cheap once the schema exists, so callers that
    run it per belief (the tracer inside a verify loop, for example) only pay for
    one read-only ``PRAGMA`` pass per call.
    """
    path = Path(db_path)
    if _has_required_tables(path):
        return
    if not path.is_file():
        raise FileNotFoundError(f"Database not found: {path}")

    from reasons.storage import Storage

    logger.debug("schema: provisioning %s", path)
    try:
        storage = Storage(str(path))
    except sqlite3.Error as exc:
        # A file that is not a SQLite database reaches this branch: the
        # read-only check reports every table as missing, and Storage fails
        # when it runs its DDL.  Report it instead of raising from a reader.
        logger.warning("schema: cannot provision %s: %s", path, exc)
        return
    close = getattr(storage, "close", None)
    if callable(close):
        close()

    # Storage cannot repair every pre-existing table, so re-check instead of
    # assuming the database is now usable.  The read-then-write above is a
    # benign race: Storage only issues idempotent ``IF NOT EXISTS`` DDL, and a
    # concurrent provisioner reaches the same result.
    remaining = _missing_schema(path)
    if remaining:
        logger.warning(
            "schema: %s is still missing %s after provisioning; queries may fail",
            path,
            ", ".join(remaining),
        )


def _has_required_tables(db_path: Path) -> bool:
    """Return whether every table and column worker-bee queries already exists."""
    return not _missing_schema(db_path)


def _missing_schema(db_path: Path) -> list[str]:
    """List the tables and columns worker-bee needs that *db_path* lacks.

    An empty list means the schema is provisioned.  A bare table name means the
    table is absent, while ``Table.column`` names a column that queries select
    but the table does not have.  The connection is read-only, so this never
    modifies the database.

    Two sentinel entries stand in for a schema that cannot be inspected at all:
    ``<missing database file>`` when *db_path* does not exist, and
    ``<unreadable database>`` when the file cannot be opened read-only (such as
    a permission error or a file that is not a SQLite database).
    """
    if not db_path.is_file():
        return ["<missing database file>"]
    try:
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        logger.debug("schema: cannot open %s read-only: %s", db_path, exc)
        return ["<unreadable database>"]
    try:
        missing: list[str] = []
        for table, columns in _REQUIRED_COLUMNS.items():
            try:
                present = {
                    row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')
                }
            except sqlite3.Error as exc:
                logger.debug("schema: cannot inspect %s in %s: %s", table, db_path, exc)
                missing.append(table)
                continue
            if not present:
                missing.append(table)
                continue
            missing.extend(
                f"{table}.{column}" for column in columns if column not in present
            )
        return missing
    finally:
        conn.close()
