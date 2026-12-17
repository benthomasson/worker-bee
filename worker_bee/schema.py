"""Schema version guard for the reasons belief database.

worker-bee reads the belief database (``reasons.db``) that is created and
owned by the ``reasons`` package, so it cannot run migrations.  What it can
do is refuse to interpret a database whose schema it does not know: the
``reasons`` storage layer records its schema version in ``network_meta``
(``schema_version``), falling back to ``PRAGMA user_version``.  Every worker-bee
reader calls :func:`check_schema_version` before running its queries so an
incompatible or unparsable schema fails loudly instead of silently returning
wrong columns.
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path

from worker_bee.diagnostics import get_logger

logger = get_logger(__name__)

# Version of the belief-database schema that this release of worker-bee knows
# how to read.  Keep this explicit so a schema change in the ``reasons`` store
# is detected here rather than inferred from whichever columns happen to exist.
SCHEMA_VERSION = 1
SUPPORTED_SCHEMA_VERSIONS = frozenset({SCHEMA_VERSION})

_VERSION_PATTERN = re.compile(r"\d+")


class SchemaVersionError(RuntimeError):
    """The belief database advertises a schema version worker-bee cannot read."""


def detect_schema_version(conn: sqlite3.Connection) -> str | None:
    """Return the schema version the database advertises, if any.

    ``reasons`` stores an explicit ``schema_version`` value in its
    ``network_meta`` table; databases created by other tools (including tests)
    usually carry only ``PRAGMA user_version``.  ``None`` means the database
    does not advertise a version at all.
    """
    try:
        row = conn.execute(
            "SELECT value FROM network_meta WHERE key = 'schema_version'"
        ).fetchone()
    except sqlite3.OperationalError:
        row = None
    if row is not None and str(row[0]).strip():
        return str(row[0]).strip()

    try:
        user_version = conn.execute("PRAGMA user_version").fetchone()[0]
    except sqlite3.OperationalError:  # pragma: no cover - sqlite always answers
        return None
    return str(user_version) if user_version else None


def parse_schema_version(version: str) -> int:
    """Reduce a reported version such as ``"1.0"`` to its major component."""
    match = _VERSION_PATTERN.search(version)
    if match is None:
        raise SchemaVersionError(
            f"belief database schema version {version!r} is not a number"
        )
    return int(match.group())


def check_schema_version(db_path: str | Path) -> int | None:
    """Verify that ``db_path`` is a belief database worker-bee can read.

    Returns the detected major schema version, or ``None`` when the database
    does not advertise one (a legacy or hand-built database keeps working, but
    the missing version is logged).  Raises :class:`SchemaVersionError` when the
    database reports a version outside :data:`SUPPORTED_SCHEMA_VERSIONS`.
    """
    path = Path(db_path)
    # Never create the database just to inspect it; missing-file handling
    # belongs to the caller that opened the path.
    if not path.exists():
        return None

    # Read-only so a version check can never modify the belief store.
    uri = f"{path.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        reported = detect_schema_version(conn)

    if reported is None:
        logger.debug("schema: %s does not advertise a schema version", path)
        return None

    major = parse_schema_version(reported)
    if major not in SUPPORTED_SCHEMA_VERSIONS:
        raise SchemaVersionError(
            f"belief database {path} reports schema version {reported!r}; "
            f"worker-bee supports "
            f"{', '.join(str(v) for v in sorted(SUPPORTED_SCHEMA_VERSIONS))}"
        )
    logger.debug("schema: %s reports schema version %s", path, reported)
    return major
