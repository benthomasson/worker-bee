"""Schema version guard for the reasons belief database.

worker-bee reads the belief database (``reasons.db``) that is created and
owned by the ``reasons`` package, so it cannot run migrations.  What it can
do is refuse to interpret a database whose schema it does not know: the
``reasons`` storage layer records its schema tier in ``network_meta``
(``schema_version``), falling back to ``PRAGMA user_version``.  The call sites
that query the belief database -- ``extractor.extract``,
``extractor.filter_acceptance_gates``, ``reviewer.review_unreviewed``,
``tracer.trace_belief``, ``verifier._find_unverified_gated``,
``fixer._get_verify_result`` and the ``tools.BeliefStore`` readers -- run
:func:`check_schema_version` (or :func:`check_connection_schema_version` for
the readers that open their own connection) before running their queries, so an
unsupported or unparsable schema (including a file that is not a SQLite
database at all) fails loudly instead of silently returning wrong columns.

The value ``reasons`` writes is a *schema tier* (``"1.0"`` in
``ftl-reasons`` 0.57.0), not the package version, so the whole tier is
compared -- not just its major component -- and a database that advertises an
unknown tier is rejected.  A database that advertises no version at all
(legacy or hand-built) is still accepted: its version cannot be checked, so
rejecting it would break existing stores, but the missing version is logged.

Reading ``network_meta.schema_version`` does reach into the ``reasons``
storage layer, which worker-bee does not own.  Two things keep that honest:
``reasons.storage.SCHEMA_VERSION`` is the public constant that fills that row,
and ``tests/test_schema.py::test_check_schema_version_accepts_reasons_storage_database``
asserts that the installed ``ftl-reasons`` advertises exactly the tier pinned
here.  A bump in ``ftl-reasons`` therefore fails that test and forces an
explicit decision in this module instead of a silent drift.  A missing
``network_meta`` table (or a missing ``schema_version`` row) means "no version
advertised", never an error, so the probe tolerates the storage layer
reshaping unrelated metadata.
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path

from worker_bee.diagnostics import get_logger

logger = get_logger(__name__)

# Schema tier of the belief database that this release of worker-bee knows how
# to read.  Keep this explicit so a schema change in the ``reasons`` store is
# detected here rather than inferred from whichever columns happen to exist.
SCHEMA_VERSION = 1
SCHEMA_MINOR_VERSION = 0
SUPPORTED_SCHEMA_VERSIONS = frozenset({(SCHEMA_VERSION, SCHEMA_MINOR_VERSION)})

# ``"1"``, ``"1.0"`` and ``"1.0.3"`` are tiers; the patch component carries no
# schema meaning and is dropped.  Matching is anchored, so a label such as
# ``"x1"`` or ``"1.0-beta"`` is rejected instead of being read as ``1``.
_VERSION_PATTERN = re.compile(r"(\d+)(?:\.(\d+))?(?:\.\d+)*")


class SchemaVersionError(RuntimeError):
    """The belief database advertises a schema version worker-bee cannot read."""


def detect_schema_version(conn: sqlite3.Connection) -> str | None:
    """Return the schema version the database advertises, if any.

    ``reasons`` stores an explicit ``schema_version`` value in its
    ``network_meta`` table; databases created by other tools (including tests)
    usually carry only ``PRAGMA user_version``.  ``None`` means the database
    does not advertise a version at all.

    Missing tables (``OperationalError``) mean "no version advertised", but a
    file that is not a SQLite database raises ``sqlite3.DatabaseError`` from
    the first read; :func:`check_connection_schema_version` turns that into a
    :class:`SchemaVersionError`.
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


def parse_schema_version(version: str) -> tuple[int, int]:
    """Reduce a reported version such as ``"1.0"`` to a ``(major, minor)`` tier.

    ``reasons`` records a schema *tier* (``"1.0"`` for ``ftl-reasons``
    0.57.0).  The minor component is kept because a column-level schema change
    bumps it, and that is exactly the drift the guard has to notice.  A patch
    component (``"1.0.3"``) carries no schema meaning and is ignored; a bare
    ``"1"`` reports minor ``0``.  A version that is not a dotted number cannot
    be interpreted and raises :class:`SchemaVersionError`.
    """
    match = _VERSION_PATTERN.fullmatch(version.strip())
    if match is None:
        raise SchemaVersionError(
            f"belief database schema version {version!r} is not a number"
        )
    return int(match.group(1)), int(match.group(2) or 0)


def check_connection_schema_version(
    conn: sqlite3.Connection, db_path: str | Path
) -> tuple[int, int] | None:
    """Verify the schema version of an already-open connection to ``db_path``.

    Callers that need a connection anyway (``tools.BeliefStore``'s readers) use
    this instead of :func:`check_schema_version`, so the guard does not cost a
    second connection to the belief store.

    Returns the detected ``(major, minor)`` tier, or ``None`` when the database
    does not advertise a version.  Raises :class:`SchemaVersionError` for an
    unsupported tier, an unparsable version, and a file that is not a readable
    SQLite database at all.
    """
    try:
        reported = detect_schema_version(conn)
    except sqlite3.DatabaseError as exc:
        # A file that is not a SQLite database raises DatabaseError (a parent
        # of OperationalError) on the first read, not on connect.  Report it as
        # a schema problem rather than leaking a raw driver error.
        raise SchemaVersionError(
            f"belief database {db_path} is not a readable SQLite database: {exc}"
        ) from exc

    if reported is None:
        logger.debug("schema: %s does not advertise a schema version", db_path)
        return None

    tier = parse_schema_version(reported)
    if tier not in SUPPORTED_SCHEMA_VERSIONS:
        supported = ", ".join(
            f"{major}.{minor}" for major, minor in sorted(SUPPORTED_SCHEMA_VERSIONS)
        )
        raise SchemaVersionError(
            f"belief database {db_path} reports schema version {reported!r}; "
            f"worker-bee supports {supported}"
        )
    logger.debug("schema: %s reports schema version %s", db_path, reported)
    return tier


def check_schema_version(db_path: str | Path) -> tuple[int, int] | None:
    """Verify that ``db_path`` is a belief database worker-bee can read.

    Returns the detected ``(major, minor)`` schema tier, or ``None`` when the
    path does not exist (the caller owns missing-file handling and the path is
    not even logged) or when the database does not advertise a version at all
    (a legacy or hand-built database keeps working, and the missing version is
    logged at debug level).

    Raises :class:`SchemaVersionError` when the database reports a tier outside
    :data:`SUPPORTED_SCHEMA_VERSIONS`, when the reported version has no numeric
    component, and when ``db_path`` is not a readable SQLite database at all.
    """
    path = Path(db_path)
    # Never create the database just to inspect it; missing-file handling
    # belongs to the caller that opened the path.
    if not path.exists():
        return None

    try:
        # Read-only, so a version check can never modify the belief store.
        with closing(_connect(path, "ro")) as conn:
            _probe_readable(conn)
            return check_connection_schema_version(conn, path)
    except sqlite3.OperationalError as exc:
        # A read-only open can fail on a store that needs write access: a WAL
        # journal still awaiting replay cannot be recovered in ``ro`` mode
        # because that needs to create/update the ``-shm``/``-wal`` files.  Such
        # a database is still readable by every real reader, so retry with write
        # access instead of turning a usable store into a schema error.
        logger.debug(
            "schema: read-only probe of %s failed (%s); retrying with write access",
            path,
            exc,
        )
    except sqlite3.DatabaseError as exc:
        raise SchemaVersionError(
            f"belief database {path} is not a readable SQLite database: {exc}"
        ) from exc

    try:
        # ``rw`` (not ``rwc``) for the retry too, so inspecting a store can
        # never create one that does not exist.
        with closing(_connect(path, "rw")) as conn:
            _probe_readable(conn)
            return check_connection_schema_version(conn, path)
    except sqlite3.DatabaseError as retry_exc:
        raise SchemaVersionError(
            f"belief database {path} is not a readable SQLite database: {retry_exc}"
        ) from retry_exc


def _probe_readable(conn: sqlite3.Connection) -> None:
    """Force a real read so open-time problems surface here.

    ``sqlite3.connect`` is lazy, and :func:`detect_schema_version` treats a
    ``OperationalError`` while reading ``network_meta`` as "no version
    advertised"; without this probe a database that cannot actually be read
    (for example a WAL journal that ``ro`` mode cannot recover) would look like
    an unversioned store instead of triggering the write-access retry.
    """
    conn.execute("SELECT count(*) FROM sqlite_master").fetchone()


def _connect(path: Path, mode: str) -> sqlite3.Connection:
    """Open ``path`` in the given ``mode`` (``ro`` or ``rw``) via a URI."""
    uri = f"{path.resolve().as_uri()}?mode={mode}"
    return sqlite3.connect(uri, uri=True)
