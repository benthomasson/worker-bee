"""Extract issues from a reasons.db belief database."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path

from worker_bee import sqlite_utils
from worker_bee.diagnostics import get_logger
from worker_bee.query_plan import QueryPlanStep, explain_query_plan

logger = get_logger(__name__)

# The statements below are the extractor's database access, kept as constants so
# their access path can be explained and asserted (see access_paths) instead of
# only being visible as a string inline in the query function.  ``{placeholders}``
# marks the host-parameter list built from a variable-length ID batch.
ACCEPTANCE_GATES_SQL = (
    "SELECT id, truth_value, reviewed_at, verified_at FROM nodes "
    "WHERE id IN ({placeholders})"
)
NOGOODS_SQL = "SELECT id, nodes_json FROM nogoods"
COUNT_IN_MEMBERS_SQL = (
    "SELECT COUNT(*) as c FROM nodes WHERE id IN ({placeholders}) "
    "AND truth_value = 'IN'"
)
FIND_GATED_SQL = """
        SELECT j.node_id, j.antecedents_json, n.text, n.source
        FROM justifications j
        JOIN nodes n ON n.id = j.node_id
        WHERE n.truth_value = 'IN'
          AND (n.verified_at IS NULL OR n.verified_at = '')
        ORDER BY j.rowid
    """
FIND_GATED_OUT_SQL = (
    "SELECT id FROM nodes WHERE id IN ({placeholders}) AND truth_value = 'OUT'"
)
FIND_STALE_SQL = """
        SELECT id, text, source, source_hash, created_at
        FROM nodes
        WHERE truth_value = 'IN'
          AND source != ''
          AND created_at != ''
    """
FIND_UNREVIEWED_SQL = """
        SELECT id, text, source
        FROM nodes
        WHERE truth_value = 'IN'
          AND created_at != ''
          AND (reviewed_at IS NULL OR reviewed_at = '')
    """


_EXTRACT_TYPES = ("gated", "contradiction", "stale", "unreviewed")


def extract(db_path: str | Path, *, types: list[str] | None = None) -> list[dict]:
    """Query reasons.db for actionable issues.

    ``types`` narrows extraction to the named issue types; ``None`` or an empty
    list extracts every type.  Raises ``FileNotFoundError`` when *db_path* does
    not exist.

    Returns a list of issue dicts, each with: id, type, belief_id,
    belief_text, source_files, description.

    ``types`` restricts extraction to a subset of ``gated``, ``contradiction``,
    ``stale`` and ``unreviewed`` (default: all four).  Raises ``FileNotFoundError``
    when the database path does not exist.  The database is only read.
    """
    db_path = Path(db_path)
    if not db_path.exists():
        logger.error("extract: database not found: %s", db_path)
        raise FileNotFoundError(f"Database not found: {db_path}")

    issues: list[dict] = []
    all_types = types or list(_EXTRACT_TYPES)

    if logger.isEnabledFor(logging.DEBUG):
        # Access-path quality is only observable by planning the statements, so
        # report the plans chosen for this database when diagnostics are on.
        # A partial (unplannable statement) or unreadable database must not turn
        # a diagnostic into an extraction failure, so any sqlite3 error while
        # planning is reported instead of raised.
        try:
            access_paths(db_path, types=all_types)
        except sqlite3.DatabaseError as exc:
            logger.warning("extract: access path unavailable: %s", exc)

    if "gated" in all_types:
        issues.extend(_find_gated(str(db_path)))
    if "contradiction" in all_types:
        issues.extend(_find_contradictions(str(db_path)))
    if "stale" in all_types:
        issues.extend(_find_stale(str(db_path)))
    if "unreviewed" in all_types:
        issues.extend(_find_unreviewed(str(db_path)))

    logger.info("extract: %d issue(s) from %s", len(issues), db_path)
    return issues


def filter_acceptance_gates(
    db_path: str | Path,
    issues: list[dict],
    *,
    require_reviewed: bool = True,
    require_verified: bool = True,
) -> list[dict]:
    """Keep only issues backed by accepted IN nodes.

    Database access belongs to extraction, so callers do not need to duplicate
    the node-state query.  Issues without one concrete belief ID (such as
    contradictions) cannot satisfy an acceptance gate and are excluded.
    """
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")
    if not require_reviewed and not require_verified:
        return issues
    # Contradiction issues use a display ID made from all of their members;
    # acceptance applies to every member rather than to that composite string.
    issue_members: dict[int, list[str]] = {}
    ids: set[str] = set()
    for index, issue in enumerate(issues):
        belief_id = issue.get("belief_id")
        if not isinstance(belief_id, str):
            continue
        if issue.get("type") == "contradiction":
            members = [member.strip() for member in belief_id.split(" vs ") if member.strip()]
        else:
            members = [belief_id]
        if members:
            issue_members[index] = members
            ids.update(members)
    if not ids:
        return []

    accepted: set[str] = set()
    # Keep each query below SQLite's usual host-parameter limit.  This also
    # avoids making acceptance depend on a connection-specific limit.
    batch_size = 900
    # This is a read path: a read-only connection keeps the shared hive's
    # journal mode intact.  ``sqlite3.Connection`` used as a context manager
    # only wraps a transaction, so close it explicitly instead.
    conn = sqlite_utils.connect(db_path, read_only=True)
    try:
        id_list = list(ids)
        for start in range(0, len(id_list), batch_size):
            batch = id_list[start:start + batch_size]
            placeholders = ",".join("?" for _ in batch)
            rows = conn.execute(
                ACCEPTANCE_GATES_SQL.format(placeholders=placeholders), tuple(batch)
            ).fetchall()
            accepted.update(
                row[0] for row in rows
                if row[1] == "IN"
                and (not require_reviewed or _valid_timestamp(row[2]))
                and (not require_verified or _valid_timestamp(row[3]))
            )
    finally:
        conn.close()

    return [
        issue for index, issue in enumerate(issues)
        if index in issue_members
        and all(member in accepted for member in issue_members[index])
    ]


def access_paths(
    db_path: str | Path, *, types: list[str] | None = None
) -> dict[str, list[QueryPlanStep]]:
    """Return the access path SQLite chooses for each extractor statement.

    Extraction is the module's database boundary, so this is where access-path
    quality becomes observable: ``EXPLAIN QUERY PLAN`` compiles each statement
    and reports whether it searches an index or scans a table.  Statements with
    variable-length ID lists are planned with a single representative host
    parameter, which is the shape used for a small batch.

    ``types`` narrows the report to the statements a matching :func:`extract`
    call would run, so a caller asking for one issue type is not told about a
    table its extraction does not touch.  ``None`` or an empty list reports
    every statement.  ``acceptance_gates`` is always included because
    :func:`filter_acceptance_gates` applies to every extraction result.
    """
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")
    selected = types or list(_EXTRACT_TYPES)
    plans = {
        "acceptance_gates": (ACCEPTANCE_GATES_SQL.format(placeholders="?"), ("x",)),
    }
    if "gated" in selected:
        plans["gated"] = (FIND_GATED_SQL, ())
        plans["gated_out"] = (FIND_GATED_OUT_SQL.format(placeholders="?"), ("x",))
    if "contradiction" in selected:
        plans["nogoods"] = (NOGOODS_SQL, ())
        plans["count_in_members"] = (
            COUNT_IN_MEMBERS_SQL.format(placeholders="?"),
            ("x",),
        )
    if "stale" in selected:
        plans["stale"] = (FIND_STALE_SQL, ())
    if "unreviewed" in selected:
        plans["unreviewed"] = (FIND_UNREVIEWED_SQL, ())

    conn = sqlite_utils.connect(db_path, read_only=True)
    try:
        observed = {
            name: explain_query_plan(conn, sql, params)
            for name, (sql, params) in plans.items()
        }
    finally:
        conn.close()
    for name, steps in observed.items():
        logger.debug(
            "extract: %s access path: %s",
            name,
            "; ".join(step.detail for step in steps),
        )
    return observed


def _find_gated(db_path: str) -> list[dict]:
    """Find unverified IN nodes that have an OUT antecedent.

    Only nodes whose ``verified_at`` is NULL or empty are considered; a node
    that has been verified is not reported even if an antecedent is OUT.
    """
    conn = sqlite_utils.connect(db_path, read_only=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(FIND_GATED_SQL).fetchall()

    issues = []
    issues_by_node = {}
    out_names_by_node = {}
    for row in rows:
        try:
            antecedents = json.loads(row["antecedents_json"])
        except (json.JSONDecodeError, TypeError) as exc:
            logger.warning(
                "extract: skipping justification for node %s: antecedents_json is "
                "not valid JSON (%s)",
                row["node_id"],
                exc,
            )
            continue
        if not isinstance(antecedents, list) or not antecedents:
            logger.warning(
                "extract: skipping justification for node %s: antecedents_json "
                "decoded to %s, expected a non-empty list of node IDs",
                row["node_id"],
                type(antecedents).__name__,
            )
            continue
        if not all(isinstance(antecedent, str) for antecedent in antecedents):
            logger.warning(
                "extract: skipping justification for node %s: antecedents_json "
                "contains non-string node IDs %r",
                row["node_id"],
                antecedents,
            )
            continue

        placeholders = ",".join("?" for _ in antecedents)
        out_ids = {
            out_ant["id"]
            for out_ant in conn.execute(
                FIND_GATED_OUT_SQL.format(placeholders=placeholders),
                antecedents,
            )
        }

        node_id = row["node_id"]
        out_names = out_names_by_node.setdefault(node_id, [])
        for antecedent in antecedents:
            if antecedent in out_ids and antecedent not in out_names:
                out_names.append(antecedent)
        if not out_names:
            continue

        issue = issues_by_node.get(node_id)
        if issue is None:
            issue = {
                "id": f"gated-{len(issues)}",
                "type": "gated",
                "belief_id": node_id,
                "belief_text": row["text"],
                "source_files": _parse_sources(row["source"]),
                "description": "",
            }
            issues_by_node[node_id] = issue
            issues.append(issue)

        issue["description"] = (
            f"Node is IN but antecedent(s) {', '.join(out_names)} are OUT"
        )

    conn.close()
    return issues


def _find_contradictions(db_path: str) -> list[dict]:
    """Find nogoods where all member nodes are still IN."""
    conn = sqlite_utils.connect(db_path, read_only=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(NOGOODS_SQL).fetchall()

    issues = []
    for row in rows:
        try:
            members = json.loads(row["nodes_json"])
        except (json.JSONDecodeError, TypeError) as exc:
            logger.warning(
                "extract: skipping nogood %s: nodes_json is not valid JSON (%s)",
                row["id"],
                exc,
            )
            continue
        if not isinstance(members, list) or len(members) < 2:
            logger.warning(
                "extract: skipping nogood %s: nodes_json decoded to %s, expected a "
                "list of at least two node IDs",
                row["id"],
                type(members).__name__,
            )
            continue
        if not all(isinstance(member, str) for member in members):
            logger.warning(
                "extract: skipping nogood %s: nodes_json contains non-string "
                "node IDs %r",
                row["id"],
                members,
            )
            continue

        placeholders = ",".join("?" for _ in members)
        in_count = conn.execute(
            COUNT_IN_MEMBERS_SQL.format(placeholders=placeholders),
            members,
        ).fetchone()["c"]

        if in_count == len(members):
            issues.append({
                "id": f"contradiction-{len(issues)}",
                "type": "contradiction",
                "belief_id": " vs ".join(members),
                "belief_text": "",
                "source_files": [],
                "description": f"Nogood {row['id']}: all {len(members)} members are IN",
            })

    conn.close()
    return issues


def _find_stale(db_path: str) -> list[dict]:
    """Find nodes whose source files may have changed since derivation."""
    conn = sqlite_utils.connect(db_path, read_only=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(FIND_STALE_SQL).fetchall()
    conn.close()

    issues = []
    for row in rows:
        sources = _parse_sources(row["source"])
        for src in sources:
            p = Path(src)
            if p.exists() and p.stat().st_mtime > _iso_to_ts(row["created_at"]):
                issues.append({
                    "id": f"stale-{len(issues)}",
                    "type": "stale",
                    "belief_id": row["id"],
                    "belief_text": row["text"],
                    "source_files": sources,
                    "description": f"Source file {src} modified after node creation",
                })
                break

    return issues


def _find_unreviewed(db_path: str) -> list[dict]:
    """Find derived nodes that haven't been reviewed.

    Nodes whose ``created_at`` is empty are skipped as well as reviewed ones.
    """
    conn = sqlite_utils.connect(db_path, read_only=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(FIND_UNREVIEWED_SQL).fetchall()
    conn.close()

    return [
        {
            "id": f"unreviewed-{i}",
            "type": "unreviewed",
            "belief_id": row["id"],
            "belief_text": row["text"],
            "source_files": _parse_sources(row["source"]),
            "description": "Derived node has not been reviewed",
        }
        for i, row in enumerate(rows)
    ]


def _normalize_iso(iso_str: str) -> str:
    """Make an ISO 8601 UTC timestamp parseable on Python 3.10.

    ``datetime.fromisoformat`` only accepts a trailing ``Z`` (UTC designator)
    from Python 3.11 onward, so rewrite it as an explicit ``+00:00`` offset.

    Non-``str`` values are returned unchanged so that ``fromisoformat`` still
    raises the ``TypeError`` that callers already handle.
    """
    if not isinstance(iso_str, str):
        return iso_str
    if iso_str.endswith("Z"):
        return iso_str[:-1] + "+00:00"
    return iso_str


def _valid_timestamp(value: object) -> bool:
    """Return whether an acceptance field contains a valid ISO timestamp."""
    if not isinstance(value, str) or not value.strip():
        return False
    timestamp = value.strip()
    if "T" not in timestamp and " " not in timestamp:
        return False
    try:
        datetime.fromisoformat(_normalize_iso(timestamp))
    except ValueError:
        return False
    return True


def _parse_sources(source: str | None) -> list[str]:
    if not source:
        return []
    return [s.strip() for s in source.split(",") if s.strip()]


def _iso_to_ts(iso_str: str) -> float:
    from datetime import datetime, timezone
    try:
        dt = datetime.fromisoformat(_normalize_iso(iso_str))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except (ValueError, TypeError):
        return 0.0
