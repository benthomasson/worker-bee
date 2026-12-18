"""Shared belief-store schema fixtures for the read-path tests.

Rather than repeating the DDL in each test module, tests that need a reasons
database import it from here.  :data:`CANONICAL_SCHEMA` mirrors the physical
schema shipped by ``ftl-reasons``; :data:`RENAMED_SCHEMA` has the same logical
content under different physical identifiers, which is what the schema
resolution in :mod:`worker_bee.schema` must follow.
"""

import json
import sqlite3

CANONICAL_SCHEMA = """
    CREATE TABLE nodes (
        id TEXT PRIMARY KEY,
        text TEXT NOT NULL,
        truth_value TEXT NOT NULL DEFAULT 'IN',
        supporting_justification INTEGER DEFAULT NULL,
        source TEXT DEFAULT '',
        source_url TEXT DEFAULT '',
        source_hash TEXT DEFAULT '',
        text_hash TEXT DEFAULT '',
        date TEXT DEFAULT '',
        metadata_json TEXT DEFAULT '{}',
        created_at TEXT DEFAULT '',
        updated_at TEXT DEFAULT '',
        reviewed_at TEXT DEFAULT '',
        verified_at TEXT DEFAULT '',
        retracted_at TEXT DEFAULT ''
    );

    CREATE TABLE justifications (
        rowid INTEGER PRIMARY KEY AUTOINCREMENT,
        node_id TEXT NOT NULL REFERENCES nodes(id),
        type TEXT NOT NULL,
        antecedents_json TEXT NOT NULL DEFAULT '[]',
        outlist_json TEXT NOT NULL DEFAULT '[]',
        label TEXT DEFAULT '',
        content_hash TEXT DEFAULT ''
    );

    CREATE TABLE nogoods (
        id TEXT PRIMARY KEY,
        nodes_json TEXT NOT NULL DEFAULT '[]',
        discovered TEXT DEFAULT '',
        resolution TEXT DEFAULT ''
    );
"""

# Same logical content, different physical identifiers: `node` (not `nodes`),
# `belief_id` (not `id`), `truth` (not `truth_value`), `antecedents` /
# `node_list` (not the *_json spellings), `metadata` (not `metadata_json`).
RENAMED_SCHEMA = """
    CREATE TABLE node (
        belief_id TEXT PRIMARY KEY,
        text TEXT NOT NULL,
        truth TEXT NOT NULL DEFAULT 'IN',
        supporting_justification INTEGER DEFAULT NULL,
        source TEXT DEFAULT '',
        source_url TEXT DEFAULT '',
        source_hash TEXT DEFAULT '',
        text_hash TEXT DEFAULT '',
        date TEXT DEFAULT '',
        metadata TEXT DEFAULT '{}',
        created_at TEXT DEFAULT '',
        updated_at TEXT DEFAULT '',
        reviewed_at TEXT DEFAULT '',
        verified_at TEXT DEFAULT '',
        retracted_at TEXT DEFAULT ''
    );

    CREATE TABLE justification (
        rowid INTEGER PRIMARY KEY AUTOINCREMENT,
        node_id TEXT NOT NULL REFERENCES node(belief_id),
        type TEXT NOT NULL,
        antecedents TEXT NOT NULL DEFAULT '[]',
        outlist_json TEXT NOT NULL DEFAULT '[]',
        label TEXT DEFAULT '',
        content_hash TEXT DEFAULT ''
    );

    CREATE TABLE nogood (
        id TEXT PRIMARY KEY,
        node_list TEXT NOT NULL DEFAULT '[]',
        discovered TEXT DEFAULT '',
        resolution TEXT DEFAULT ''
    );
"""

# Per-schema insert statements, keyed by logical purpose so seeding code does
# not have to know the physical spelling either.
_INSERT_NODE = {
    "canonical": (
        "INSERT INTO nodes (id, text, truth_value, source, created_at) "
        "VALUES (?, ?, ?, ?, ?)"
    ),
    "renamed": (
        "INSERT INTO node (belief_id, text, truth, source, created_at) "
        "VALUES (?, ?, ?, ?, ?)"
    ),
}

_INSERT_JUSTIFICATION = {
    "canonical": (
        "INSERT INTO justifications (node_id, type, antecedents_json) "
        "VALUES (?, ?, ?)"
    ),
    "renamed": (
        "INSERT INTO justification (node_id, type, antecedents) VALUES (?, ?, ?)"
    ),
}

_INSERT_NOGOOD = {
    "canonical": "INSERT INTO nogoods (id, nodes_json) VALUES (?, ?)",
    "renamed": "INSERT INTO nogood (id, node_list) VALUES (?, ?)",
}

SCHEMAS = {"canonical": CANONICAL_SCHEMA, "renamed": RENAMED_SCHEMA}


def make_db(path, schema="canonical"):
    """Create a reasons database and return an open connection to it."""
    ddl = SCHEMAS.get(schema, schema)
    conn = sqlite3.connect(str(path))
    conn.executescript(ddl)
    conn.commit()
    return conn


def seed(conn, *, schema="canonical"):
    """Insert one IN node, one OUT node, a gated justification, and a nogood.

    ``kept`` is IN with an OUT antecedent ``dropped``; the nogood lists both.
    """
    insert_node = _INSERT_NODE[schema]
    conn.execute(
        insert_node,
        ("kept", "Kept node", "IN", "s.md", "2026-01-01T00:00:00"),
    )
    conn.execute(
        insert_node,
        ("dropped", "Dropped node", "OUT", "s.md", "2026-01-01T00:00:00"),
    )
    conn.execute(
        _INSERT_JUSTIFICATION[schema],
        ("kept", "SL", json.dumps(["dropped"])),
    )
    conn.execute(
        _INSERT_NOGOOD[schema],
        ("ng", json.dumps(["kept", "dropped"])),
    )
    conn.commit()
