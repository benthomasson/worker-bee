"""Shared pytest fixtures.

Langfuse tracing is best-effort and enabled by ambient environment variables.
Tests that exercise model invocation must never construct a real Langfuse
client or emit network traces, so the tracing gates are neutralized for every
test and restored afterwards.
"""

import sqlite3

import pytest

import worker_bee.llm as llm


@pytest.fixture
def reasons_db(tmp_path):
    """Create a minimal reasons.db with the real schema."""
    db_path = tmp_path / "reasons.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript("""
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
    """)
    conn.close()
    return db_path


@pytest.fixture(autouse=True)
def _isolate_langfuse(monkeypatch):
    """Keep Langfuse disabled unless a test explicitly enables it."""
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.setattr(llm, "_langfuse_handler", None)
    monkeypatch.setattr(llm, "_langfuse_checked", False)
    monkeypatch.setattr(llm, "_langfuse_client", None)
    monkeypatch.setattr(llm, "_langfuse_client_checked", False)
    monkeypatch.setattr(llm, "_langfuse_client_warned", False)
    monkeypatch.setattr(llm, "_langfuse_client_retry_after", 0.0)
    yield
