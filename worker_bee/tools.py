"""Tool definitions and execution for code-editing loops.

Adapted from claude_code_python/tools.py. Each tool has a JSON schema
(sent to the LLM) and a Python implementation that runs when the model
requests it.
"""

from __future__ import annotations

import glob as glob_module
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from worker_bee import sqlite_utils
from worker_bee.workspace import get_workspace_root, set_workspace_root as _configure_workspace_root
from worker_bee.diagnostics import get_logger

logger = get_logger(__name__)


# Safety cap for read_file when the caller does not pass an explicit ``limit``.
# Without it a single read of a multi-megabyte file would dump an unbounded
# amount of text into the agent loop's context window.  It is only a default:
# callers page past it with ``offset`` or override it with an explicit ``limit``.
DEFAULT_MAX_READ_LINES = 2000

# Backwards-compatible alias.  The constant used to be named ``MAX_READ_LINES``;
# keep that name importable so external users of the module do not break.  It
# now tracks the default cap, which is the only limit ``read_file`` applies on
# its own.
MAX_READ_LINES = DEFAULT_MAX_READ_LINES


TOOLS = [
    {
        "name": "read_file",
        "description": (
            "Read the contents of a file. By default the complete file is "
            f"returned, up to a {DEFAULT_MAX_READ_LINES}-line safety cap. For "
            "very large files, use offset and limit to page through a specific "
            "line range."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The path to the file to read",
                },
                "offset": {
                    "type": "integer",
                    "description": "Line number to start reading from (1-based, default: 1)",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "description": (
                        f"Maximum number of lines to read (default: "
                        f"{DEFAULT_MAX_READ_LINES}-line safety cap; must be a "
                        f"positive integer)"
                    ),
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write content to a file. Creates the file if it doesn't exist, overwrites if it does.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The path to the file to write",
                },
                "content": {
                    "type": "string",
                    "description": "The content to write to the file",
                },
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "edit_file",
        "description": (
            "Make a surgical edit to a file by replacing an exact string match. "
            "The old_string must appear exactly once in the file. "
            "Use read_file first to see the current contents. "
            "Prefer this over write_file when modifying existing files."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The path to the file to edit",
                },
                "old_string": {
                    "type": "string",
                    "description": "The exact string to find and replace (must be unique in the file)",
                },
                "new_string": {
                    "type": "string",
                    "description": "The string to replace it with",
                },
            },
            "required": ["path", "old_string", "new_string"],
        },
    },
    {
        "name": "grep",
        "description": (
            "Search for a regex pattern across files in a directory. "
            "Returns matching lines with file paths and line numbers."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "The regex pattern to search for",
                },
                "path": {
                    "type": "string",
                    "description": "The directory to search in (defaults to current directory)",
                    "default": ".",
                },
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "glob",
        "description": (
            "Find files matching a glob pattern (e.g. '**/*.py' for all Python files). "
            "Returns a list of matching file paths."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "The glob pattern to match",
                },
                "path": {
                    "type": "string",
                    "description": "The directory to search in (defaults to current directory)",
                    "default": ".",
                },
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "run_command",
        "description": (
            "Run an approved command in the workspace and return its output. "
            "Commands run without a shell; shell operators, pipelines, and "
            "redirections are not supported. Quote arguments with standard shell quoting."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The command and arguments to run (no shell syntax)",
                }
            },
            "required": ["command"],
        },
    },
    {
        "name": "list_memory",
        "description": (
            "List your previous tool calls from this session. Returns an index "
            "of tool call IDs, names, and short summaries. Use this when you need "
            "to recall what you did earlier — old tool calls may have been evicted "
            "from context but their results are still stored."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "retrieve_memory",
        "description": (
            "Retrieve the full result of a previous tool call by its ID. "
            "Use after list_memory to pull back a specific result that may have "
            "been evicted from context."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "id": {
                    "type": "integer",
                    "description": "The tool call ID from list_memory",
                },
            },
            "required": ["id"],
        },
    },
    {
        "name": "write_note",
        "description": (
            "Write a named note to yourself for later reference. Notes are "
            "stored in a persistent project-level notes file (survives context "
            "eviction AND is reloaded at the start of future sessions). "
            "Each note has a kebab-case name (e.g. 'plan-for-refactoring', "
            "'open-questions') that stays stable across sessions — use it to "
            "update or delete the note later. Names must be unique. "
            "For durable conclusions you want to keep long-term, prefer "
            "add_belief instead: notes are scratch, beliefs are knowledge."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": (
                        "Short kebab-case slug for the note "
                        "(e.g. 'plan-for-refactoring', 'open-questions'). "
                        "Must be unique. If omitted, auto-derived from text."
                    ),
                },
                "note": {
                    "type": "string",
                    "description": "The note to store",
                },
            },
            "required": ["note"],
        },
    },
    {
        "name": "list_notes",
        "description": (
            "List all persistent notes from the project-level notes store. "
            "Returns each note with its name, timestamp, and text. "
            "Use this at the start of a session or when you need to "
            "recall what you or a previous session wrote down. "
            "Use the name with update_note and delete_note."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Max notes to return (default: 50, most recent last)",
                },
            },
        },
    },
    {
        "name": "update_note",
        "description": (
            "Replace an existing persistent note identified by name. "
            "Use list_notes first to find the name. Returns confirmation "
            "with the new note text."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The kebab-case name of the note to update (from list_notes)",
                },
                "note": {
                    "type": "string",
                    "description": "The replacement note text",
                },
            },
            "required": ["name", "note"],
        },
    },
    {
        "name": "delete_note",
        "description": (
            "Remove a persistent note identified by name from the notes store. "
            "Use list_notes first to find the name."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The kebab-case name of the note to delete (from list_notes)",
                },
            },
            "required": ["name"],
        },
    },
]

CHAT_TOOLS = [
    {
        "name": "ask_user_question",
        "description": (
            "Ask the user a clarifying question and wait for their response. "
            "Use this when you need more information to proceed — e.g. which "
            "approach to take, what file to focus on, or confirmation before "
            "a destructive action. The user's answer is returned as the tool result."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The question to ask the user",
                },
            },
            "required": ["question"],
        },
    },
]

BELIEF_TOOLS = [
    {
        "name": "show_belief",
        "description": (
            "Look up a belief by ID from the reasons database. Returns the belief's "
            "text, truth value, source, justifications, dependents, and metadata."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "id": {
                    "type": "string",
                    "description": "The belief ID (e.g. 'wgpu-backend-is-mandatory')",
                },
            },
            "required": ["id"],
        },
    },
    {
        "name": "search_beliefs",
        "description": (
            "Search for beliefs by keyword. Searches both belief IDs and text. "
            "Returns matching beliefs with their truth values."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keyword to search for in belief IDs and text",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max results to return (default: 20)",
                },
                "format": {
                    "type": "string",
                    "description": (
                        "Output format — 'full' (default: id plus the first 120 "
                        "chars of text) or 'names-only' (id only, ~6.5x fewer "
                        "tokens). Use 'names-only' for broad orientation, then "
                        "show_belief for the beliefs you need full text on."
                    ),
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "list_blockers",
        "description": (
            "List beliefs that are blocking other beliefs (gated issues). "
            "These are IN beliefs whose presence keeps other beliefs OUT. "
            "This shows the most actionable issues in the belief network."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "add_belief",
        "description": (
            "Add a new belief to the local belief database. The belief ID must "
            "not already exist in either the local or hive database. Use this to "
            "record findings, conclusions, or new claims discovered during the task."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "id": {
                    "type": "string",
                    "description": "Unique belief ID in kebab-case (e.g. 'dispatcher-retries-on-429')",
                },
                "text": {
                    "type": "string",
                    "description": "The belief text — a single atomic claim",
                },
                "source": {
                    "type": "string",
                    "description": "Provenance — where this belief came from (e.g. a file path)",
                },
            },
            "required": ["id", "text"],
        },
    },
    {
        "name": "retract_belief",
        "description": (
            "Retract an existing belief (mark it OUT) in the local belief database. "
            "This cascades: any beliefs that depend on it are re-evaluated and may "
            "go OUT too. Use this when a belief has turned out to be wrong or "
            "outdated. Provide a short reason for the retraction (recommended)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "id": {
                    "type": "string",
                    "description": "The belief ID to retract (e.g. 'notes-not-persisted-to-disk')",
                },
                "reason": {
                    "type": "string",
                    "description": "Why the belief is being retracted (stored in metadata for the audit trail)",
                },
            },
            "required": ["id"],
        },
    },
    {
        "name": "supersede_belief",
        "description": (
            "Replace an existing belief with a new, corrected version. Creates a new "
            "belief (auto-ID'd '<old_id>-v2' unless you supply one) that supersedes the "
            "old one. The old belief goes OUT while the new one is IN; supersession is "
            "reversible. Use this when a belief needs to be updated rather than deleted."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "id": {
                    "type": "string",
                    "description": "The belief ID to supersede (the old one)",
                },
                "text": {
                    "type": "string",
                    "description": "The corrected belief text — a single atomic claim that replaces the old one",
                },
                "new_id": {
                    "type": "string",
                    "description": "Optional ID for the new belief (defaults to '<id>-v2' if it would not collide)",
                },
            },
            "required": ["id", "text"],
        },
    },
    {
        "name": "propose_retraction",
        "description": (
            "Propose retracting a hive belief (mark it OUT) WITHOUT changing any "
            "truth value. Creates a pending proposal in the hive that a human (or "
            "policy) must accept before the retraction applies. Use this for beliefs "
            "that live in the read-only hive — retract_belief only works on the local "
            "brain. Returns the proposal id and the computed cascade impact."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "target_id": {
                    "type": "string",
                    "description": "The belief ID to retract (e.g. 'notes-not-persisted-to-disk')",
                },
                "reason": {
                    "type": "string",
                    "description": "Why the belief should be retracted (free text)",
                },
                "basis": {
                    "type": "string",
                    "description": "Evidential basis: 'source-divergence' | 'detected-contradiction' | 'prior-knowledge' (default)",
                },
                "evidence": {
                    "type": "string",
                    "description": "Supporting evidence for the retraction",
                },
                "failure_mode": {
                    "type": "string",
                    "description": "How the original belief fails: 'smuggled-premise' | 'unsupported-superlative' | 'false-causal-link' | 'domain-conflation' | 'contradicted-by-source' | 'stale'",
                },
            },
            "required": ["target_id"],
        },
    },
    {
        "name": "propose_supersede",
        "description": (
            "Propose superseding a hive belief with corrected text WITHOUT changing "
            "any truth value. Creates a pending proposal in the hive that a human "
            "(or policy) must accept before the supersession applies. Use this for "
            "beliefs that live in the read-only hive — supersede_belief only works on "
            "the local brain. Returns the proposal id, the generated new belief id, "
            "and the computed cascade impact."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "old_id": {
                    "type": "string",
                    "description": "The belief ID to supersede (the old one)",
                },
                "new_text": {
                    "type": "string",
                    "description": "The corrected belief text — a single atomic claim that replaces the old one",
                },
                "new_id": {
                    "type": "string",
                    "description": "Optional ID for the replacement belief (defaults to '<old_id>-vN' if it would not collide)",
                },
                "reason": {
                    "type": "string",
                    "description": "Why the belief should be superseded (free text)",
                },
                "basis": {
                    "type": "string",
                    "description": "Evidential basis: 'source-divergence' | 'detected-contradiction' | 'prior-knowledge' (default)",
                },
                "evidence": {
                    "type": "string",
                    "description": "Supporting evidence for the replacement",
                },
                "failure_mode": {
                    "type": "string",
                    "description": "How the original belief fails: 'smuggled-premise' | 'unsupported-superlative' | 'false-causal-link' | 'domain-conflation' | 'contradicted-by-source' | 'stale'",
                },
            },
            "required": ["old_id", "new_text"],
        },
    },
    {
        "name": "list_hive_proposals",
        "description": (
            "List hive proposals (pending retraction/supersession/addition requests) "
            "and their status. Read-only. Use this to see what has been proposed for "
            "the hive and what is still awaiting a human accept/reject."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "description": "Filter by status: 'pending' | 'accepted' | 'rejected' | 'withdrawn' | 'stale' (default: all)",
                },
                "target": {
                    "type": "string",
                    "description": "Filter by target belief ID",
                },
                "proposer": {
                    "type": "string",
                    "description": "Filter by proposer (e.g. 'worker-bee')",
                },
            },
        },
    },
]


DEFAULT_NOTES_PATH = ".worker-bee/notes.jsonl"
MAX_PERSISTENT_NOTES = 100  # cap the persisted note history; oldest are rotated out

# Version of the on-disk record shape for `.worker-bee/notes.jsonl`.  Kept
# explicit so readers can reject records written by an incompatible writer
# instead of silently misinterpreting them.
NOTE_SCHEMA_VERSION = 1

# Timestamp shape for a notes record.  A JSON Schema `format: date-time`
# annotation is not enforced by every implementation, so the shape is pinned
# with an explicit pattern that both `NOTE_RECORD_SCHEMA` and
# `_parse_note_timestamp` use.  The pattern is anchored (and deliberately
# avoids Python-only syntax such as `\Z`) so it means the same thing to the
# `jsonschema` validator and to `re`.  An empty string stays legal because
# legacy records were written without a `ts`.
#
# The guarantee is one-way, and that is the intended contract: every record
# `validate_note_record` returns is also valid per this schema.  The schema
# itself only pins the *shape*, so a right-shaped but impossible value such as
# `2026-99-99T99:99:99` passes the pattern and is still rejected by the
# calendar parse in `_parse_note_timestamp`.
_NOTE_TS_PATTERN = (
    r"^$|^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"
    r"(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?$"
)

# Declarative schema for a single `.worker-bee/notes.jsonl` record.  This is
# the authoritative description of the persisted format: one JSON object per
# line holding the note text, the identity/name it is addressed by, and the
# timestamp of its last write.  `validate_note_record` implements the same
# rules and is what actually runs; it additionally repairs (rather than
# rejects) a merely non-canonical `name`, so every record it returns is also a
# valid record per this schema.
NOTE_RECORD_SCHEMA: dict = {
    "type": "object",
    "required": ["note"],
    "additionalProperties": True,
    "properties": {
        "schema_version": {
            "type": "integer",
            "minimum": 1,
            "maximum": NOTE_SCHEMA_VERSION,
        },
        # Writers always emit a kebab-case slug; readers additionally accept
        # legacy names as long as they stay whitespace-free and addressable.
        "name": {"type": "string", "minLength": 1,
                 "pattern": r"^[A-Za-z0-9._-]+$"},
        "note": {"type": "string", "minLength": 1},
        "ts": {"type": "string", "pattern": _NOTE_TS_PATTERN},
    },
}

_NOTE_NAME_RE = re.compile(NOTE_RECORD_SCHEMA["properties"]["name"]["pattern"])
_NOTE_TS_RE = re.compile(NOTE_RECORD_SCHEMA["properties"]["ts"]["pattern"])


class NoteSchemaError(ValueError):
    """Raised when a notes record does not satisfy ``NOTE_RECORD_SCHEMA``."""


def _slugify_note_name(text: str) -> str:
    """Derive a kebab-case note name from arbitrary text."""
    slug = text.lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "-", slug)
    slug = slug.strip("-")
    return slug[:60] or "note"


def _coerce_note_name(name) -> str:
    """Return a valid, addressable note name for ``name``.

    Writers get a kebab-case slug.  Readers must not lose the identity of an
    existing note, so a name that is merely non-canonical (e.g. ``Plan 1``) is
    repaired by replacing whitespace rather than being re-slugified from the
    note text.
    """
    if not isinstance(name, str) or not name.strip():
        return ""
    candidate = name.strip()
    if _NOTE_NAME_RE.match(candidate):
        return candidate
    repaired = re.sub(r"[^A-Za-z0-9._-]+", "-", candidate).strip("-")
    return repaired or _slugify_note_name(candidate)


def _parse_note_timestamp(value: str) -> datetime | None:
    """Parse an ISO-8601 note timestamp, or return None if it is invalid.

    The shape is gated by the same pattern the declarative schema uses, so
    every timestamp this accepts is also schema-valid; ``fullmatch`` (rather
    than ``match``) keeps a trailing newline out, which the schema's ``$``
    would tolerate.  The pattern only pins the shape, so the calendar parse
    below still has to reject impossible dates such as
    ``2026-99-99T99:99:99``.  No trimming is done: accepting a padded value
    here would break the one-way guarantee, because the schema validates the
    string that gets written back out.
    """
    if not isinstance(value, str) or not _NOTE_TS_RE.fullmatch(value):
        return None
    candidate = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        return datetime.fromisoformat(candidate)
    except ValueError:
        return None


def validate_note_record(record, *, line_no: int | None = None) -> dict:
    """Validate (and normalize) one ``.worker-bee/notes.jsonl`` record.

    ``record`` is the decoded JSON value for a single line of the notes file.
    It must be a JSON object with a non-empty string ``note`` field and,
    when present, a string ``ts`` holding an ISO-8601 timestamp, a non-empty
    addressable string ``name``, and an integer ``schema_version`` no newer
    than ``NOTE_SCHEMA_VERSION``.

    Missing or malformed ``name`` values are normalized to an addressable
    kebab-case name (derived from the existing name when possible, otherwise
    from the note text), and a missing ``schema_version`` defaults to
    ``NOTE_SCHEMA_VERSION``.  Unknown extra fields are preserved.

    The returned record is always valid per ``NOTE_RECORD_SCHEMA``, so the
    store can never write a line the declared schema would reject.  The
    schema is not a *sufficient* condition though: it only pins the shape of
    ``ts``, so this validator is the stricter of the two (it also rejects
    right-shaped but impossible timestamps).

    Returns the normalized record.  Raises ``NoteSchemaError`` when the record
    cannot be interpreted, so callers never silently accept a corrupt note.
    """
    where = f"line {line_no}: " if line_no is not None else ""
    if not isinstance(record, dict):
        raise NoteSchemaError(
            f"{where}note record must be a JSON object, got {type(record).__name__}"
        )

    note = record.get("note")
    if not isinstance(note, str) or not note.strip():
        raise NoteSchemaError(
            f"{where}note record requires a non-empty string 'note' field"
        )

    schema_version = record.get("schema_version", NOTE_SCHEMA_VERSION)
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise NoteSchemaError(
            f"{where}'schema_version' must be an integer, got {schema_version!r}"
        )
    if not 1 <= schema_version <= NOTE_SCHEMA_VERSION:
        raise NoteSchemaError(
            f"{where}unsupported 'schema_version' {schema_version} "
            f"(this worker-bee supports 1..{NOTE_SCHEMA_VERSION})"
        )

    ts = record.get("ts", "")
    if not isinstance(ts, str):
        raise NoteSchemaError(f"{where}'ts' must be a string, got {ts!r}")
    if ts and _parse_note_timestamp(ts) is None:
        raise NoteSchemaError(
            f"{where}'ts' must be an ISO-8601 timestamp, got {ts!r}"
        )

    entry = dict(record)
    entry["schema_version"] = NOTE_SCHEMA_VERSION
    entry["ts"] = ts
    entry["note"] = note
    entry["name"] = _coerce_note_name(record.get("name")) or _slugify_note_name(note)
    return entry


class NoteStore:
    """Persistent project-level notes store.

    Notes are stored as JSONL (one JSON object per line) in a shared file
    (default: .worker-bee/notes.jsonl). The same store can be reused across
    chat rounds and sessions so notes survive beyond a single edit loop.

    Each entry has the shape described by ``NOTE_RECORD_SCHEMA``:
        {"schema_version": <int>, "ts": <iso-timestamp>, "note": <text>,
         "name": <kebab-case-slug>}

    Every record read from and written to the file is checked by
    ``validate_note_record`` so a malformed line can never become a note.

    Notes are addressed by their ``name`` — a short kebab-case slug chosen
    by the caller (e.g. ``plan-for-refactoring``, ``open-questions``).
    ``add`` refuses a name that already exists, so names chosen through the
    public API are unique.  Loading a file that already contains duplicates
    keeps those records distinct by suffixing later ones (``dup-2``), so a
    name is not guaranteed to be a unique address for a loaded file.
    """

    def __init__(self, path: str | None = DEFAULT_NOTES_PATH,
                 max_notes: int = MAX_PERSISTENT_NOTES):
        self.path = Path(path) if path else None
        self.max_notes = max_notes
        self._notes: list[dict] = self._load()

    @property
    def enabled(self) -> bool:
        return self.path is not None

    @staticmethod
    def _slugify(text: str) -> str:
        """Derive a kebab-case slug from arbitrary text."""
        return _slugify_note_name(text)

    def _load(self) -> list[dict]:
        if not self.path:
            return []
        if not self.path.exists():
            return []
        notes: list[dict] = []
        seen_names: set[str] = set()
        try:
            with open(self.path, "r") as f:
                for line_no, line in enumerate(f, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        decoded = json.loads(line)
                    except json.JSONDecodeError as exc:
                        logger.warning(
                            "notes: skipping unparseable %s line %d: %s",
                            self.path, line_no, exc,
                        )
                        continue
                    try:
                        entry = validate_note_record(decoded, line_no=line_no)
                    except NoteSchemaError as exc:
                        logger.warning(
                            "notes: skipping invalid %s record: %s", self.path, exc
                        )
                        continue
                    base = entry["name"]
                    suffix = 2
                    while entry["name"] in seen_names:
                        entry["name"] = f"{base}-{suffix}"
                        suffix += 1
                    seen_names.add(entry["name"])
                    notes.append(entry)
        except OSError:
            return []
        return notes

    def _flush(self) -> None:
        if not self.path:
            return
        # Validate before writing so a bad record can never reach the file
        # (callers roll back their in-memory state when this raises).
        text = "".join(
            json.dumps(validate_note_record(entry), ensure_ascii=False) + "\n"
            for entry in self._notes
        )
        _atomic_write_text(self.path, text)

    def _find(self, name: str) -> int:
        """Return the index of the note with the given name, or raise KeyError."""
        for i, entry in enumerate(self._notes):
            if entry.get("name") == name:
                return i
        raise KeyError(f"no note named '{name}'")

    def list(self) -> list[dict]:
        return list(self._notes)

    def add(self, note: str, name: str | None = None) -> str:
        """Append a note. Returns its name.

        Raises ``ValueError`` when the note text is empty or when ``name``
        normalizes onto a name that is already taken, and ``NoteSchemaError``
        when the resulting record would not satisfy ``NOTE_RECORD_SCHEMA``.
        When the store exceeds ``max_notes`` the oldest notes are evicted.

        Raises on persistence failure too: the in-memory state is rolled back
        so it never diverges from what is actually on disk.
        """
        if not note or not note.strip():
            raise ValueError("note text is empty")
        if name is None:
            name = self._slugify(note)
        entry = validate_note_record({
            "schema_version": NOTE_SCHEMA_VERSION,
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "note": note,
            "name": name,
        })
        existing_names = {e.get("name") for e in self._notes}
        if entry["name"] in existing_names:
            raise ValueError(
                f"a note named '{entry['name']}' already exists; "
                f"use update_note to modify it, or choose a different name"
            )
        previous = [dict(e) for e in self._notes]
        self._notes.append(entry)
        if self.max_notes and len(self._notes) > self.max_notes:
            self._notes = self._notes[-self.max_notes:]
        try:
            self._flush()
        except BaseException:
            self._notes = previous
            raise
        return entry["name"]

    def get(self, index: int) -> dict:
        if index < 0 or index >= len(self._notes):
            raise IndexError(
                f"note index {index} out of range (0..{len(self._notes) - 1})"
            )
        return self._notes[index]

    def get_by_name(self, name: str) -> dict:
        return self._notes[self._find(name)]

    def update(self, index: int, note: str) -> dict:
        if not note or not note.strip():
            raise ValueError("note text is empty")
        entry = self.get(index)
        previous = [dict(e) for e in self._notes]
        entry["note"] = note
        entry["ts"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        entry["schema_version"] = NOTE_SCHEMA_VERSION
        try:
            self._flush()
        except BaseException:
            self._notes = previous
            raise
        return entry

    def update_by_name(self, name: str, note: str) -> dict:
        return self.update(self._find(name), note)

    def delete(self, index: int) -> int:
        self.get(index)  # validates range
        previous = [dict(e) for e in self._notes]
        self._notes.pop(index)
        try:
            self._flush()
        except BaseException:
            self._notes = previous
            raise
        return len(self._notes)

    def delete_by_name(self, name: str) -> int:
        return self.delete(self._find(name))


class BeliefStore:
    """Handle on the layered belief databases.

    Holds the local (writable) brain path and the shared, read-only hive path,
    and answers path and existence/conflict questions about them.  Reads union
    both layers; writes go to the local layer only.  ID conflicts between the
    layers are rejected at construction — no silent shadowing.

    Construction is not side-effect free: ``_ensure_db`` creates the local
    schema when the database is missing (via ``reasons.api.init_db``) or opens
    and closes it to confirm it is usable (via ``reasons.storage.Storage``),
    and ``_check_id_conflicts`` reads both layers when both are configured.
    """

    def __init__(self, local_path: str | None = None, hive_path: str | None = None):
        self.local_path = local_path
        self.hive_path = hive_path
        if local_path:
            # Only the writable local layer is created/migrated and converted
            # to WAL.  The shared hive is never initialised or reconfigured
            # here: it belongs to another writer (and may be read-only).
            self._ensure_db(local_path)
        if local_path and hive_path:
            self._check_id_conflicts()

    @staticmethod
    def _ensure_db(db_path: str) -> None:
        """Initialize the database schema if it doesn't exist yet.

        Only called for the writable local layer: the shared hive is neither
        created nor reconfigured by this process.
        """
        import os
        if not os.path.exists(db_path):
            from reasons.api import init_db
            init_db(db_path=db_path)
        else:
            from reasons.storage import Storage
            store = Storage(db_path)
            store.close()
        # WAL is a property of the database file, so configuring it once here
        # also covers the connections the reasons API opens for writes.
        sqlite_utils.connect(db_path).close()

    @staticmethod
    def _get_ids(db_path: str, *, read_only: bool = False) -> set[str]:
        import sqlite3
        try:
            conn = sqlite_utils.connect(db_path, read_only=read_only)
        except sqlite3.OperationalError:
            if not read_only:
                # A writable layer that cannot be opened is a configuration
                # error: report it rather than silently reporting "no beliefs".
                raise
            # A read-only connection to a missing/unreadable hive cannot be
            # opened, which is equivalent to "it has no beliefs of its own".
            return set()
        try:
            return {r[0] for r in conn.execute("SELECT id FROM nodes").fetchall()}
        except sqlite3.OperationalError:
            return set()
        finally:
            conn.close()

    def _check_id_conflicts(self):
        local_ids = self._get_ids(self.local_path) if self.local_path else set()
        hive_ids = (
            self._get_ids(self.hive_path, read_only=True) if self.hive_path else set()
        )
        overlap = local_ids & hive_ids
        if overlap:
            raise ValueError(f"Belief ID conflict between local and hive: {overlap}")

    @property
    def hive_proposal_path(self) -> str | None:
        """The database path hive proposals target.

        Proposals live in the shared hive layer. When no separate hive is
        configured (single-DB mode), proposals fall back to the local layer
        so the propose → accept workflow still works.
        """
        return self.hive_path or self.local_path

    @property
    def db_paths(self) -> list[str]:
        """All database paths, local first."""
        paths = []
        if self.local_path:
            paths.append(self.local_path)
        if self.hive_path:
            paths.append(self.hive_path)
        return paths

    @property
    def has_any(self) -> bool:
        return bool(self.local_path or self.hive_path)

    def id_exists_in_hive(self, belief_id: str) -> bool:
        if not self.hive_path:
            return False
        conn = sqlite_utils.connect(self.hive_path, read_only=True)
        try:
            row = conn.execute("SELECT 1 FROM nodes WHERE id = ?", (belief_id,)).fetchone()
        finally:
            conn.close()
        return row is not None

    def id_exists_in_local(self, belief_id: str) -> bool:
        if not self.local_path:
            return False
        # Existence is a read: do not re-run the WAL configuration pragmas (and
        # rewrite the header) on every check.
        conn = sqlite_utils.connect(self.local_path, read_only=True)
        try:
            row = conn.execute("SELECT 1 FROM nodes WHERE id = ?", (belief_id,)).fetchone()
        finally:
            conn.close()
        return row is not None


_belief_store = BeliefStore()

# Tool execution is deliberately confined to the project workspace.  Commands
# are also run without a shell and must use an approved executable.
#
# In addition to the writable workspace, callers may grant READ-ONLY access to
# other directories (e.g. a dependency's source tree).  Read tools
# (read_file, grep, glob) resolve paths against the workspace OR any
# read-only root; write tools (write_file, edit_file) and run_command stay
# confined to the workspace.
_read_only_roots: list[Path] = []
_sandbox_read_paths: list[Path] = []
_edited_files: set[str] = set()
_ALLOWED_COMMANDS = frozenset({
    "awk", "cat", "cargo", "cut", "diff", "find", "git", "grep", "head",
    "ls", "pip", "pip3", "python", "python3", "pytest", "pwd", "rm", "ruff",
    "sed", "sort", "worker-bee",
    "tail", "tee", "tr", "uniq", "uv", "wc", "which",
})


# Linux Landlock is applied in the child process, rather than merely checking
# command-line paths in the parent.  This matters for programs such as Python,
# pytest, and git hooks, which can open arbitrary paths after they start.
_LANDLOCK_ACCESS_FS_EXECUTE = 1 << 0
_LANDLOCK_ACCESS_FS_WRITE_FILE = 1 << 1
_LANDLOCK_ACCESS_FS_READ_FILE = 1 << 2
_LANDLOCK_ACCESS_FS_READ_DIR = 1 << 3
_LANDLOCK_ACCESS_FS_REMOVE_DIR = 1 << 4
_LANDLOCK_ACCESS_FS_REMOVE_FILE = 1 << 5
_LANDLOCK_ACCESS_FS_MAKE_CHAR = 1 << 6
_LANDLOCK_ACCESS_FS_MAKE_DIR = 1 << 7
_LANDLOCK_ACCESS_FS_MAKE_REG = 1 << 8
_LANDLOCK_ACCESS_FS_MAKE_SOCK = 1 << 9
_LANDLOCK_ACCESS_FS_MAKE_FIFO = 1 << 10
_LANDLOCK_ACCESS_FS_MAKE_BLOCK = 1 << 11
_LANDLOCK_ACCESS_FS_MAKE_SYM = 1 << 12
_LANDLOCK_ACCESS_FS_REFER = 1 << 13
_LANDLOCK_ACCESS_FS_TRUNCATE = 1 << 14
_LANDLOCK_RULE_TYPE_PATH_BENEATH = 1


def _landlock_preexec(root: Path, read_paths: tuple[Path, ...] = ()) -> None:
    """Confine a subprocess to *root* on Linux kernels supporting Landlock.

    This runs after fork and before exec, so the restriction is inherited by
    the approved executable and anything it launches.  Failure is deliberate:
    silently running an unsandboxed child would make the command allowlist look
    like a filesystem boundary when it is not one.
    """
    if sys.platform != "linux":
        raise OSError("Landlock is unavailable on this platform")
    import ctypes

    # These numbers are stable on the architectures supported by Landlock, but
    # are not part of the Python API.  Refuse unknown architectures rather than
    # accidentally invoking an unrelated syscall.
    syscall_numbers = {
        "x86_64": (444, 445, 446),
        "aarch64": (444, 445, 446),
        "arm64": (444, 445, 446),
        "riscv64": (444, 445, 446),
        "ppc64le": (444, 445, 446),
        "s390x": (444, 445, 446),
    }
    try:
        create_ruleset, add_rule, restrict_self = syscall_numbers[os.uname().machine]
    except KeyError as exc:
        raise OSError("Landlock is unavailable on this architecture") from exc
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    pr_set_no_new_privs = 38
    # Probe the ABI before constructing the ruleset.  REFER and TRUNCATE were
    # added in ABI 2 and 3 respectively; including unavailable rights makes
    # older, otherwise usable kernels reject the ruleset with EINVAL.
    landlock_create_ruleset_version = 1
    abi = libc.syscall(create_ruleset, None, 0, landlock_create_ruleset_version)
    if abi < 1:
        raise OSError(ctypes.get_errno(), "Landlock is unavailable")
    all_access = (
        _LANDLOCK_ACCESS_FS_EXECUTE | _LANDLOCK_ACCESS_FS_WRITE_FILE |
        _LANDLOCK_ACCESS_FS_READ_FILE | _LANDLOCK_ACCESS_FS_READ_DIR |
        _LANDLOCK_ACCESS_FS_REMOVE_DIR | _LANDLOCK_ACCESS_FS_REMOVE_FILE |
        _LANDLOCK_ACCESS_FS_MAKE_CHAR | _LANDLOCK_ACCESS_FS_MAKE_DIR |
        _LANDLOCK_ACCESS_FS_MAKE_REG | _LANDLOCK_ACCESS_FS_MAKE_SOCK |
        _LANDLOCK_ACCESS_FS_MAKE_FIFO | _LANDLOCK_ACCESS_FS_MAKE_BLOCK |
        _LANDLOCK_ACCESS_FS_MAKE_SYM
    )
    if abi >= 2:
        all_access |= _LANDLOCK_ACCESS_FS_REFER
    if abi >= 3:
        all_access |= _LANDLOCK_ACCESS_FS_TRUNCATE

    class RulesetAttr(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64)]

    class PathBeneathAttr(ctypes.Structure):
        # struct landlock_path_beneath_attr is __u64 followed by __s32.
        # ctypes supplies the kernel's trailing alignment padding.
        _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

    if libc.prctl(pr_set_no_new_privs, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot set no-new-privileges")
    ruleset = RulesetAttr(all_access)
    fd = libc.syscall(create_ruleset, ctypes.byref(ruleset), ctypes.sizeof(ruleset), 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "Landlock is unavailable")
    # The child still needs to load its interpreter and shared libraries.
    # Permit read/execute access to standard system trees, while granting the
    # full set only beneath the configured workspace.
    read_execute = (_LANDLOCK_ACCESS_FS_EXECUTE | _LANDLOCK_ACCESS_FS_READ_FILE |
                    _LANDLOCK_ACCESS_FS_READ_DIR)
    paths = [(root, all_access)]
    dev_access = read_execute | _LANDLOCK_ACCESS_FS_WRITE_FILE
    for system_path in ("/bin", "/sbin", "/usr", "/lib", "/lib64", "/etc", "/tmp"):
        if os.path.isdir(system_path):
            paths.append((Path(system_path), read_execute))
    if os.path.isdir("/dev"):
        paths.append((Path("/dev"), dev_access))
    # PATH may contain a virtualenv or another project-local installation that
    # is not beneath a standard system directory.  Permit loading those files,
    # but never grant them write access.
    for path in read_paths:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved.is_dir() and resolved not in {item[0] for item in paths}:
            paths.append((resolved, read_execute))
    opened = []
    try:
        for path, access in paths:
            path_fd = os.open(path, os.O_PATH | os.O_DIRECTORY)
            opened.append(path_fd)
            rule = PathBeneathAttr(access, path_fd)
            if libc.syscall(add_rule, fd, _LANDLOCK_RULE_TYPE_PATH_BENEATH,
                            ctypes.byref(rule), 0) != 0:
                raise OSError(ctypes.get_errno(), f"cannot add Landlock rule for {path}")
        if libc.syscall(restrict_self, fd, 0) != 0:
            raise OSError(ctypes.get_errno(), "cannot restrict subprocess filesystem")
    finally:
        for path_fd in opened:
            os.close(path_fd)
        os.close(fd)


def set_workspace_root(path: str | os.PathLike[str] | None) -> None:
    """Set the tool workspace and clear previously granted read-only roots."""
    _configure_workspace_root(path)
    _read_only_roots.clear()
    _edited_files.clear()


def get_edited_files() -> list[str]:
    """Return sorted list of files edited by write_file/edit_file this session."""
    return sorted(_edited_files)


def save_edited_files_manifest(directory: str | os.PathLike[str] | None = None) -> str | None:
    """Write .worker-bee/edited-files.json listing all files edited this session.

    Returns the manifest path, or None if no files were edited.
    """
    if not _edited_files:
        return None
    target_dir = Path(directory) if directory else get_workspace_root()
    manifest_dir = target_dir / ".worker-bee"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / "edited-files.json"
    import json as _json
    manifest_path.write_text(_json.dumps(get_edited_files(), indent=2) + "\n")
    return str(manifest_path)


def set_read_only_paths(paths: str | os.PathLike[str] | list[str | os.PathLike[str]] | None) -> None:
    """Grant READ-ONLY access to directories outside the workspace.

    Each path must be an existing directory and must not lie inside the
    workspace (a directory inside the workspace is already fully accessible).
    Read tools (read_file, grep, glob) accept paths beneath these roots; write
    tools and run_command remain confined to the workspace.  Pass ``None`` or
    an empty list to clear all read-only paths.
    """
    if paths is None:
        paths = []
    elif isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    roots: list[Path] = []
    for entry in paths:
        root = Path(entry).expanduser()
        try:
            resolved = root.resolve()
        except OSError as exc:
            raise ValueError(f"read-only path cannot be resolved: {entry}") from exc
        if not resolved.is_dir():
            raise ValueError(f"read-only path is not a directory: {entry}")
        try:
            resolved.relative_to(get_workspace_root())
        except ValueError:
            pass  # fine — it is outside the workspace
        else:
            raise ValueError(
                f"read-only path is inside the workspace and does not need "
                f"to be listed: {entry}"
            )
        roots.append(resolved)
    _read_only_roots.clear()
    _read_only_roots.extend(roots)


def set_sandbox_read_paths(paths: str | os.PathLike[str] | list[str | os.PathLike[str]] | None) -> None:
    """Add extra read-only paths to the Landlock sandbox for subprocess execution.

    Unlike read-only roots (which grant read_file/grep/glob access), these paths
    are only added to the Landlock filesystem sandbox so that commands like
    ``pytest`` can load packages installed outside the workspace or sys.path.

    Also checks the ``WORKER_BEE_SANDBOX_READ`` environment variable for
    colon-separated paths to include.
    """
    if paths is None:
        paths = []
    elif isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    env_paths = os.environ.get("WORKER_BEE_SANDBOX_READ", "")
    if env_paths:
        paths = list(paths) + env_paths.split(":")
    roots: list[Path] = []
    for entry in paths:
        if not entry:
            continue
        root = Path(entry).expanduser()
        try:
            resolved = root.resolve()
        except OSError:
            continue
        if resolved.is_dir():
            roots.append(resolved)
    _sandbox_read_paths.clear()
    _sandbox_read_paths.extend(roots)


def _any_allowed_root(path: Path) -> Path | None:
    """Return the root (workspace or read-only) containing ``path``, if any."""
    for root in (get_workspace_root(), *_read_only_roots):
        try:
            path.relative_to(root)
        except ValueError:
            continue
        return root
    return None


def _workspace_path(path: str | os.PathLike[str], *, read_only_allowed: bool = True) -> Path:
    candidate = Path(path).expanduser()
    lexical = Path(os.path.abspath(candidate if candidate.is_absolute()
                                  else get_workspace_root() / candidate))
    resolved = lexical.resolve()
    if read_only_allowed:
        if _any_allowed_root(resolved) is None:
            raise ValueError(f"path is outside workspace: {path}")
        # Keep the lexical path so descriptor-based reads can pin each
        # component and reject a symlink swap after this validation.
        return lexical
    try:
        resolved.relative_to(get_workspace_root())
    except ValueError as exc:
        raise ValueError(f"path is outside workspace: {path}") from exc
    # Keep the lexical path for writes so the atomic writer can reject a
    # symlinked component instead of silently writing through its target.
    return lexical


def set_belief_db(db_path: str | None, brain_path: str | None = None) -> None:
    """Configure the belief store.

    db_path: the hive (read-only project beliefs)
    brain_path: local brain (read/write session beliefs)

    If only db_path is given and no brain_path, db_path is used as
    both the hive and the writable layer (backwards compatible).
    """
    global _belief_store
    if brain_path:
        _belief_store = BeliefStore(local_path=brain_path, hive_path=db_path)
    elif db_path:
        _belief_store = BeliefStore(local_path=db_path)
    else:
        _belief_store = BeliefStore()


def _execute_mcp_belief_tool(mcp, name: str, tool_input: dict) -> str:
    """Route a belief tool call through the MCP store."""
    try:
        if name == "show_belief":
            return mcp.show(tool_input["id"])
        elif name == "search_beliefs":
            return mcp.search(
                tool_input["query"],
                tool_input.get("limit", 20),
                tool_input.get("format", "full"),
            )
        elif name == "list_blockers":
            return mcp.list_beliefs(truth_value="IN")
        elif name == "add_belief":
            return mcp.propose_belief(
                tool_input["id"], tool_input["text"], tool_input.get("source", "")
            )
        elif name == "propose_retraction":
            return mcp.propose_retraction(
                tool_input["target_id"], tool_input.get("reason", "")
            )
        elif name == "propose_supersede":
            result = mcp.propose_retraction(
                tool_input["old_id"], tool_input.get("reason", "")
            )
            new_text = tool_input.get("new_text", "")
            if new_text:
                new_id = tool_input.get("new_id", f"{tool_input['old_id']}-v2")
                result += "\n" + mcp.propose_belief(new_id, new_text)
            return result
        return f"Unknown MCP belief tool: {name}"
    except Exception as e:
        err = str(e)
        if "Connection refused" in err or "ConnectError" in err:
            return (
                f"Error: MCP belief server is not reachable ({mcp.mcp_url}). "
                "The belief search/query tools are unavailable this session. "
                "Continue without belief tools — use other tools to complete the task."
            )
        return f"Error (MCP): {e}"


class ToolResult(str):
    """String-compatible tool output with explicit execution status.

    The string value remains the rendering sent to the model and preserves the
    existing public contract.  ``ok`` is the explicit success flag callers
    branch on (e.g. ``execute_tool`` returns ``ok=False`` for validation
    rejections and tool failures).  ``error`` is derived at this boundary only
    for legacy helpers that still render failures as ``Error: ...`` text.
    """

    def __new__(cls, text: str, *, ok: bool = True) -> "ToolResult":
        value = super().__new__(cls, text)
        value.ok = ok
        value.error = None if ok else text
        return value


def _as_tool_result(result: str, *, tool_name: str | None = None) -> ToolResult:
    if isinstance(result, ToolResult):
        return result

    # Helpers still return their established rendered strings, so classify the
    # finite set of failure renderings here rather than making callers parse
    # the output.  The name is needed for outcomes whose text is also valid
    # prose (for example a command's non-zero exit output).
    failed = (
        result.startswith(("Error", "ERROR"))
        or result.startswith("Invalid regex:")
        or result.startswith("Unknown tool:")
        or result.startswith("Unknown MCP belief tool:")
        or (tool_name in {
                "show_belief", "retract_belief", "supersede_belief",
                "propose_retraction", "propose_supersede",
            } and "not found" in result.lower())
        or (tool_name == "run_command" and "(exit code:" in result)
    )
    return ToolResult(result, ok=not failed)


def _execute_tool(name: str, tool_input: dict) -> str:
    """Execute a tool by name and return its legacy string rendering."""
    # Route belief tools through MCP when an MCP store is active
    from .mcp_beliefs import get_mcp_store
    mcp = get_mcp_store()
    if mcp and name in (
        "show_belief", "search_beliefs", "list_blockers",
        "add_belief", "propose_retraction", "propose_supersede",
    ):
        return _execute_mcp_belief_tool(mcp, name, tool_input)
    if name == "read_file":
        return _read_file(
            tool_input["path"],
            offset=tool_input.get("offset"),
            limit=tool_input.get("limit"),
        )
    elif name == "write_file":
        return _write_file(tool_input["path"], tool_input["content"])
    elif name == "edit_file":
        return _edit_file(tool_input["path"], tool_input["old_string"], tool_input["new_string"])
    elif name == "grep":
        return _grep(tool_input["pattern"], tool_input.get("path", "."))
    elif name == "glob":
        return _glob(tool_input["pattern"], tool_input.get("path", "."))
    elif name == "run_command":
        return _run_command(tool_input["command"])
    elif name == "show_belief":
        return _show_belief(tool_input["id"])
    elif name == "search_beliefs":
        return _search_beliefs(
            tool_input["query"],
            tool_input.get("limit", 20),
            tool_input.get("format", "full"),
        )
    elif name == "list_blockers":
        return _list_blockers()
    elif name == "add_belief":
        return _add_belief(tool_input["id"], tool_input["text"], tool_input.get("source", ""))
    elif name == "retract_belief":
        return _retract_belief(tool_input["id"], tool_input.get("reason", ""))
    elif name == "supersede_belief":
        return _supersede_belief(tool_input["id"], tool_input.get("text", ""), tool_input.get("new_id"))
    elif name == "propose_retraction":
        return _propose_retraction(
            tool_input["target_id"],
            reason=tool_input.get("reason", ""),
            basis=tool_input.get("basis", "prior-knowledge"),
            evidence=tool_input.get("evidence", ""),
            failure_mode=tool_input.get("failure_mode", ""),
        )
    elif name == "propose_supersede":
        return _propose_supersede(
            tool_input["old_id"],
            tool_input.get("new_text", ""),
            new_id=tool_input.get("new_id"),
            reason=tool_input.get("reason", ""),
            basis=tool_input.get("basis", "prior-knowledge"),
            evidence=tool_input.get("evidence", ""),
            failure_mode=tool_input.get("failure_mode", ""),
        )
    elif name == "list_hive_proposals":
        return _list_hive_proposals(
            status=tool_input.get("status", ""),
            target=tool_input.get("target"),
            proposer=tool_input.get("proposer"),
        )
    elif name == "list_notes":
        return _list_notes(limit=tool_input.get("limit", 50))
    elif name == "update_note":
        return _update_note(tool_input.get("name", ""), tool_input.get("note", ""))
    elif name == "delete_note":
        return _delete_note(tool_input.get("name", ""))
    else:
        return f"Unknown tool: {name}"


def _tool_schemas() -> dict[str, dict]:
    """Return the schemas used to validate inputs received from the model.

    Tool names are the registry's dispatch keys.  Do not silently choose one
    schema when two registries advertise the same key: that would make the
    validation contract depend on registry ordering.
    """
    schemas: dict[str, dict] = {}
    for tool in (*TOOLS, *CHAT_TOOLS, *BELIEF_TOOLS):
        name = tool["name"]
        if name in schemas:
            raise ValueError(f"duplicate tool name in registries: {name}")
        schemas[name] = tool["input_schema"]
    return schemas


def _validate_schema_value(value: object, schema: dict, field: str) -> str | None:
    """Validate the tool registry's supported JSON Schema subset.

    Supported keywords are ``type`` (string, integer, number, boolean, object,
    and array), ``required``, ``properties``, ``items``, ``enum``,
    ``minimum``, and ``maximum``.  This is deliberately a small, explicit
    subset matching the schemas currently advertised by the registries; it is
    not a general JSON Schema implementation.  Unknown object properties are
    permitted because the registry does not set ``additionalProperties`` to
    false.
    """
    expected = schema.get("type")
    type_checks = {
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
    }
    check = type_checks.get(expected)
    if check is not None and not check(value):
        return f"field '{field}' must be {expected}"
    if "enum" in schema and value not in schema["enum"]:
        return f"field '{field}' must be one of: {', '.join(map(str, schema['enum']))}"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            return f"field '{field}' must be at least {schema['minimum']}"
        if "maximum" in schema and value > schema["maximum"]:
            return f"field '{field}' must be at most {schema['maximum']}"
    if isinstance(value, dict):
        missing = [key for key in schema.get("required", []) if key not in value]
        if missing:
            return f"field '{field}' is missing required field(s): {', '.join(missing)}"
        for key, property_schema in schema.get("properties", {}).items():
            if key in value:
                error = _validate_schema_value(value[key], property_schema, f"{field}.{key}")
                if error:
                    return error
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            error = _validate_schema_value(item, schema["items"], f"{field}[{index}]")
            if error:
                return error
    return None


def validate_tool_input(name: str, tool_input: object,
                        schema: dict | None = None) -> str | None:
    """Return a concise validation error, or ``None`` for valid input.

    ``schema`` lets a caller validate against the exact schema it advertised
    to the provider for this session.  When it is ``None`` the registry schema
    for ``name`` is used, so an unadvertised tool name is not rejected here.
    """
    if schema is None:
        schema = _tool_schemas().get(name)
    if schema is None:
        return None
    if not isinstance(tool_input, dict):
        return "input must be an object"
    missing = [key for key in schema.get("required", []) if key not in tool_input]
    if missing:
        return "missing required field(s): " + ", ".join(missing)
    for key, value in tool_input.items():
        property_schema = schema.get("properties", {}).get(key)
        if property_schema is not None:
            error = _validate_schema_value(value, property_schema, key)
            if error:
                return error
    return None


def _validate_tool_input(name: str, tool_input: object) -> str | None:
    """Registry-schema validation helper (kept for existing callers)."""
    return validate_tool_input(name, tool_input)


def execute_tool(name: str, tool_input: object,
                 schema: dict | None = None) -> ToolResult:
    """Validate and execute a tool with an explicitly classified result.

    ``schema`` is the schema the caller advertised to the provider for this
    session.  When supplied it is the *only* schema applied, so an advertised
    schema that is broader than the registry's cannot be narrowed behind the
    caller's back.  When it is ``None`` the registry schema is used.
    """
    try:
        validation_error = validate_tool_input(name, tool_input, schema)
        if validation_error:
            logger.warning("tool input rejected: %s: %s", name, validation_error)
            return ToolResult(
                f"Invalid input for tool '{name}': {validation_error}", ok=False
            )
        logger.debug("tool call: %s", name)
        result = _as_tool_result(_execute_tool(name, tool_input), tool_name=name)
        if not result.ok:
            logger.warning("tool failed: %s: %s", name, result[:200])
        return result
    except Exception as exc:
        # Tool implementations and registry validation both run at an
        # untrusted model-input boundary.  Preserve the string result contract
        # even when a helper/backend raises an operational exception.
        logger.exception("tool raised: %s", name)
        return ToolResult(f"Error executing tool '{name}': {exc}", ok=False)


# ---------------------------------------------------------------------------
# Persistent notes
#
# A single NoteStore can be active at a time. It's set by the editor/chat
# layer via set_notes_file() before the loop begins. When None (persistence
# disabled), the tools fall back to returning a helpful message so the LLM
# knows the feature is off for this run.
# ---------------------------------------------------------------------------

_active_notes: NoteStore | None = None


def set_notes_file(path: str | None) -> None:
    """Configure the active notes store.

    path:
        - a string path (e.g. '.worker-bee/notes.jsonl') enables persistence
        - None disables persistence (in-memory notes only — tools still work,
          just don't survive the process)
    """
    global _active_notes
    _active_notes = NoteStore(path=path) if path else None


def get_notes_store() -> NoteStore | None:
    return _active_notes


def _write_note(note: str, name: str | None = None) -> str:
    if not note or not note.strip():
        return "Error: note text is empty"
    if _active_notes is None:
        return "Note stored in-memory only (no --notes path configured for this session). " \
               "It will not be visible to future sessions."
    try:
        result_name = _active_notes.add(note, name=name or None)
        total = len(_active_notes.list())
        return f"Note '{result_name}' saved. ({total} total) [persisted to {_active_notes.path}]"
    except Exception as e:
        return f"Error writing note: {e}"


def _list_notes(limit: int = 50) -> str:
    if _active_notes is None or not _active_notes.enabled:
        return "No persistent notes configured for this session."
    full = _active_notes.list()
    if not full:
        return "No notes yet."
    notes = full[-limit:] if limit > 0 else full
    lines = []
    for entry in notes:
        ts = entry.get("ts", "")
        name = entry.get("name", "?")
        lines.append(f"[{name}] {ts}  {entry['note']}")
    header = f"{len(full)} persistent note(s) in {_active_notes.path}:"
    return header + "\n" + "\n".join(lines)


def _update_note(name: str, note: str) -> str:
    if _active_notes is None or not _active_notes.enabled:
        return "Error: no persistent notes store configured for this session"
    if not note or not note.strip():
        return "Error: note text is empty"
    if not name:
        return "Error: note name is required"
    try:
        entry = _active_notes.update_by_name(name, note)
        return f"Updated note [{name}]: {entry['note'][:120]}"
    except KeyError as e:
        return f"Error: {e}"
    except Exception as e:
        return f"Error updating note: {e}"


def _delete_note(name: str) -> str:
    if _active_notes is None or not _active_notes.enabled:
        return "Error: no persistent notes store configured for this session"
    if not name:
        return "Error: note name is required"
    try:
        remaining = _active_notes.delete_by_name(name)
        return f"Deleted note '{name}'. ({remaining} remaining)"
    except KeyError as e:
        return f"Error: {e}"
    except Exception as e:
        return f"Error deleting note: {e}"


def _read_file(path, offset=None, limit=None):
    # ``limit=0`` used to fall back to the (former) default window; treat any
    # non-positive limit as caller error instead of silently meaning "no limit".
    if limit is not None and limit <= 0:
        return f"Error reading file: limit must be a positive integer (got {limit})"
    try:
        path = _workspace_path(path)
        with _open_file_for_read(path) as f:
            lines = f.readlines()
    except Exception as e:
        return f"Error reading file: {e}"

    total = len(lines)
    start = max(0, (offset or 1) - 1)
    # An explicit ``limit`` windows the read; otherwise the whole file is
    # returned, bounded only by the default safety cap so a very large file
    # cannot dump an unbounded amount of text into the agent loop.
    capped = limit is None
    max_lines = DEFAULT_MAX_READ_LINES if capped else limit

    selected = lines[start:start + max_lines]
    numbered = []
    for i, line in enumerate(selected, start + 1):
        numbered.append(f"{i}\t{line.rstrip()}")
    result = "\n".join(numbered)

    remaining = total - (start + len(selected))
    if remaining > 0:
        result += (
            f"\n\n... ({remaining} more lines. "
            f"Use offset={start + len(selected) + 1} to continue reading. "
            f"Total: {total} lines.)"
        )
        if capped:
            result += (
                f"\n(Default safety cap reached at {DEFAULT_MAX_READ_LINES} lines "
                f"per read. Pass an explicit limit to read more at once.)"
            )

    return result


def _open_parent_directory(path: Path, *, create: bool = True,
                           require_atomic_support: bool = True):
    """Open ``path``'s parent without symlinks, optionally creating it.

    The returned descriptor pins every parent component for the subsequent
    open/replace operation.  Resolving a path alone is not sufficient because
    an attacker can replace a checked directory with a symlink.  Creating
    missing components through the pinned descriptor also avoids the
    ``mkdir(parents=True)`` version of that race.
    """
    required = ("O_DIRECTORY", "O_NOFOLLOW")
    if not all(hasattr(os, name) for name in required):
        raise OSError(
            "safe atomic writes require O_DIRECTORY and O_NOFOLLOW support"
        )
    if os.open not in os.supports_dir_fd:
        raise OSError("safe descriptor-relative reads are not supported")
    if require_atomic_support:
        replacement_supported = (
            os.replace in os.supports_dir_fd
            or os.rename in os.supports_dir_fd
        )
        if not all(
            operation in os.supports_dir_fd
            for operation in (os.open, os.mkdir, os.stat, os.unlink, os.chmod)
        ) or not replacement_supported:
            raise OSError(
                "safe atomic writes require descriptor-relative filesystem operations"
            )
    absolute = path.absolute()
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(os.sep, flags)
    try:
        for component in absolute.parent.parts:
            if component in ("", os.sep):
                continue
            try:
                next_fd = os.open(component, flags, dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    raise
                # mkdirat operates relative to the already-pinned directory;
                # it cannot be redirected by a symlink inserted elsewhere.
                try:
                    os.mkdir(component, dir_fd=fd)
                except FileExistsError:
                    # Another writer may have created the component between
                    # openat and mkdirat.  Re-open it and let O_NOFOLLOW
                    # validate what won the race.
                    pass
                next_fd = os.open(component, flags, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        return fd, absolute.name
    except BaseException:
        os.close(fd)
        raise


def _open_file_for_read(path: Path, *, errors=None, root_fd=None,
                        root_path=None):
    """Open a file through pinned parent directories.

    ``root_fd`` anchors traversal to a directory descriptor acquired before
    authorization and walking, avoiding a second absolute lookup of a root
    that may have been replaced by another directory.
    """
    if root_fd is None:
        parent_fd, target = _open_parent_directory(
            path, create=False, require_atomic_support=False
        )
    else:
        if root_path is None:
            raise ValueError("root_path is required with root_fd")
        try:
            relative = Path(path).relative_to(root_path)
        except ValueError as exc:
            raise ValueError("path is outside anchored root") from exc
        if not relative.parts:
            raise IsADirectoryError(path)
        parent_fd = os.dup(root_fd)
        try:
            for component in relative.parts[:-1]:
                next_fd = os.open(
                    component,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=parent_fd,
                )
                os.close(parent_fd)
                parent_fd = next_fd
        except BaseException:
            os.close(parent_fd)
            raise
        target = relative.parts[-1]

    fd = None
    try:
        flags = os.O_RDONLY | os.O_NOFOLLOW
        fd = os.open(target, flags, dir_fd=parent_fd)
        fdopen_kwargs = {} if errors is None else {"errors": errors}
        return os.fdopen(fd, "r", **fdopen_kwargs)
    except BaseException:
        if fd is not None:
            os.close(fd)
        raise
    finally:
        os.close(parent_fd)


def _open_root_for_read(root: Path) -> int:
    """Pin an approved read root for descriptor-relative file opens."""
    required = ("O_DIRECTORY", "O_NOFOLLOW")
    if not all(hasattr(os, name) for name in required):
        raise OSError("safe descriptor-relative reads are not supported")
    if os.open not in os.supports_dir_fd:
        raise OSError("safe descriptor-relative reads are not supported")
    # Capture the validated root's identity before any descriptor acquisition.
    # Comparing against this snapshot detects replacement of the root pathname
    # during the subsequent pinned traversal; checking os.stat(root) after the
    # open would only validate whatever object replaced the original root.
    expected = os.stat(root, follow_symlinks=False)
    # Pin every ancestor before opening the root itself.  Opening the root by
    # absolute pathname would allow a replacement of an attacker-controlled
    # parent directory to redirect the initial anchor.
    parent_fd, name = _open_parent_directory(
        root, create=False, require_atomic_support=False
    )
    fd = None
    try:
        fd = os.open(
            name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
            dir_fd=parent_fd,
        )
        # Once acquired, the descriptor remains stable even if the pathname is
        # replaced later.
        pinned = os.fstat(fd)
        if (expected.st_dev, expected.st_ino) != (pinned.st_dev, pinned.st_ino):
            raise OSError("approved root changed during validation")
        return fd
    except BaseException:
        if fd is not None:
            os.close(fd)
        raise
    finally:
        os.close(parent_fd)


def _atomic_write_text(path, text: str) -> None:
    """Atomically write ``text`` while pinning the destination directory."""
    path = Path(path)
    parent_fd, target = _open_parent_directory(path)
    tmp_name = None
    fd = None
    try:
        if parent_fd is None:
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
            )
        else:
            # Create the temporary file in the already-open directory.  A
            # random exclusive name avoids following a concurrently-created
            # symlink, and replace() below uses the same directory descriptor.
            for _ in range(100):
                candidate = f".{target}.{secrets.token_hex(16)}.tmp"
                try:
                    fd = os.open(candidate, os.O_WRONLY | os.O_CREAT |
                                  os.O_EXCL | os.O_NOFOLLOW, 0o600,
                                  dir_fd=parent_fd)
                    tmp_name = candidate
                    break
                except FileExistsError:
                    continue
            if fd is None:
                raise FileExistsError("could not create a temporary file")

        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd = None
            f.write(text)
            f.flush()
            try:
                os.fsync(f.fileno())
            except (OSError, ValueError):
                pass
        try:
            if parent_fd is None:
                if path.exists():
                    os.chmod(tmp_name, path.stat().st_mode & 0o777)
            else:
                existing = os.stat(target, dir_fd=parent_fd, follow_symlinks=False)
                os.chmod(tmp_name, existing.st_mode & 0o777, dir_fd=parent_fd)
        except OSError:
            pass
        if parent_fd is None:
            os.replace(tmp_name, path)
        else:
            if os.replace in os.supports_dir_fd:
                os.replace(
                    tmp_name, target, src_dir_fd=parent_fd, dst_dir_fd=parent_fd
                )
            else:
                os.rename(
                    tmp_name, target, src_dir_fd=parent_fd, dst_dir_fd=parent_fd
                )
        tmp_name = None
    finally:
        if fd is not None:
            os.close(fd)
        if tmp_name is not None:
            try:
                if parent_fd is None:
                    os.unlink(tmp_name)
                else:
                    os.unlink(tmp_name, dir_fd=parent_fd)
            except OSError:
                pass
        if parent_fd is not None:
            os.close(parent_fd)


def _write_file(path, content):
    try:
        # Writes stay confined to the workspace; read-only roots are
        # read-only by design.
        path = _workspace_path(path, read_only_allowed=False)
        # _atomic_write_text creates missing parents through pinned directory
        # descriptors, avoiding a mkdir-then-use symlink replacement race.
        _atomic_write_text(path, content)
        _edited_files.add(str(path))
        return f"Successfully wrote to {path}"
    except Exception as e:
        return f"Error writing file: {e}"


def _edit_file(path, old_string, new_string):
    try:
        # Edits stay confined to the workspace; read-only roots are
        # read-only by design.
        path = _workspace_path(path, read_only_allowed=False)
        with _open_file_for_read(path) as f:
            content = f.read()

        count = content.count(old_string)
        if count == 0:
            return f"Error: old_string not found in {path}"
        if count > 1:
            return f"Error: old_string appears {count} times in {path} — must be unique"

        new_content = content.replace(old_string, new_string, 1)
        _atomic_write_text(path, new_content)
        _edited_files.add(str(path))
        return f"Successfully edited {path}"
    except Exception as e:
        return f"Error editing file: {e}"


# Hidden directories grep may still traverse.  Worker-bee keeps its own
# project state (persistent notes, logs) under .worker-bee/, so those
# artifacts must stay searchable even though dot-directories are pruned.
GREP_TRAVERSABLE_HIDDEN_DIRS = {".worker-bee"}


def _grep(pattern, path):
    try:
        regex = re.compile(pattern)
    except re.error as e:
        return f"Invalid regex: {e}"

    matches = []
    skip = {".git", ".venv", "node_modules", "__pycache__", "target"}
    # Acquire root descriptors before resolving the user path.  This makes the
    # descriptor the authorization anchor: a replacement between resolve() and
    # the later file opens cannot cause us to acquire a different root.
    root_fds = {}
    root_open_errors = {}
    try:
        for allowed_root in [get_workspace_root(), *_read_only_roots]:
            try:
                root_fds[allowed_root] = _open_root_for_read(allowed_root)
            except OSError as exc:
                root_open_errors[allowed_root] = exc

        try:
            path = _workspace_path(path)
        except ValueError as e:
            return f"Error: {e}"

        anchor_root = _any_allowed_root(path.resolve())
        if anchor_root is None:
            return "Error: path is outside workspace"
        if anchor_root not in root_fds:
            exc = root_open_errors.get(anchor_root, OSError("approved root unavailable"))
            return f"Error searching files: {exc}"

        for root, dirs, files in os.walk(path):
            # os.walk does not follow directory symlinks by default, but prune them
            # explicitly so this remains true if traversal options change later.
            dirs[:] = [
                d for d in dirs
                if d not in skip
                and (not d.startswith(".") or d in GREP_TRAVERSABLE_HIDDEN_DIRS)
                and not Path(root, d).is_symlink()
            ]
            for filename in files:
                filepath = Path(root, filename)
                try:
                    resolved = filepath.resolve()
                    file_root = _any_allowed_root(resolved)
                    if file_root is None or not resolved.is_file():
                        continue
                    if file_root not in root_fds:
                        root_fds[file_root] = _open_root_for_read(file_root)
                    with _open_file_for_read(
                        resolved, errors="ignore", root_fd=root_fds[file_root],
                        root_path=file_root,
                    ) as f:
                        for i, line in enumerate(f, 1):
                            if regex.search(line):
                                matches.append(f"{filepath}:{i}: {line.rstrip()}")
                except (OSError, IsADirectoryError, ValueError):
                    continue

    finally:
        for fd in root_fds.values():
            os.close(fd)

    if not matches:
        return "No matches found"
    return "\n".join(matches[:100])


def _glob(pattern, path):
    # Do not let glob's own path semantics bypass the workspace boundary:
    # os.path.join() discards its first argument for an absolute second
    # argument, and a pattern containing ``..`` can walk back above it.
    if not isinstance(pattern, str) or not pattern:
        return "Error: glob pattern must be a non-empty string"
    if os.path.isabs(pattern):
        return "Error: glob pattern must be relative to the workspace"
    if any(component == ".." for component in Path(pattern).parts):
        return "Error: glob pattern cannot contain '..'"

    try:
        path = _workspace_path(path)
    except ValueError as e:
        return f"Error: {e}"
    full_pattern = os.path.join(str(path), pattern)
    matches = glob_module.glob(full_pattern, recursive=True)
    skip = {".git", ".venv", "node_modules", "__pycache__", "target"}
    filtered = []
    for m in matches:
        parts = Path(m).parts
        if any(p in skip or (p.startswith(".") and p != ".") for p in parts):
            continue
        # glob follows directory symlinks and can return a symlink to a file
        # outside the workspace. Resolve every match before exposing it and
        # keep only files inside the workspace or a read-only root.
        try:
            resolved = Path(m).resolve()
            root = _any_allowed_root(resolved)
        except (OSError, ValueError):
            continue
        if root is None or not resolved.is_file():
            continue
        if root == get_workspace_root():
            filtered.append(os.path.relpath(m, path))
        else:
            # Outside the workspace: expose the absolute path so the bee can
            # pass it straight back to read_file.
            filtered.append(str(resolved))

    if not filtered:
        return "No files found"
    return "\n".join(sorted(filtered))


def _check_pytest_paths(pytest_args):
    """Keep pytest's file/config roots confined to the workspace.

    These options and positional paths are interpreted by the pytest process
    itself rather than the host shell.
    """
    path_options = {"--rootdir", "--confcutdir", "--basetemp"}
    for index, arg in enumerate(pytest_args):
        value = None
        if arg in path_options and index + 1 < len(pytest_args):
            value = pytest_args[index + 1]
        elif any(arg.startswith(option + "=") for option in path_options):
            value = arg.split("=", 1)[1]
        elif not arg.startswith("-"):
            value = arg
        if value is not None:
            try:
                _workspace_path(value, read_only_allowed=False)
            except ValueError as e:
                return f"Error: pytest path is outside workspace: {e}"
    return None


def _validate_special_command(argv):
    """Reject command-specific escape hatches not covered by path checks."""
    executable = Path(argv[0]).name
    args = argv[1:]

    if executable == "find":
        dangerous = {"-exec", "-execdir", "-ok", "-okdir"}
        if any(arg in dangerous or any(arg.startswith(option + ",") for option in dangerous)
               for arg in args):
            return "Error: find execution actions are not allowed"

    if executable == "git":
        # Permit the small set of repository operations needed by the worker
        # (including staging and committing its own changes).  Network,
        # checkout, config, and other operations that can alter or escape the
        # workspace remain rejected.
        # Skip global options that take a value argument (-C <path>, -c <key=val>)
        skip_next = False
        git_args = []
        for arg in args:
            if skip_next:
                skip_next = False
                continue
            if arg in ("-C", "-c"):
                skip_next = True
                continue
            git_args.append(arg)
        subcommand = next((arg for arg in git_args if not arg.startswith("-")), None)
        read_only = {"branch", "diff", "grep", "log", "ls-files", "rev-parse", "show", "status"}
        if subcommand == "add":
            add_args = [arg for arg in args[1:] if not arg.startswith("-")]
            if not add_args:
                return "Error: git add requires workspace paths"
            for value in add_args:
                try:
                    _workspace_path(value, read_only_allowed=False)
                except ValueError as e:
                    return f"Error: git path is outside workspace: {e}"
        elif subcommand == "commit":
            # Do not permit hooks/config overrides or commits without an
            # explicit message.  The commit itself is confined to this repo.
            forbidden = {"--amend", "--no-verify", "--gpg-sign", "--signoff", "--author"}
            if any(arg in forbidden or arg.startswith("--author=") for arg in args):
                return "Error: git commit option is not allowed"
            if "-m" not in args and not any(arg.startswith("--message=") for arg in args):
                return "Error: git commit requires an explicit message"
        elif subcommand not in read_only:
            return f"Error: git subcommand is not allowed: {subcommand or '(missing)'}"
        if any(arg in {"--upload-pack", "--receive-pack", "--exec-path", "--config-env"}
               or arg.startswith(("--upload-pack=", "--receive-pack=", "--exec-path=", "--config-env="))
               for arg in args):
            return "Error: git helper options are not allowed"

    if executable == "worker-bee":
        if not any(arg in ("--help", "-h", "--version") for arg in argv[1:]):
            return "Error: worker-bee is only allowed with --help or --version"

    if executable in ("pip", "pip3"):
        subcommand = next((arg for arg in args if not arg.startswith("-")), None)
        if subcommand not in ("list", "show"):
            return f"Error: pip is only allowed with list or show, not: {subcommand or '(missing)'}"

    if executable == "cargo":
        # Permit building, testing, and inspecting the workspace's Rust
        # packages.  Installing, linking, and toolchain operations that fetch
        # or execute arbitrary code remain rejected.
        subcommand = next((arg for arg in args if not arg.startswith("-") and not arg.startswith("+")), None)
        if subcommand in {"add", "bench", "install", "login", "publish", "remove", "vendor"}:
            return f"Error: cargo subcommand is not allowed: {subcommand}"
        if any(arg.startswith("+") for arg in args):
            return "Error: cargo toolchain overrides are not allowed"
        allowed = {"build", "check", "clippy", "doc", "fmt", "test"}
        if subcommand not in allowed:
            return f"Error: cargo subcommand is not allowed: {subcommand or '(missing)'}"

    if executable == "uv":
        # uv run/tool can execute an arbitrary program.  uv's environment
        # selectors and cache/output locations must not point outside the root.
        if args and args[0] == "run":
            # Permit the project's test runner, but do not turn uv into a
            # general arbitrary-program launcher.  pytest itself may execute
            # test code, so this is an intentional, narrowly scoped exception.
            if len(args) < 2 or args[1] != "pytest":
                return "Error: uv arbitrary program execution is not allowed"
            # Keep pytest's file/config roots confined as well.
            return _check_pytest_paths(args[2:])
        elif args and args[0] == "tool":
            return "Error: uv arbitrary program execution is not allowed"
        if any(arg == "--system" for arg in args):
            return "Error: uv system-wide writes are not allowed"
        forbidden = {"--python", "--python-preference", "--cache-dir"}
        if any(arg in forbidden or any(arg.startswith(option + "=") for option in forbidden)
               for arg in args):
            return "Error: uv interpreter/cache options are not allowed"
        for index, arg in enumerate(args):
            if arg in {"--target", "--prefix"}:
                if index + 1 >= len(args):
                    return f"Error: {arg} requires a workspace path"
                try:
                    _workspace_path(args[index + 1], read_only_allowed=False)
                except ValueError as e:
                    return f"Error: uv write target is outside workspace: {e}"
            elif arg.startswith(("--target=", "--prefix=")):
                try:
                    _workspace_path(arg.split("=", 1)[1], read_only_allowed=False)
                except ValueError as e:
                    return f"Error: uv write target is outside workspace: {e}"

    return None


def _run_command(command):
    try:
        argv = shlex.split(command)
    except ValueError as e:
        return f"Error: invalid command quoting: {e}"
    if not argv:
        return "Error: command is empty"
    if any(token in {";", "&&", "||", "|", ">", ">>", "<", "&"} for token in argv):
        return "Error: shell syntax is not supported"

    executable = Path(argv[0]).name
    if executable not in _ALLOWED_COMMANDS or argv[0] != executable:
        return f"Error: command not allowlisted: {argv[0]}"

    special_error = _validate_special_command(argv)
    if special_error:
        return special_error

    # Do not let command arguments turn a confined process into an escape hatch.
    # Validate directory options and the positional path arguments of commands
    # that can read or execute files.  Resolution also rejects symlinks leaving
    # the workspace.
    path_options = {"-C", "--directory", "--cwd", "--work-tree", "--git-dir", "--manifest-path"}
    path_args = set()
    if executable in {"cat", "find", "ls", "pytest", "ruff"}:
        path_args = {i for i, arg in enumerate(argv[1:], 1) if not arg.startswith("-")}
    elif executable == "grep":
        non_options = [i for i, arg in enumerate(argv[1:], 1) if not arg.startswith("-")]
        path_args = set(non_options[1:])  # first non-option is the pattern
    elif executable in {"python", "python3"}:
        if "-c" in argv or "-" in argv:
            return "Error: inline Python execution is not allowed"
        if "-m" in argv:
            # Permit the project's test runner as a module, but do not let
            # -m become a general arbitrary-module launcher.
            index = argv.index("-m")
            module = argv[index + 1] if index + 1 < len(argv) else None
            if module == "pytest":
                error = _check_pytest_paths(argv[index + 2:])
                if error:
                    return error
            elif module == "pip":
                pip_args = argv[index + 2:]
                pip_sub = next((a for a in pip_args if not a.startswith("-")), None)
                if pip_sub not in ("list", "show"):
                    return f"Error: python -m pip is only allowed with list or show, not: {pip_sub or '(missing)'}"
            elif module in ("py_compile", "compileall", "ruff"):
                path_args = {i for i in range(index + 2, len(argv)) if not argv[i].startswith("-")}
            else:
                return "Error: python -m arbitrary module execution is not allowed"
        else:
            path_args = {i for i, arg in enumerate(argv[1:], 1) if not arg.startswith("-")}

    for index, arg in enumerate(argv[1:], 1):
        value = None
        if arg.startswith(("/", "../", "./", "~")):
            value = arg
        elif arg in path_options and index + 1 < len(argv):
            value = argv[index + 1]
        elif any(arg.startswith(option + "=") for option in path_options):
            value = arg.split("=", 1)[1]
        elif index in path_args:
            value = arg
        if value is not None:
            try:
                _workspace_path(value, read_only_allowed=False)
            except ValueError as e:
                return f"Error: command path is outside workspace: {e}"

    try:
        # Capture the configured root once: workspace changes in another thread
        # must not make cwd and the child sandbox refer to different trees.
        workspace_root = get_workspace_root()
        # A command can be installed in a virtualenv or another non-system PATH
        # entry.  Landlock must allow the executable and Python's import roots to
        # be read, otherwise an approved command cannot even start.
        read_paths = {Path(sys.executable).parent}
        executable_path = shutil.which(argv[0])
        if executable_path:
            read_paths.add(Path(executable_path).resolve().parent)
        read_paths.update(Path(entry).resolve() for entry in sys.path if entry)
        read_paths.update(_sandbox_read_paths)
        env_sandbox = os.environ.get("WORKER_BEE_SANDBOX_READ", "")
        for p in env_sandbox.split(":"):
            if p:
                try:
                    resolved = Path(p).resolve()
                    if resolved.is_dir():
                        read_paths.add(resolved)
                except OSError:
                    pass
        result = subprocess.run(
            argv, cwd=workspace_root, shell=False,
            preexec_fn=lambda: _landlock_preexec(
                workspace_root, tuple(read_paths)
            ),
            capture_output=True, text=True, timeout=30,
        )
        output = result.stdout
        if result.stderr:
            output += "\n" + result.stderr
        if result.returncode != 0:
            output += f"\n(exit code: {result.returncode})"
        return output or "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: command timed out after 30 seconds"
    except Exception as e:
        if isinstance(e, OSError) and "Landlock" in str(e):
            return f"Error running command: filesystem sandbox unavailable: {e}"
        return f"Error running command: {e}"


def _show_belief(belief_id):
    if not _belief_store.has_any:
        return "Error: no belief database configured for this session"
    try:
        from reasons.api import show_node
        for db_path in _belief_store.db_paths:
            try:
                node = show_node(belief_id, db_path=db_path)
                break
            except (KeyError, Exception):
                continue
        else:
            return f"Belief '{belief_id}' not found"
        lines = [
            f"ID: {node['id']}",
            f"Text: {node['text']}",
            f"Truth value: {node['truth_value']}",
            f"Source: {node.get('source', '')}",
        ]
        if node.get("verified_at"):
            lines.append(f"Verified at: {node['verified_at']}")
        if node.get("reviewed_at"):
            lines.append(f"Reviewed at: {node['reviewed_at']}")
        meta = node.get("metadata") or {}
        if meta.get("verify_result"):
            vr = meta["verify_result"]
            lines.append(f"Verify result: verified={vr.get('verified')}, confidence={vr.get('confidence')}")
            if vr.get("evidence"):
                lines.append(f"Evidence: {vr['evidence']}")
        if node.get("justifications"):
            lines.append("Justifications:")
            for j in node["justifications"]:
                ant = ", ".join(j.get("antecedents", []))
                out = ", ".join(j.get("outlist", []))
                parts = []
                if ant:
                    parts.append(f"antecedents=[{ant}]")
                if out:
                    parts.append(f"outlist=[{out}]")
                lines.append(f"  {j.get('type', '?')}: {', '.join(parts)}")
        if node.get("dependents"):
            lines.append(f"Dependents: {', '.join(node['dependents'])}")
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"


def _search_beliefs(query, limit=20, format="full"):
    if not _belief_store.has_any:
        return "Error: no belief database configured for this session"
    try:
        from reasons.api import search
        seen_ids = set()
        all_results = []
        for db_path in _belief_store.db_paths:
            raw = search(query, db_path=db_path, format="json", depth=0)
            if isinstance(raw, str):
                import json as _json
                try:
                    items = _json.loads(raw)
                except (ValueError, TypeError):
                    continue
            else:
                items = raw
            if not isinstance(items, list):
                continue
            for item in items:
                nid = item.get("id", "")
                if nid not in seen_ids:
                    seen_ids.add(nid)
                    all_results.append(item)
        all_results.sort(key=lambda r: (r.get("truth_value") != "IN", r.get("id", "")))
        all_results = all_results[:limit]
        if not all_results:
            return f"No beliefs matching '{query}'"
        lines = []
        for r in all_results:
            if format == "names-only":
                lines.append(f"[{r.get('truth_value', '?')}] {r['id']}")
            else:
                lines.append(f"[{r.get('truth_value', '?')}] {r['id']}: {r.get('text', '')[:120]}")
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"


def _list_blockers():
    if not _belief_store.has_any:
        return "Error: no belief database configured for this session"
    try:
        from reasons.api import list_gated
        all_blockers = {}
        total_blocker_count = 0
        total_gated_count = 0
        for db_path in _belief_store.db_paths:
            result = list_gated(db_path=db_path)
            blockers = result.get("blockers", {})
            for bid, info in blockers.items():
                if bid not in all_blockers:
                    all_blockers[bid] = info
            total_blocker_count += result.get("blocker_count", 0)
            total_gated_count += result.get("gated_count", 0)
        if not all_blockers:
            return "No gated beliefs found."
        lines = [f"{total_blocker_count} blocker(s) gating {total_gated_count} belief(s):", ""]
        for bid, info in all_blockers.items():
            lines.append(f"[{bid}] {info['text'][:120]}")
            for g in info["gated"]:
                lines.append(f"  blocks: {g['id']}: {g['text'][:100]}")
            lines.append("")
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"


def _add_belief(belief_id, text, source=""):
    if not _belief_store.has_any:
        return "Error: no belief database configured for this session"
    if not _belief_store.local_path:
        return "Error: no writable belief database configured"
    if _belief_store.id_exists_in_hive(belief_id):
        return f"Error: belief '{belief_id}' already exists in hive. Use a different ID."
    if _belief_store.id_exists_in_local(belief_id):
        return f"Error: belief '{belief_id}' already exists in local database."
    try:
        from reasons.api import add_node
        add_node(belief_id, text, source=source, db_path=_belief_store.local_path)
        return f"Added belief '{belief_id}' [IN]"
    except Exception as e:
        return f"Error adding belief: {e}"


def _local_or_hive_status(belief_id: str) -> str:
    """Return 'local', 'hive', or 'none' for a belief id across the layers."""
    if _belief_store.id_exists_in_local(belief_id):
        return "local"
    if _belief_store.id_exists_in_hive(belief_id):
        return "hive"
    return "none"


def _retract_belief(belief_id: str, reason: str = "") -> str:
    if not _belief_store.has_any:
        return "Error: no belief database configured for this session"
    if not _belief_store.local_path:
        return "Error: no writable belief database configured"
    status = _local_or_hive_status(belief_id)
    if status == "none":
        return f"Error: belief '{belief_id}' not found"
    if status == "hive":
        return (
            f"Error: belief '{belief_id}' exists only in the read-only hive. "
            "Retracting it directly is not permitted; use the propose_retraction "
            "tool to propose it to the hive for a human to accept."
        )
    try:
        from reasons.api import retract_node
        result = retract_node(belief_id, reason=reason, db_path=_belief_store.local_path)
    except Exception as e:
        return f"Error retracting belief: {e}"
    lines = [f"Retracted belief '{belief_id}' [OUT]"]
    if reason:
        lines.append(f"Reason: {reason}")
    went_out = [n for n in result.get("went_out", []) if n != belief_id]
    if went_out:
        lines.append(f"Cascaded OUT: {', '.join(went_out)}")
    went_in = result.get("went_in", [])
    if went_in:
        lines.append(f"Restored IN: {', '.join(went_in)}")
    return "\n".join(lines)


def _supersede_belief(belief_id: str, text: str, new_id: str | None = None) -> str:
    if not _belief_store.has_any:
        return "Error: no belief database configured for this session"
    if not _belief_store.local_path:
        return "Error: no writable belief database configured"
    status = _local_or_hive_status(belief_id)
    if status == "none":
        return f"Error: belief '{belief_id}' not found"
    if status == "hive":
        return (
            f"Error: belief '{belief_id}' exists only in the read-only hive. "
            "Superseding it directly is not permitted; use the propose_supersede "
            "tool to propose a replacement to the hive for a human to accept."
        )
    if not text or not text.strip():
        return "Error: replacement text is empty"

    # Resolve a collision-free id for the successor, checking both layers so a
    # new belief never shadows or duplicates a hive id (same rule as add_belief).
    if new_id:
        target = new_id
    else:
        target = f"{belief_id}-v2"
        suffix = 3
        while _local_or_hive_status(target) != "none":
            target = f"{belief_id}-v{suffix}"
            suffix += 1
    if _local_or_hive_status(target) != "none":
        return f"Error: target belief '{target}' already exists. Choose a different new_id."

    try:
        from reasons.api import supersede_with_text
        result = supersede_with_text(
            belief_id, text, new_id=target, db_path=_belief_store.local_path
        )
    except Exception as e:
        return f"Error superseding belief: {e}"
    resolved_new_id = result.get("new_id", target)
    lines = [f"Superseded belief '{belief_id}' → new belief '{resolved_new_id}' [IN]"]
    changed = [n for n in result.get("changed", []) if n != belief_id]
    if changed:
        lines.append(f"Also affected: {', '.join(changed)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Hive proposals (read-only hive → propose, human accepts)
#
# These tools implement the worker-bee surface of docs/hive-proposals.md §8:
# instead of writing the shared hive directly (refused by retract_belief /
# supersede_belief), the bee *proposes* a change and a human (or policy)
# accepts it. Proposals never change any truth value.
# ---------------------------------------------------------------------------

_PROPOSER = "worker-bee"


def _hive_proposal_path() -> str | None:
    """Resolve the database path hive proposals target, or None if there is
    no belief database configured at all."""
    if not _belief_store.has_any:
        return None
    return _belief_store.hive_proposal_path


def _format_proposal_impact(impact: dict) -> list[str]:
    """Render a what_if_* impact diff as human-readable lines."""
    lines: list[str] = []
    total = impact.get("total_affected", 0)
    lines.append(f"Impact: {total} belief(s) would be affected")
    retracted = impact.get("retracted") or []
    if retracted:
        ids = ", ".join(n.get("id", "?") for n in retracted)
        lines.append(f"Would go OUT: {ids}")
    restored = impact.get("restored") or []
    if restored:
        ids = ", ".join(n.get("id", "?") for n in restored)
        lines.append(f"Would be restored IN: {ids}")
    return lines


def _propose_retraction(
    target_id: str,
    reason: str = "",
    basis: str = "prior-knowledge",
    evidence: str = "",
    failure_mode: str = "",
) -> str:
    path = _hive_proposal_path()
    if not path:
        return "Error: no belief database configured for this session"
    try:
        from reasons.api import propose_retraction
        result = propose_retraction(
            target_id,
            reason=reason,
            failure_mode=failure_mode,
            basis=basis,
            evidence=evidence,
            proposer=_PROPOSER,
            db_path=path,
        )
    except Exception as e:
        return f"Error proposing retraction: {e}"
    lines = [
        f"Proposed retraction of '{target_id}' — pending (no truth values changed). "
        f"A human must accept it (e.g. `reasons accept {result['proposal_id']}`)."
    ]
    if reason:
        lines.append(f"Reason: {reason}")
    if failure_mode:
        lines.append(f"Failure mode: {failure_mode}")
    lines.append(f"Basis: {basis}")
    lines.extend(_format_proposal_impact(result.get("impact", {})))
    staled = result.get("staled") or []
    if staled:
        lines.append(f"Superseded older pending proposal(s): {', '.join(staled)}")
    lines.append(f"Proposal id: {result['proposal_id']}")
    return "\n".join(lines)


def _propose_supersede(
    old_id: str,
    new_text: str,
    new_id: str | None = None,
    reason: str = "",
    basis: str = "prior-knowledge",
    evidence: str = "",
    failure_mode: str = "",
) -> str:
    if not new_text or not new_text.strip():
        return "Error: replacement text is empty"
    path = _hive_proposal_path()
    if not path:
        return "Error: no belief database configured for this session"
    try:
        from reasons.api import propose_supersession
        result = propose_supersession(
            old_id,
            new_text,
            new_id=new_id or None,
            reason=reason,
            failure_mode=failure_mode,
            basis=basis,
            evidence=evidence,
            proposer=_PROPOSER,
            db_path=path,
        )
    except Exception as e:
        return f"Error proposing supersession: {e}"
    lines = [
        f"Proposed supersession of '{old_id}' → '{result.get('new_id')}' — pending "
        "(no truth values changed). A human must accept it "
        f"(e.g. `reasons accept {result['proposal_id']}`)."
    ]
    if reason:
        lines.append(f"Reason: {reason}")
    if failure_mode:
        lines.append(f"Failure mode: {failure_mode}")
    lines.append(f"Basis: {basis}")
    lines.extend(_format_proposal_impact(result.get("impact", {})))
    staled = result.get("staled") or []
    if staled:
        lines.append(f"Superseded older pending proposal(s): {', '.join(staled)}")
    lines.append(f"Proposal id: {result['proposal_id']}")
    return "\n".join(lines)


def _list_hive_proposals(
    status: str = "",
    target: str | None = None,
    proposer: str | None = None,
) -> str:
    path = _hive_proposal_path()
    if not path:
        return "Error: no belief database configured for this session"
    try:
        from reasons.api import list_proposals
        result = list_proposals(
            status=status or None,
            target_id=target or None,
            proposer=proposer or None,
            db_path=path,
        )
    except Exception as e:
        return f"Error listing proposals: {e}"
    proposals = result.get("proposals", [])
    if not proposals:
        scope = f" (status={status})" if status else ""
        return f"No hive proposals found{scope}."
    filters = []
    if status:
        filters.append(f"status={status}")
    if target:
        filters.append(f"target={target}")
    if proposer:
        filters.append(f"proposer={proposer}")
    header = f"{result.get('count', len(proposals))} hive proposal(s)"
    if filters:
        header += f" [{', '.join(filters)}]"
    header += ":"
    lines = [header]
    for p in proposals:
        entry = (
            f"{p['id']}  {p['action']}: {p['target_id']}"
        )
        if p.get("new_id"):
            entry += f" → {p['new_id']}"
        entry += f"  [{p['status']}]"
        if p.get("proposer"):
            entry += f"  proposer={p['proposer']}"
        if p.get("basis"):
            entry += f"  basis={p['basis']}"
        entry += f"  impact={p.get('impact', {}).get('total_affected', 0)}"
        if p.get("created_at"):
            entry += f"  created={p['created_at']}"
        lines.append(entry)
    lines.append("Accept/reject via `reasons accept <id>` / `reasons reject <id>` (CLI), "
                 "or ask a human to decide.")
    return "\n".join(lines)
