"""Tests for the explicit `.worker-bee/notes.jsonl` record schema.

The notes file is the durable half of persistent memory, so its record shape is
described by ``NOTE_RECORD_SCHEMA`` and enforced by ``validate_note_record``:
every record the store exposes or writes is one ``validate_note_record``
produced, so it is always schema-valid.  Records that cannot be interpreted at
all are skipped on load (and dropped on the next flush); a name that only
breaks the slug pattern is repaired rather than skipped, because the name is
the note's identity.

The parity tests below check ``NOTE_RECORD_SCHEMA`` against the real
``jsonschema`` implementation (a declared test dependency), so the declarative
schema cannot drift away from the validator that actually runs.

The persistence path is stubbed with an in-memory writer because the sandboxed
test environment denies the descriptor-relative opens used by the real atomic
write; every other piece of ``NoteStore`` is exercised unchanged.
"""

import json
from datetime import datetime, timezone

import jsonschema
import pytest

from worker_bee import tools


@pytest.fixture
def notes_path(tmp_path):
    return tmp_path / "notes.jsonl"


@pytest.fixture
def written(monkeypatch):
    """Capture flushed note files instead of touching the real filesystem."""
    captured = {}

    def fake_write(path, text):
        captured[str(path)] = text

    monkeypatch.setattr(tools, "_atomic_write_text", fake_write)
    return captured


def _write_lines(path, *records):
    path.write_text(
        "".join(
            record if isinstance(record, str) else json.dumps(record) + "\n"
            for record in records
        )
    )


def _schema_accepts(record) -> bool:
    """True when ``record`` validates against the declarative schema."""
    try:
        jsonschema.validate(record, tools.NOTE_RECORD_SCHEMA)
    except jsonschema.ValidationError:
        return False
    return True


# ---------------------------------------------------------------------------
# Schema description
# ---------------------------------------------------------------------------


def test_schema_is_declared_and_versioned():
    schema = tools.NOTE_RECORD_SCHEMA
    assert schema["type"] == "object"
    assert schema["required"] == ["note"]
    assert set(schema["properties"]) == {"schema_version", "ts", "name", "note"}
    assert tools.NOTE_SCHEMA_VERSION >= 1
    assert schema["properties"]["schema_version"]["maximum"] == tools.NOTE_SCHEMA_VERSION
    # Extra fields are preserved rather than rejected.
    assert schema["additionalProperties"] is True


def test_the_schema_and_the_validator_share_the_timestamp_pattern():
    """One source of truth for the timestamp shape.

    The validator compiles the *same* pattern the schema publishes, so the two
    cannot drift apart the way they would if each carried its own copy.
    """
    pattern = tools.NOTE_RECORD_SCHEMA["properties"]["ts"]["pattern"]
    assert tools._NOTE_TS_RE.pattern == pattern


def test_every_accepted_record_satisfies_the_declared_schema():
    """The declarative schema is a necessary condition, not just documentation.

    Anything ``validate_note_record`` accepts must also validate against
    ``NOTE_RECORD_SCHEMA`` using a real JSON Schema implementation.  The
    writer's own timestamp format is covered separately below.
    """
    accepted_inputs = [
        {"note": "plain"},
        {"note": "with meta", "name": "with-meta",
         "ts": "2026-01-02T03:04:05+00:00", "schema_version": 1},
        {"note": "legacy", "name": "Legacy Plan"},
        {"note": "extra fields", "name": "extra", "custom": {"a": 1}},
        # Names/notes at the edge of what the validator repairs or accepts.
        {"note": "  padded note  ", "name": "  padded-name  "},
        {"note": "unicode ✓", "name": "unicode"},
        {"note": "2026-01-02T03:04:05", "ts": ""},
        {"note": "schema version 1", "schema_version": 1, "name": "sv1"},
    ]
    # The store always writes a timestamp from the writer's own format, which
    # must be schema-valid too.
    accepted_inputs.append(
        {
            "note": "written",
            "name": "written",
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )
    for raw in accepted_inputs:
        normalized = tools.validate_note_record(raw)
        jsonschema.validate(normalized, tools.NOTE_RECORD_SCHEMA)
        # Normalization is idempotent, so a re-read of what was written keeps
        # validating (the store round-trips through `validate_note_record`).
        assert tools.validate_note_record(normalized) == normalized


def test_declared_schema_rejects_shapes_the_validator_rejects():
    for raw in (
        {"name": "missing-note"},
        {"note": ""},
        {"note": 7},
        {"note": "x", "schema_version": 0},
        {"note": "x", "schema_version": "1"},
        {"note": "x", "ts": "whenever"},
    ):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(raw, tools.NOTE_RECORD_SCHEMA)
        with pytest.raises(tools.NoteSchemaError):
            tools.validate_note_record(raw)


@pytest.mark.parametrize(
    "ts",
    [
        "",
        "2026-01-02T03:04:05+00:00",
        "2026-01-02T03:04:05",
        "2026-01-02T03:04:05Z",
        "2026-01-02T03:04:05.123456+00:00",
    ],
)
def test_timestamps_accepted_by_the_validator_are_schema_valid(ts):
    """One half of the contract: the validator never accepts what the schema
    would reject."""
    record = {"note": "x", "name": "x", "ts": ts}
    jsonschema.validate(record, tools.NOTE_RECORD_SCHEMA)
    assert tools.validate_note_record(record)["ts"] == ts


@pytest.mark.parametrize(
    "ts,shape_ok",
    [
        # Rejected by the shape pattern as well as the calendar parse.
        ("yesterday", False),
        ("2026-01-02", False),               # date-only: schema pins the time too
        ("2026-01-02 03:04:05", False),      # space separator
        (" 2026-01-02T03:04:05", False),     # untrimmed
        ("2026-01-02T03:04:05+00:00 ", False),  # trailing space
        # `$` in Python's `re` (which `jsonschema` uses) matches before a
        # trailing newline, so the pattern tolerates it while the validator's
        # `fullmatch` does not; the validator is the stricter side again.
        ("2026-01-02T03:04:05\n", True),
        # Well-shaped but impossible, so only the calendar parse catches them.
        ("2026-99-99T99:99:99", True),
        ("2026-01-02T03:04:05+99:99", True),
    ],
)
def test_rejected_timestamps_are_still_never_written(ts, shape_ok):
    """The one-way contract: the validator is the stricter of the two.

    A rejected timestamp may pass the schema's shape pattern (the schema is
    descriptive there), but nothing the validator accepts is ever
    schema-invalid, so a written note record is always schema-valid.
    """
    record = {"note": "x", "name": "x", "ts": ts}
    assert _schema_accepts(record) is shape_ok
    with pytest.raises(tools.NoteSchemaError):
        tools.validate_note_record(record)


def test_the_schema_pattern_only_pins_the_shape_of_a_timestamp():
    """Documents why the schema is descriptive for timestamps.

    An impossible-but-well-shaped timestamp satisfies the pattern; the
    validator still refuses it, so the schema is not a sufficient condition.
    """
    shape_only = {"note": "x", "name": "x", "ts": "2026-99-99T99:99:99"}
    assert _schema_accepts(shape_only)
    with pytest.raises(tools.NoteSchemaError):
        tools.validate_note_record(shape_only)


def test_non_canonical_name_is_repaired_rather_than_rejected():
    """A name that only breaks the slug pattern is repaired, not discarded.

    Note identity is the name, so dropping the record (or renaming it from the
    note text) would lose an existing note.  The schema still rejects the raw
    shape; the validator produces a shape the schema accepts.
    """
    raw = {"note": "x", "name": "has space"}
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(raw, tools.NOTE_RECORD_SCHEMA)

    repaired = tools.validate_note_record(raw)
    assert repaired["name"] == "has-space"
    jsonschema.validate(repaired, tools.NOTE_RECORD_SCHEMA)


# ---------------------------------------------------------------------------
# validate_note_record
# ---------------------------------------------------------------------------


def test_valid_record_is_normalized_with_schema_version():
    entry = tools.validate_note_record(
        {
            "ts": "2026-01-02T03:04:05+00:00",
            "note": "keep this",
            "name": "keep-this",
        }
    )
    assert entry["schema_version"] == tools.NOTE_SCHEMA_VERSION
    assert entry["name"] == "keep-this"
    assert entry["note"] == "keep this"
    assert entry["ts"] == "2026-01-02T03:04:05+00:00"


def test_missing_name_is_derived_from_note_text():
    entry = tools.validate_note_record({"note": "Plan For Refactoring"})
    assert entry["name"] == "plan-for-refactoring"
    assert entry["ts"] == ""


def test_non_canonical_name_keeps_its_identity():
    entry = tools.validate_note_record({"note": "text", "name": "Plan 1"})
    assert entry["name"] == "Plan-1"


@pytest.mark.parametrize(
    "record",
    [
        "not an object",
        ["note"],
        42,
        {},
        {"note": ""},
        {"note": "   "},
        {"note": 7},
        {"note": "ok", "ts": 1234},
        {"note": "ok", "ts": "yesterday"},
        {"note": "ok", "schema_version": "1"},
        {"note": "ok", "schema_version": True},
        {"note": "ok", "schema_version": 0},
        {"note": "ok", "schema_version": tools.NOTE_SCHEMA_VERSION + 1},
    ],
)
def test_invalid_records_are_rejected(record):
    with pytest.raises(tools.NoteSchemaError):
        tools.validate_note_record(record)


def test_schema_error_message_names_the_offending_line():
    with pytest.raises(tools.NoteSchemaError, match="line 7"):
        tools.validate_note_record({}, line_no=7)


# ---------------------------------------------------------------------------
# Reading a notes file
# ---------------------------------------------------------------------------


def test_load_accepts_valid_records(notes_path):
    _write_lines(
        notes_path,
        {"schema_version": 1, "ts": "2026-01-02T03:04:05+00:00",
         "note": "first", "name": "first"},
        {"note": "second", "name": "second"},
    )
    store = tools.NoteStore(path=str(notes_path))
    assert [e["name"] for e in store.list()] == ["first", "second"]
    assert all(e["schema_version"] == 1 for e in store.list())


def test_load_skips_records_that_violate_the_schema(notes_path):
    _write_lines(
        notes_path,
        {"note": "good one", "name": "good-one"},
        {"name": "no-note-field"},
        {"note": "bad timestamp", "ts": "whenever", "name": "bad-ts"},
        {"note": "future schema", "schema_version": 99, "name": "future"},
        {"note": "good two", "name": "good-two"},
        "this is not json",
    )
    store = tools.NoteStore(path=str(notes_path))
    assert [e["name"] for e in store.list()] == ["good-one", "good-two"]


def test_skipped_lines_are_dropped_on_the_next_flush(notes_path, written):
    """A line that failed validation is not silently carried forward."""
    _write_lines(
        notes_path,
        {"note": "good", "name": "good"},
        {"note": "future schema", "schema_version": 99, "name": "future"},
    )
    store = tools.NoteStore(path=str(notes_path))
    store.add("later", name="later")

    written_records = [
        json.loads(line) for line in written[str(notes_path)].splitlines()
    ]
    assert [r["name"] for r in written_records] == ["good", "later"]


def test_load_keeps_duplicate_names_distinct(notes_path):
    _write_lines(
        notes_path,
        {"note": "one", "name": "dup"},
        {"note": "two", "name": "dup"},
    )
    store = tools.NoteStore(path=str(notes_path))
    assert [e["name"] for e in store.list()] == ["dup", "dup-2"]
    assert [e["note"] for e in store.list()] == ["one", "two"]


# ---------------------------------------------------------------------------
# Writing notes
# ---------------------------------------------------------------------------


def test_add_writes_a_schema_valid_record(notes_path, written):
    store = tools.NoteStore(path=str(notes_path))
    assert store.add("first note", name="first-note") == "first-note"

    payload = written[str(notes_path)]
    record = json.loads(payload.splitlines()[0])
    assert record == tools.validate_note_record(record)
    assert record["schema_version"] == tools.NOTE_SCHEMA_VERSION
    assert record["name"] == "first-note"
    assert record["note"] == "first note"
    assert record["ts"]


def test_add_rejects_a_name_that_normalizes_onto_an_existing_note(
    notes_path, written
):
    store = tools.NoteStore(path=str(notes_path))
    store.add("original", name="taken")
    with pytest.raises(ValueError, match="already exists"):
        store.add("collision", name="taken ")


def test_flush_never_writes_an_invalid_record(notes_path, written):
    store = tools.NoteStore(path=str(notes_path))
    store.add("good", name="good")
    store._notes.append({"name": "broken", "note": ""})

    with pytest.raises(tools.NoteSchemaError):
        store._flush()

    # The only bytes that reached the writer are the valid snapshot.
    assert json.loads(written[str(notes_path)].splitlines()[0])["name"] == "good"


def test_update_stamps_the_current_schema_version(notes_path, written):
    _write_lines(notes_path, {"note": "legacy", "name": "legacy"})
    store = tools.NoteStore(path=str(notes_path))
    entry = store.update_by_name("legacy", "refreshed")
    assert entry["schema_version"] == tools.NOTE_SCHEMA_VERSION
    assert json.loads(written[str(notes_path)].splitlines()[0])["note"] == "refreshed"


# ---------------------------------------------------------------------------
# Validation failures leave memory and disk consistent
# ---------------------------------------------------------------------------


def _fail_writes(monkeypatch):
    def boom(_path, _text):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(tools, "_atomic_write_text", boom)


def test_add_rolls_back_when_flush_fails(notes_path, written, monkeypatch):
    store = tools.NoteStore(path=str(notes_path))
    store.add("seed", name="seed")
    before_notes = [dict(e) for e in store._notes]
    before_disk = written[str(notes_path)]

    _fail_writes(monkeypatch)
    with pytest.raises(OSError):
        store.add("fail", name="fail")

    assert [dict(e) for e in store._notes] == before_notes
    assert written[str(notes_path)] == before_disk


def test_update_and_delete_roll_back_when_flush_fails(
    notes_path, written, monkeypatch
):
    store = tools.NoteStore(path=str(notes_path))
    store.add("original", name="orig")
    store.add("second", name="second")

    _fail_writes(monkeypatch)
    with pytest.raises(OSError):
        store.update_by_name("orig", "mutated")
    assert store.get_by_name("orig")["note"] == "original"

    with pytest.raises(OSError):
        store.delete_by_name("orig")
    assert [e["name"] for e in store.list()] == ["orig", "second"]

