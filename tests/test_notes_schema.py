"""Tests for the explicit `.worker-bee/notes.jsonl` record schema.

The notes file is the durable half of persistent memory, so its record shape is
described by ``NOTE_RECORD_SCHEMA`` and enforced by ``validate_note_record``:
a record that does not fit the schema is never exposed as a note, and a record
the store cannot represent is never written out.

The persistence path is stubbed with an in-memory writer because the sandboxed
test environment denies the descriptor-relative opens used by the real atomic
write; every other piece of ``NoteStore`` is exercised unchanged.
"""

import json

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


def test_every_accepted_record_satisfies_the_declared_schema():
    """The declarative schema is a necessary condition, not just documentation.

    Anything ``validate_note_record`` accepts must also validate against
    ``NOTE_RECORD_SCHEMA`` using a real JSON Schema implementation.
    """
    jsonschema = pytest.importorskip("jsonschema")
    accepted_inputs = [
        {"note": "plain"},
        {"note": "with meta", "name": "with-meta",
         "ts": "2026-01-02T03:04:05+00:00", "schema_version": 1},
        {"note": "legacy", "name": "Legacy Plan"},
        {"note": "extra fields", "name": "extra", "custom": {"a": 1}},
    ]
    for raw in accepted_inputs:
        normalized = tools.validate_note_record(raw)
        jsonschema.validate(normalized, tools.NOTE_RECORD_SCHEMA)


def test_declared_schema_rejects_shapes_the_validator_rejects():
    jsonschema = pytest.importorskip("jsonschema")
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


def test_non_canonical_name_is_repaired_rather_than_rejected():
    """A name that only breaks the slug pattern is repaired, not discarded.

    Note identity is the name, so dropping the record (or renaming it from the
    note text) would lose an existing note.  The schema still rejects the raw
    shape; the validator produces a shape the schema accepts.
    """
    jsonschema = pytest.importorskip("jsonschema")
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

