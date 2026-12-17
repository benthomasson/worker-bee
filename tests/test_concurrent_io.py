"""End-to-end integration tests for concurrent IO.

Every other test in the suite exercises IO sequentially: the writer finishes
before the reader starts.  That is not how a remediation session runs.  A
``fix`` loop writes beliefs and notes while chat/verify readers inspect the
same database, and ``dispatch_batch`` runs independent prompts in threads
against one reasons.db.

These tests drive the real worker-bee layers from real OS threads against real
files — no mocks of the IO layer — and assert the properties the remediation
loop relies on:

- a reader never observes a partially written notes/source file (the payload is
  only ever swapped in whole by ``_atomic_write_text``);
- readers running alongside the single session writer neither fail nor lose the
  writer's committed beliefs;
- concurrent writers never corrupt the database or drop pre-existing beliefs.
"""

import json
import sqlite3
import threading
import time

import pytest

from worker_bee import tools
from worker_bee.extractor import extract


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_threads(targets, timeout=60.0):
    """Run ``(fn, args)`` pairs concurrently, then re-raise the first failure.

    An exception inside a thread does not fail the test on its own, so failures
    are collected and re-raised in the calling thread after every thread has
    been joined.  That keeps a failing assertion deterministic and reported once
    instead of as a warning lost at interpreter shutdown.
    """
    errors = []
    error_lock = threading.Lock()

    def wrap(fn, args):
        def runner():
            try:
                fn(*args)
            except BaseException as exc:  # noqa: BLE001 - re-raised below
                with error_lock:
                    errors.append(exc)

        return runner

    threads = [
        threading.Thread(target=wrap(fn, args), daemon=True)
        for fn, args in targets
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout)
        assert not thread.is_alive(), f"thread did not finish within {timeout}s"
    if errors:
        raise errors[0]


def _read_jsonl(path):
    """Parse a JSONL notes file, raising if any line is torn or incomplete."""
    entries = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)  # must never raise for a half-written file
        assert isinstance(entry, dict)
        assert "note" in entry
        entries.append(entry)
    return entries


def _strip_line_numbers(tool_output):
    """Undo ``read_file``'s ``N<TAB>line`` numbering to compare raw content."""
    lines = []
    for line in tool_output.splitlines():
        number, sep, rest = line.partition("\t")
        lines.append(rest if sep and number.isdigit() else line)
    return "\n".join(lines)


@pytest.fixture
def atomic_file_io(tmp_path_factory):
    """Skip when the host cannot perform worker-bee's descriptor-pinned writes.

    ``_atomic_write_text`` walks the parent chain from ``/`` with
    ``O_NOFOLLOW|O_DIRECTORY``.  Sandboxed runners (and platforms without
    ``*at``/``dir_fd`` support) refuse that first open, which also fails the
    existing sequential atomic-write tests.  Probe once — in a directory of its
    own, so the leftover probe file cannot disturb a test's own assertions — so
    the concurrent tests skip for the same environmental reason instead of
    reporting a false bug.
    """
    probe_dir = tmp_path_factory.mktemp("atomic-probe")
    probe = probe_dir / ".atomic-write-probe"
    try:
        tools._atomic_write_text(probe, "probe")
    except OSError as exc:
        pytest.skip(f"atomic file writes unavailable on this host: {exc}")
    assert probe.read_text() == "probe"


@pytest.fixture
def workspace(tmp_path):
    """Point the tool workspace at ``tmp_path`` and restore it afterwards."""
    from worker_bee.workspace import get_workspace_root, set_workspace_root

    original = get_workspace_root()
    tools.set_workspace_root(tmp_path)
    try:
        yield tmp_path
    finally:
        set_workspace_root(original)


@pytest.fixture
def belief_db(tmp_path):
    """A real reasons.db with a handful of committed beliefs."""
    from reasons.api import add_node, init_db

    db_path = str(tmp_path / "reasons.db")
    init_db(db_path=db_path)
    for i in range(5):
        add_node(f"seed-{i}", f"Seed belief {i}.", source="seed.py", db_path=db_path)
    return db_path


# ---------------------------------------------------------------------------
# Notes file: concurrent readers during writes
# ---------------------------------------------------------------------------


def test_readers_never_observe_a_partial_notes_file_under_concurrent_writes(
    tmp_path, atomic_file_io
):
    """Independent sessions flush one notes.jsonl while readers poll it.

    Each flush replaces the whole document through a temp file, so a reader sees
    either the previous snapshot or the new one.  A torn in-place rewrite would
    surface here as a ``JSONDecodeError`` or a truncated final line.
    """
    notes_path = tmp_path / "notes.jsonl"
    writers = [tools.NoteStore(path=str(notes_path)) for _ in range(3)]
    # Large enough bodies that a naive truncate-and-rewrite would be caught
    # mid-flight by a polling reader.
    body = "payload " * 300
    per_writer = 10
    stop = threading.Event()
    reads = []

    def writer(index):
        store = writers[index]
        for i in range(per_writer):
            store.add(f"writer-{index} note {i} {body}", name=f"w{index}-{i}")

    def raw_reader():
        count = 0
        while True:
            finished = stop.is_set()
            if notes_path.exists():
                entries = _read_jsonl(notes_path)
                if entries:
                    count += 1
            if finished:
                break
        reads.append(count)

    def store_reader():
        # The startup path a fresh session takes: load and re-parse the file.
        count = 0
        while True:
            finished = stop.is_set()
            if notes_path.exists():
                entries = tools.NoteStore(path=str(notes_path)).list()
                if entries:
                    count += 1
            if finished:
                break
        reads.append(count)

    def run_writers():
        try:
            _run_threads([(writer, (i,)) for i in range(len(writers))])
        finally:
            stop.set()

    _run_threads([
        (run_writers, ()),
        (raw_reader, ()),
        (raw_reader, ()),
        (store_reader, ()),
    ])

    assert any(count > 0 for count in reads), "readers never observed the file"

    # The surviving document is a complete, parseable JSONL snapshot.
    entries = _read_jsonl(notes_path)
    assert entries, "notes file must not be empty after concurrent writes"
    assert all(entry["name"] for entry in entries)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.jsonl"], (
        "no stray tempfiles may be left behind by concurrent flushes"
    )


def test_single_writer_with_concurrent_note_readers_loses_no_notes(
    tmp_path, atomic_file_io
):
    """The session's own writer and several readers share one notes file.

    This is the live shape of a chat/fix session: one thread mutates the store
    while others re-read it.  Every note the writer committed must survive and
    every reader snapshot must be a complete JSONL document.
    """
    notes_path = tmp_path / "notes.jsonl"
    store = tools.NoteStore(path=str(notes_path))
    store.add("seed", name="seed")
    per_note = 10
    stop = threading.Event()
    observed = []

    def writer():
        try:
            for i in range(per_note):
                store.add(f"note {i} {'body ' * 100}", name=f"n{i}")
        finally:
            stop.set()

    def reader():
        snapshots = 0
        while True:
            finished = stop.is_set()
            entries = _read_jsonl(notes_path)
            assert entries, "reader observed a truncated notes file"
            snapshots += 1
            if finished:
                break
        observed.append(snapshots)

    _run_threads([(writer, ()), (reader, ()), (reader, ())])

    entries = _read_jsonl(notes_path)
    expected_names = ["seed"] + [f"n{i}" for i in range(per_note)]
    assert [e["name"] for e in entries] == expected_names
    assert observed and all(count > 0 for count in observed)


def test_read_file_tool_never_returns_partial_content_during_writes(
    workspace, atomic_file_io
):
    """``read_file`` runs while ``write_file`` rewrites that same file.

    A bee inspecting source while another worker rewrites it must see either the
    old body or the new body — never a half-written one.
    """
    tmp_path = workspace
    target = tmp_path / "module.py"
    old_body = "# old\n" + "x = 1\n" * 400
    new_body = "# new\n" + "y = 2\n" * 400
    target.write_text(old_body)
    stop = threading.Event()
    observed = []

    def writer():
        try:
            for _ in range(10):
                tools.execute_tool(
                    "write_file", {"path": "module.py", "content": new_body}
                )
                tools.execute_tool(
                    "write_file", {"path": "module.py", "content": old_body}
                )
        finally:
            stop.set()

    def reader():
        reads = 0
        while True:
            finished = stop.is_set()
            out = tools.execute_tool("read_file", {"path": "module.py"})
            content = _strip_line_numbers(out).rstrip("\n")
            expected = (old_body.rstrip("\n"), new_body.rstrip("\n"))
            assert content in expected, f"partial read: {out[:80]!r}"
            reads += 1
            if finished:
                break
        observed.append(reads)

    _run_threads([(writer, ()), (reader, ()), (reader, ())])

    assert observed and all(count > 0 for count in observed)
    assert target.read_text() == old_body


# ---------------------------------------------------------------------------
# SQLite belief database: concurrent reads and writes
# ---------------------------------------------------------------------------


def test_concurrent_readers_do_not_block_or_corrupt_the_belief_writer(belief_db):
    """One writer adds beliefs while readers list ids, extract, and show nodes.

    Readers must never raise (``database is locked``), never see the database
    shrink, and never lose the writer's committed beliefs.
    """
    from reasons.api import add_node, show_node

    store = tools.BeliefStore(local_path=belief_db)
    num_writes = 20
    stop = threading.Event()
    reader_counts = []

    def writer():
        try:
            for i in range(num_writes):
                add_node(
                    f"w-{i}",
                    f"Concurrently written belief {i}.",
                    source="concurrent.py",
                    db_path=belief_db,
                )
        finally:
            stop.set()

    def id_reader():
        last_seen = 0
        snapshots = 0
        while True:
            finished = stop.is_set()
            ids = store._get_ids(belief_db)
            assert len(ids) >= last_seen, (
                f"database shrank from {last_seen} to {len(ids)} ids"
            )
            last_seen = len(ids)
            snapshots += 1
            if finished:
                break
        reader_counts.append(snapshots)

    def extract_reader():
        snapshots = 0
        while True:
            finished = stop.is_set()
            issues = extract(belief_db, types=["gated", "stale", "unreviewed"])
            assert isinstance(issues, list)
            snapshots += 1
            if finished:
                break
        reader_counts.append(snapshots)

    def show_reader():
        snapshots = 0
        while True:
            finished = stop.is_set()
            node = show_node("seed-0", db_path=belief_db)
            assert node["text"] == "Seed belief 0.", node
            assert node["truth_value"] == "IN"
            snapshots += 1
            if finished:
                break
        reader_counts.append(snapshots)

    _run_threads([
        (writer, ()),
        (id_reader, ()),
        (id_reader, ()),
        (extract_reader, ()),
        (show_reader, ()),
    ])

    all_ids = store._get_ids(belief_db)
    expected = {f"seed-{i}" for i in range(5)}
    expected |= {f"w-{i}" for i in range(num_writes)}
    assert expected <= all_ids, f"lost writes: {sorted(expected - all_ids)}"
    assert reader_counts and all(count > 0 for count in reader_counts)


def test_concurrent_tool_calls_read_and_write_the_same_belief_db(belief_db):
    """End-to-end through the LLM tool boundary.

    One thread calls the real ``add_belief`` tool while others call
    ``show_belief`` / ``search_beliefs`` against the same database — a fix loop
    recording a belief while a chat session reads.
    """
    tools.set_belief_db(belief_db)
    try:
        num_writes = 12
        stop = threading.Event()
        failures = []
        reader_counts = []

        def writer():
            try:
                for i in range(num_writes):
                    out = tools.execute_tool(
                        "add_belief",
                        {
                            "id": f"tool-{i}",
                            "text": f"Belief {i} written concurrently.",
                            "source": "tests/test_concurrent_io.py",
                        },
                    )
                    if "Added belief" not in out:
                        failures.append(out)
            finally:
                stop.set()

        def show_reader():
            snapshots = 0
            while True:
                finished = stop.is_set()
                out = tools.execute_tool("show_belief", {"id": "seed-0"})
                assert "Seed belief 0." in out, out
                snapshots += 1
                if finished:
                    break
            reader_counts.append(snapshots)

        def search_reader():
            snapshots = 0
            while True:
                finished = stop.is_set()
                out = tools.execute_tool("search_beliefs", {"query": "Seed belief"})
                assert "seed-" in out or "No beliefs matching" in out, out
                snapshots += 1
                if finished:
                    break
            reader_counts.append(snapshots)

        _run_threads([(writer, ()), (show_reader, ()), (search_reader, ())])

        assert not failures, failures
        all_ids = tools._belief_store._get_ids(belief_db)
        expected = {f"tool-{i}" for i in range(num_writes)}
        assert expected <= all_ids, f"lost writes: {sorted(expected - all_ids)}"
        assert reader_counts and all(count > 0 for count in reader_counts)
    finally:
        tools.set_belief_db(None)


def test_racing_belief_writers_never_corrupt_the_database(belief_db):
    """Several fixed-count writers plus readers share one reasons.db.

    ``reasons`` persistence rewrites the whole network on save, so two racing
    writers can legitimately drop each other's *new* rows (last save wins).
    What must never happen is corruption: pre-existing beliefs disappearing, a
    reader raising on a half-written database, or malformed rows on disk.
    """
    from reasons.api import add_node, show_node

    store = tools.BeliefStore(local_path=belief_db)
    num_writers, per_writer = 3, 5
    stop = threading.Event()
    reader_errors = []
    reader_counts = []

    def writer(index):
        for i in range(per_writer):
            # A competing writer can hold the SQLite write lock; retry briefly
            # so a transient "database is locked" is not mistaken for
            # corruption.  Dropped rows are expected here (last save wins);
            # corruption is not.
            for attempt in range(5):
                try:
                    add_node(
                        f"race-{index}-{i}",
                        f"Racing belief {i} from writer {index}.",
                        source="race.py",
                        db_path=belief_db,
                    )
                    break
                except sqlite3.OperationalError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05 * (attempt + 1))

    def run_writers():
        try:
            _run_threads([(writer, (i,)) for i in range(num_writers)])
        finally:
            stop.set()

    def id_reader():
        snapshots = 0
        while True:
            finished = stop.is_set()
            try:
                ids = store._get_ids(belief_db)
                assert ids, "reader saw an empty database"
            except Exception as exc:  # noqa: BLE001 - asserted below
                reader_errors.append(repr(exc))
            snapshots += 1
            if finished:
                break
        reader_counts.append(snapshots)

    def show_reader():
        snapshots = 0
        while True:
            finished = stop.is_set()
            try:
                node = show_node("seed-0", db_path=belief_db)
                assert node["text"] == "Seed belief 0.", node
            except Exception as exc:  # noqa: BLE001 - asserted below
                reader_errors.append(repr(exc))
            snapshots += 1
            if finished:
                break
        reader_counts.append(snapshots)

    _run_threads([
        (run_writers, ()),
        (id_reader, ()),
        (show_reader, ()),
    ])

    assert not reader_errors, reader_errors
    assert reader_counts and all(count > 0 for count in reader_counts)

    # Pre-existing beliefs are never collateral damage of racing writers.
    all_ids = store._get_ids(belief_db)
    seeds = {f"seed-{i}" for i in range(5)}
    assert seeds <= all_ids, f"pre-existing beliefs lost: {sorted(seeds - all_ids)}"

    # Whatever the writers managed to commit is well-formed and readable.
    committed = {i for i in all_ids if i.startswith("race-")}
    assert committed <= {
        f"race-{w}-{i}" for w in range(num_writers) for i in range(per_writer)
    }
    issues = extract(belief_db, types=["gated", "stale", "unreviewed"])
    assert isinstance(issues, list)
