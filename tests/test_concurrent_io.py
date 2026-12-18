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

The visibility guarantees those assertions rest on:

- ``_atomic_write_text`` writes a temporary file and ``os.replace``\\s it into
  place, so the destination is always either the old or the new document.
- ``reasons`` persists by rewriting the whole network, but the rewrite runs
  inside one ``sqlite3`` transaction (``Storage.save`` uses ``with self.conn:``)
  on a connection opened in WAL mode, so a concurrent reader sees the pre-save
  or post-save snapshot, never a partially rewritten one.  Both writers and
  readers can therefore make progress concurrently; remaining contention shows
  up as ``database is locked`` and is retried here rather than reported as a
  defect.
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
    """Parse a JSONL notes file, raising if any line is torn or incomplete.

    ``NoteStore`` persists one object per note with the schema
    ``{"ts": str, "note": str, "name": str}`` (see ``tools.NoteStore``), so a
    parsed entry always carries both ``note`` and ``name``.
    """
    entries = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)  # must never raise for a half-written file
        assert isinstance(entry, dict)
        assert "note" in entry
        assert "name" in entry
        entries.append(entry)
    return entries


def _strip_line_numbers(tool_output):
    """Undo ``read_file``'s ``N<TAB>line`` numbering to compare raw content.

    ``tools._read_file`` renders each selected line as ``f"{number}<TAB>{line}"``
    with the line right-stripped, and appends a ``... (N more lines. ...)``
    footer only when the body exceeds the requested window.
    """
    lines = []
    for line in tool_output.splitlines():
        number, sep, rest = line.partition("\t")
        lines.append(rest if sep and number.isdigit() else line)
    return "\n".join(lines)


def _retry_locked(call, attempts=8, delay=0.02):
    """Run ``call``, retrying while SQLite reports the database is locked.

    ``reasons`` opens its connections in WAL mode with sqlite3's default
    5-second busy timeout, but a racing writer can still exceed that under
    load.  A ``database is locked`` error is a *scheduling* artefact, not
    corruption, so retry somewhere other than inside the thread that would
    otherwise report it as a failure.
    """
    for attempt in range(attempts):
        try:
            return call()
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) and "busy" not in str(exc):
                raise
            if attempt == attempts - 1:
                raise
            time.sleep(delay * (attempt + 1))
    raise AssertionError("unreachable")


def _db_ids(db_path):
    """Return the node ids in ``db_path`` using an independent connection.

    Deliberately not ``BeliefStore._get_ids``: that private helper swallows
    ``OperationalError`` and returns an empty set, which a reader polling
    during writes would wrongly report as a shrunken/corrupted database.
    This reader retries on lock contention and lets real errors propagate.
    """
    def read():
        conn = sqlite3.connect(db_path, timeout=10.0)
        try:
            return {row[0] for row in conn.execute("SELECT id FROM nodes")}
        finally:
            conn.close()

    return _retry_locked(read)


def _assert_not_shrunk(ids, last_seen, db_path):
    """Assert ``ids`` still holds every id an earlier snapshot observed.

    ``reasons`` persists by rewriting the whole network, but that rewrite runs
    inside a single ``sqlite3`` transaction (``Storage.save`` uses
    ``with self.conn:``) on a WAL connection, so a concurrent reader sees the
    pre-save or the post-save state and never the emptied-in-between one.
    Shrinking is therefore a corruption signal, not a scheduling artefact.

    A short snapshot is still re-read before failing: the guarantee is about
    committed state, so one poll landing on a transient window should not be
    reported as lost data.
    """
    if len(ids) >= last_seen:
        return len(ids)
    for attempt in range(3):
        time.sleep(0.05 * (attempt + 1))
        ids = _db_ids(db_path)
        if len(ids) >= last_seen:
            return len(ids)
    raise AssertionError(
        f"database shrank from {last_seen} to {len(ids)} ids: {sorted(ids)}"
    )


def _execute_tool_retrying(name, tool_input, attempts=8, delay=0.02):
    """Call ``tools.execute_tool``, retrying a transient SQLite failure.

    ``execute_tool`` never lets a backend error escape: it classifies the
    outcome into a ``ToolResult`` (a ``str`` subclass carrying ``.ok``).  A
    racing writer therefore shows up as a *result*, and not always as a
    recognisable "database is locked" string — ``_show_belief`` and
    ``_search_beliefs`` catch the backend exception themselves and render it as
    ``Belief '<id>' not found``.  Retrying on ``not result.ok`` covers every
    rendering of the transient; the last result is returned unchanged so a
    persistent failure is reported by the caller's own assertion, with the real
    tool output, rather than as an opaque retry timeout.
    """
    result = tools.execute_tool(name, tool_input)
    for attempt in range(1, attempts):
        if result.ok:
            return result
        time.sleep(delay * attempt)
        result = tools.execute_tool(name, tool_input)
    return result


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
    """Point the tool workspace at ``tmp_path`` and restore it afterwards.

    ``tools.set_workspace_root`` also clears the process-global read-only roots
    and edited-file tracking, so teardown must go through it too — restoring
    only ``worker_bee.workspace`` would leak that state into later tests.
    """
    from worker_bee.workspace import get_workspace_root

    original = get_workspace_root()
    original_read_only = list(tools._read_only_roots)
    original_edited = set(tools._edited_files)
    tools.set_workspace_root(tmp_path)
    try:
        yield tmp_path
    finally:
        tools.set_workspace_root(original)
        tools._read_only_roots.extend(original_read_only)
        tools._edited_files.update(original_edited)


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
    # Concurrent flushes write through temp files that are replaced (or
    # unlinked on failure); none may survive the run.  Asserting on the temp
    # suffix rather than on an exact directory listing keeps this from failing
    # if NoteStore ever grows a legitimate sidecar file.
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert not leftovers, (
        f"stray tempfiles left behind by concurrent flushes: {leftovers}"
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

    The bodies are sized from ``tools.MAX_READ_LINES`` so ``read_file`` returns
    the whole document (no ``... N more lines`` footer) on any configured
    window, and ``write_file`` results are checked so a rejected write surfaces
    directly instead of only through the final file contents.
    """
    tmp_path = workspace
    target = tmp_path / "module.py"
    body_lines = max(1, tools.MAX_READ_LINES - 10)
    old_body = "# old\n" + "x = 1\n" * body_lines
    new_body = "# new\n" + "y = 2\n" * body_lines
    target.write_text(old_body)
    stop = threading.Event()
    observed = []

    def writer():
        try:
            for _ in range(10):
                for body in (new_body, old_body):
                    result = tools.execute_tool(
                        "write_file", {"path": "module.py", "content": body}
                    )
                    assert result.ok, result
        finally:
            stop.set()

    def reader():
        reads = 0
        while True:
            finished = stop.is_set()
            out = tools.execute_tool("read_file", {"path": "module.py"})
            assert out.ok, out
            assert "more lines" not in out, (
                f"read_file truncated the body: {out[-120:]!r}"
            )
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


def test_belief_store_get_ids_reports_committed_ids(belief_db):
    """``BeliefStore._get_ids(db_path)`` is the id snapshot the tests rely on.

    It is private, but ``tools`` uses it internally for hive/local conflict
    checks, so pin its contract: called with a database path it returns exactly
    the ids present in ``nodes``.
    """
    ids = tools.BeliefStore._get_ids(belief_db)
    assert ids == {f"seed-{i}" for i in range(5)}
    assert ids == _db_ids(belief_db)


def test_retrying_tool_reader_retries_every_transient_failure_rendering(
    monkeypatch
):
    """``_execute_tool_retrying`` retries on ``ok=False``, not on the text.

    A transient SQLite failure reaches the caller as a *result*, and not always
    with a "locked" in it: ``_show_belief`` catches the backend exception and
    renders it as ``Belief '<id>' not found``.  Retrying on the literal lock
    text would therefore still make the tool-boundary readers flaky, so pin the
    ``ok``-driven retry loop and its give-up behaviour.
    """
    outcomes = [
        ("Error executing tool 'show_belief': database is locked", False),
        ("Belief 'seed-0' not found", False),
        ("ID: seed-0\nText: Seed belief 0.", True),
    ]
    calls = []

    def fake_execute_tool(name, tool_input):
        calls.append((name, tool_input))
        text, ok = outcomes[min(len(calls) - 1, len(outcomes) - 1)]
        return tools.ToolResult(text, ok=ok)

    monkeypatch.setattr(tools, "execute_tool", fake_execute_tool)
    out = _execute_tool_retrying("show_belief", {"id": "seed-0"}, delay=0)
    assert "Seed belief 0." in out
    assert len(calls) == 3

    # A persistent failure is returned unchanged (not swallowed) so the
    # caller's assertion reports the real tool output.
    calls.clear()
    monkeypatch.setattr(
        tools,
        "execute_tool",
        lambda name, tool_input: tools.ToolResult("Error: still broken", ok=False),
    )
    out = _execute_tool_retrying("show_belief", {"id": "seed-0"}, attempts=3, delay=0)
    assert not out.ok
    assert "still broken" in out


def test_shrink_check_tolerates_a_short_snapshot_but_reports_real_loss(belief_db):
    """``_assert_not_shrunk`` re-reads before failing, and still fails on loss.

    The re-read is what keeps a single poll that straddles a rewrite from being
    reported as data loss; a database that really is missing rows must still
    fail, so the helper is not simply swallowed.
    """
    full = _db_ids(belief_db)
    assert _assert_not_shrunk(full, len(full), belief_db) == len(full)

    with sqlite3.connect(belief_db) as conn:
        conn.execute("DELETE FROM nodes WHERE id = 'seed-0'")

    with pytest.raises(AssertionError, match="database shrank"):
        _assert_not_shrunk(set(), len(full), belief_db)


def test_concurrent_readers_do_not_block_or_corrupt_the_belief_writer(belief_db):
    """One writer adds beliefs while readers list ids, extract, and show nodes.

    Readers must never corrupt anything, never see the database shrink, and
    never lose the writer's committed beliefs.  Transient ``database is locked``
    errors are retried (they are a scheduling artefact of two live connections,
    not corruption); anything else propagates.

    The visibility assumptions here are the ones ``reasons`` actually provides:
    ``Storage.save`` rewrites the whole network inside a single transaction on a
    WAL connection, so a concurrent reader observes either the pre-save or the
    post-save snapshot — never a partially rewritten one.  Hence "never shrink"
    and "``seed-0`` is always readable" are corruption checks, not timing luck.
    """
    from reasons.api import add_node, show_node

    num_writes = 20
    stop = threading.Event()
    reader_counts = []

    def writer():
        try:
            for i in range(num_writes):
                _retry_locked(lambda i=i: add_node(
                    f"w-{i}",
                    f"Concurrently written belief {i}.",
                    source="concurrent.py",
                    db_path=belief_db,
                ))
        finally:
            stop.set()

    def id_reader():
        last_seen = 0
        snapshots = 0
        while True:
            finished = stop.is_set()
            ids = _db_ids(belief_db)
            last_seen = _assert_not_shrunk(ids, last_seen, belief_db)
            snapshots += 1
            if finished:
                break
        reader_counts.append(snapshots)

    def extract_reader():
        snapshots = 0
        while True:
            finished = stop.is_set()
            issues = _retry_locked(lambda: extract(
                belief_db, types=["gated", "stale", "unreviewed"]
            ))
            assert isinstance(issues, list)
            snapshots += 1
            if finished:
                break
        reader_counts.append(snapshots)

    def show_reader():
        snapshots = 0
        while True:
            finished = stop.is_set()
            node = _retry_locked(lambda: show_node("seed-0", db_path=belief_db))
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

    all_ids = _db_ids(belief_db)
    expected = {f"seed-{i}" for i in range(5)}
    expected |= {f"w-{i}" for i in range(num_writes)}
    assert expected <= all_ids, f"lost writes: {sorted(expected - all_ids)}"
    assert reader_counts and all(count > 0 for count in reader_counts)


def test_concurrent_tool_calls_read_and_write_the_same_belief_db(belief_db):
    """End-to-end through the LLM tool boundary.

    One thread calls the real ``add_belief`` tool while others call
    ``show_belief`` / ``search_beliefs`` against the same database — a fix loop
    recording a belief while a chat session reads.

    The configured belief store is restored rather than reset to the default,
    so this test cannot change what a later test sees.
    """
    original_store = tools._belief_store
    tools.set_belief_db(belief_db)
    try:
        num_writes = 12
        stop = threading.Event()
        failures = []
        reader_counts = []

        def add_tool_belief(i):
            """Call ``add_belief``, retrying transient lock contention."""
            for attempt in range(8):
                out = tools.execute_tool(
                    "add_belief",
                    {
                        "id": f"tool-{i}",
                        "text": f"Belief {i} written concurrently.",
                        "source": "tests/test_concurrent_io.py",
                    },
                )
                if "locked" not in out and "busy" not in out:
                    return out
                if attempt == 7:
                    return out
                time.sleep(0.02 * (attempt + 1))
            raise AssertionError("unreachable")

        def writer():
            try:
                for i in range(num_writes):
                    out = add_tool_belief(i)
                    if "Added belief" not in out:
                        failures.append(out)
            finally:
                stop.set()

        def show_reader():
            snapshots = 0
            while True:
                finished = stop.is_set()
                out = _execute_tool_retrying("show_belief", {"id": "seed-0"})
                assert "Seed belief 0." in out, out
                snapshots += 1
                if finished:
                    break
            reader_counts.append(snapshots)

        def search_reader():
            snapshots = 0
            while True:
                finished = stop.is_set()
                out = _execute_tool_retrying(
                    "search_beliefs", {"query": "Seed belief"}
                )
                # Assert on the belief text rather than the rendered node id so
                # this does not pin ``search_beliefs``' output layout.
                assert "Seed belief 0." in out or "No beliefs matching" in out, out
                snapshots += 1
                if finished:
                    break
            reader_counts.append(snapshots)

        _run_threads([(writer, ()), (show_reader, ()), (search_reader, ())])

        assert not failures, failures
        all_ids = _db_ids(belief_db)
        expected = {f"tool-{i}" for i in range(num_writes)}
        assert expected <= all_ids, f"lost writes: {sorted(expected - all_ids)}"
        assert reader_counts and all(count > 0 for count in reader_counts)
    finally:
        tools._belief_store = original_store


def test_racing_belief_writers_never_corrupt_the_database(belief_db):
    """Several fixed-count writers plus readers share one reasons.db.

    ``reasons`` persistence rewrites the whole network on save, so two racing
    writers can legitimately drop each other's *new* rows (last save wins).
    What must never happen is corruption: pre-existing beliefs disappearing, a
    reader raising on a half-written database, or malformed rows on disk.

    ``reasons`` opens its connections in WAL mode with sqlite3's default busy
    timeout, so readers and writers are expected to make progress concurrently.
    Contention that still surfaces as ``database is locked`` is retried in both
    directions; a *persistent* lock is reported as a failure, as is any other
    error.
    """
    from reasons.api import add_node, show_node

    num_writers, per_writer = 3, 5
    stop = threading.Event()
    reader_errors = []
    reader_counts = []

    def writer(index):
        for i in range(per_writer):
            # A competing writer can hold the SQLite write lock; retry so a
            # transient "database is locked" is not mistaken for corruption.
            # Dropped rows are expected here (last save wins); corruption is
            # not.
            _retry_locked(lambda index=index, i=i: add_node(
                f"race-{index}-{i}",
                f"Racing belief {i} from writer {index}.",
                source="race.py",
                db_path=belief_db,
            ))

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
                ids = _db_ids(belief_db)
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
                node = _retry_locked(
                    lambda: show_node("seed-0", db_path=belief_db)
                )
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
    all_ids = _db_ids(belief_db)
    seeds = {f"seed-{i}" for i in range(5)}
    assert seeds <= all_ids, f"pre-existing beliefs lost: {sorted(seeds - all_ids)}"

    # Whatever the writers managed to commit is well-formed and readable.
    committed = {i for i in all_ids if i.startswith("race-")}
    assert committed <= {
        f"race-{w}-{i}" for w in range(num_writers) for i in range(per_writer)
    }
    issues = _retry_locked(
        lambda: extract(belief_db, types=["gated", "stale", "unreviewed"])
    )
    assert isinstance(issues, list)
