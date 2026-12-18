"""Tests for the benchmark/measurement harness."""

import sqlite3
from statistics import pstdev as population_stdev

import pytest

import worker_bee.llm as llm
from worker_bee.benchmark import (
    DEFAULT_REPEAT,
    DEFAULT_WARMUP,
    BenchmarkResult,
    BenchmarkSample,
    compare_results,
    run_benchmark,
)
from worker_bee.tokens import count_tokens


def _always_fails():
    raise RuntimeError("always fails")


@pytest.fixture(autouse=True)
def reset_cost_tracking():
    """Keep token/cost accounting isolated between benchmark tests."""
    llm.reset_cost_tracker()
    yield
    llm.reset_cost_tracker()


class FakeTimer:
    """Deterministic monotonic timer returning ``step`` seconds per read."""

    def __init__(self, step=0.5):
        self.step = step
        self.reads = 0

    def __call__(self):
        self.reads += 1
        return self.reads * self.step


def test_defaults_are_warmup_one_repeat_five():
    assert DEFAULT_WARMUP == 1
    assert DEFAULT_REPEAT == 5


def test_warmup_iterations_are_not_measured():
    calls = []

    result = run_benchmark(
        "warm", lambda: calls.append(1), warmup=3, repeat=2, timer=FakeTimer()
    )

    assert len(calls) == 5
    assert result.warmup == 3
    assert result.repeat == 2
    assert result.iterations == 2


def test_latency_comes_from_injected_timer():
    timer = FakeTimer(step=0.25)

    result = run_benchmark("timed", lambda: None, warmup=0, repeat=3, timer=timer)

    # Two timer reads per measured iteration: start and end.
    assert timer.reads == 6
    assert result.durations == [0.25, 0.25, 0.25]
    stats = result.latency_stats()
    assert stats["count"] == 3
    assert stats["min"] == pytest.approx(0.25)
    assert stats["max"] == pytest.approx(0.25)
    assert stats["mean"] == pytest.approx(0.25)
    assert stats["total"] == pytest.approx(0.75)


def test_token_and_cost_deltas_are_attributed_per_iteration():
    def one_call():
        llm._record_cost("test-model", 10, 5, 0.002)

    result = run_benchmark("cost", one_call, warmup=1, repeat=3, timer=FakeTimer())

    # The warmup call happens before the baseline, so it is not counted.
    assert [s.input_tokens for s in result.samples] == [10, 10, 10]
    assert [s.output_tokens for s in result.samples] == [5, 5, 5]
    assert [s.calls for s in result.samples] == [1, 1, 1]
    assert [s.total_cost_usd for s in result.samples] == pytest.approx([0.002] * 3)

    cost = result.cost_stats()
    assert cost["input_tokens"] == 30
    assert cost["output_tokens"] == 15
    assert cost["total_tokens"] == 45
    assert cost["total_cost_usd"] == pytest.approx(0.006)
    assert cost["calls"] == 3
    assert cost["usage_unknown_calls"] == 0


def test_unknown_usage_is_reported_separately():
    def unknown_call():
        llm._record_cost("test-model", 0, 0, 0.0, usage_known=False)

    result = run_benchmark("unknown", unknown_call, warmup=0, repeat=2, timer=FakeTimer())

    assert [s.usage_unknown_calls for s in result.samples] == [1, 1]
    assert result.cost_stats()["usage_unknown_calls"] == 2
    assert "unknown usage" in result.summary()


def test_failed_iteration_is_recorded_and_does_not_abort_the_run():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("boom")

    result = run_benchmark("flaky", flaky, warmup=0, repeat=3, timer=FakeTimer())

    assert len(calls) == 3
    assert result.iterations == 2
    assert result.failed == 1
    assert result.errors == ["RuntimeError: boom"]
    assert "1 failed iteration(s)" in result.summary()


def test_all_failed_iterations_produce_empty_stats():
    def always_fails():
        raise ValueError("nope")

    result = run_benchmark("broken", always_fails, warmup=0, repeat=2, timer=FakeTimer())

    assert result.samples == []
    assert result.failed == 2
    assert len(result.failed_samples) == 2
    assert result.latency_stats() == {
        "count": 0, "min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0,
        "stdev": 0.0, "total": 0.0,
    }
    assert result.cost_stats()["total_tokens"] == 0


def test_cost_incurred_by_a_failing_iteration_is_still_attributed():
    calls = []

    def expensive_then_fails():
        calls.append(1)
        llm._record_cost("test-model", 100, 50, 0.01)
        if len(calls) == 2:
            raise RuntimeError("boom after billing")

    result = run_benchmark(
        "expensive", expensive_then_fails, warmup=0, repeat=3, timer=FakeTimer()
    )

    # The failing iteration produced no latency sample but its tokens were
    # still spent, so cost accounting must not silently drop them.
    assert result.iterations == 2
    assert result.failed == 1
    assert [s.input_tokens for s in result.failed_samples] == [100]
    cost = result.cost_stats()
    assert cost["input_tokens"] == 300
    assert cost["output_tokens"] == 150
    assert cost["calls"] == 3
    assert cost["total_cost_usd"] == pytest.approx(0.03)


def test_a_failing_iteration_still_reads_the_timer_twice():
    timer = FakeTimer(step=0.5)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("boom")

    result = run_benchmark("flaky", flaky, warmup=0, repeat=3, timer=timer)

    assert timer.reads == 6
    assert result.failed == 1
    # The failing iteration's duration is kept instead of discarded.
    assert result.durations == [0.5, 0.5]
    assert [s.duration_s for s in result.failed_samples] == [pytest.approx(0.5)]


def test_warmup_failure_is_recorded_without_losing_the_run():
    calls = []

    def fails_during_warmup():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("warmup boom")

    result = run_benchmark(
        "warmup", fails_during_warmup, warmup=1, repeat=2, timer=FakeTimer()
    )

    assert result.warmup_errors == ["RuntimeError: warmup boom"]
    assert result.iterations == 2
    assert result.failed == 0
    assert "1 warmup failure(s)" in result.summary()
    assert result.to_dict()["warmup_errors"] == ["RuntimeError: warmup boom"]


@pytest.mark.parametrize(
    "kwargs",
    [{"warmup": -1, "repeat": 1}, {"warmup": 0, "repeat": 0}],
)
def test_invalid_arguments_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        run_benchmark("bad", lambda: None, timer=FakeTimer(), **kwargs)


def test_to_dict_has_latency_cost_and_samples():
    result = run_benchmark("shape", lambda: None, warmup=0, repeat=2, timer=FakeTimer())

    payload = result.to_dict()

    assert payload["name"] == "shape"
    assert payload["warmup"] == 0
    assert payload["repeat"] == 2
    assert payload["iterations"] == 2
    assert payload["failed"] == 0
    assert payload["latency"]["count"] == 2
    assert payload["cost"]["total_tokens"] == 0
    assert len(payload["samples"]) == 2
    assert payload["samples"][0]["duration_ms"] == pytest.approx(
        payload["samples"][0]["duration_s"] * 1000.0
    )


def test_to_dict_includes_failed_samples():
    def always_fails():
        llm._record_cost("test-model", 7, 3, 0.001)
        raise RuntimeError("nope")

    result = run_benchmark("broken", always_fails, warmup=0, repeat=1, timer=FakeTimer())

    payload = result.to_dict()

    assert payload["iterations"] == 0
    assert payload["failed"] == 1
    assert len(payload["samples"]) == 0
    assert len(payload["failed_samples"]) == 1
    assert payload["failed_samples"][0]["input_tokens"] == 7
    # Billed despite the failure, so the cost aggregate includes it.
    assert payload["cost"]["total_tokens"] == 10


def test_summary_reports_mean_latency_and_tokens():
    def one_call():
        llm._record_cost("test-model", 100, 20, 0.01)

    result = run_benchmark("summary", one_call, warmup=0, repeat=2, timer=FakeTimer())

    summary = result.summary()
    assert summary.startswith("summary: 2 iteration(s)")
    assert "240 tokens" in summary
    assert "$0.0200" in summary
    # Within-noise statistics are reported so a delta can be judged
    # against run-to-run variability instead of against a single mean.
    assert "median 500.00 ms" in summary
    assert "stdev 0.00 ms" in summary


def test_benchmark_sample_duration_ms():
    assert BenchmarkSample(duration_s=0.001).duration_ms == pytest.approx(1.0)


def test_benchmark_result_is_constructible_directly():
    result = BenchmarkResult(name="manual", warmup=0, repeat=1)
    result.samples.append(BenchmarkSample(duration_s=0.5, input_tokens=3))

    assert result.iterations == 1
    assert result.failed == 0
    assert result.latency_stats()["mean"] == pytest.approx(0.5)


def test_compare_results_reports_latency_and_token_deltas():
    def control_call():
        llm._record_cost("test-model", 10, 5, 0.001)

    def treatment_call():
        llm._record_cost("test-model", 30, 15, 0.003)

    control = run_benchmark("op", control_call, warmup=0, repeat=2, timer=FakeTimer(0.1))
    treatment = run_benchmark(
        "op", treatment_call, warmup=0, repeat=2, timer=FakeTimer(0.2)
    )

    diff = compare_results(control, treatment)

    assert diff["name"] == "op"
    assert diff["names_match"] is True
    assert diff["comparable"] is True
    assert diff["warnings"] == []
    assert diff["control_iterations"] == 2
    assert diff["treatment_iterations"] == 2
    assert diff["latency_delta_s"] == pytest.approx(0.1)
    assert diff["latency_ratio"] == pytest.approx(2.0)
    assert diff["tokens_delta"] == 60
    assert diff["tokens_ratio"] == pytest.approx(3.0)
    assert diff["cost_delta_usd"] == pytest.approx(0.004)


def test_compare_results_ratios_are_none_without_a_control_baseline():
    control = run_benchmark("op", lambda: None, warmup=0, repeat=1, timer=FakeTimer(0.0))
    treatment = run_benchmark(
        "op",
        lambda: llm._record_cost("test-model", 1, 1, 0.0),
        warmup=0,
        repeat=1,
        timer=FakeTimer(0.5),
    )

    diff = compare_results(control, treatment)

    assert diff["latency_ratio"] is None
    assert diff["tokens_ratio"] is None
    assert diff["tokens_delta"] == 2


def test_compare_results_refuses_to_report_numbers_for_an_all_failed_run():
    control = run_benchmark(
        "op",
        lambda: llm._record_cost("test-model", 10, 5, 0.001),
        warmup=0,
        repeat=2,
        timer=FakeTimer(0.1),
    )
    treatment = run_benchmark(
        "op",
        _always_fails,
        warmup=0,
        repeat=2,
        timer=FakeTimer(0.2),
    )

    diff = compare_results(control, treatment)

    # A run with no successful iterations has no latency mean to compare, so
    # the deltas/ratios are None with an explicit reason instead of numbers
    # computed from an empty statistic.
    assert diff["comparable"] is False
    assert diff["treatment_iterations"] == 0
    assert diff["treatment_failed"] == 2
    assert diff["latency_delta_s"] is None
    assert diff["latency_ratio"] is None
    assert diff["tokens_delta"] is None
    assert diff["tokens_ratio"] is None
    assert diff["cost_delta_usd"] is None
    assert "treatment run has no successful iterations" in diff["warnings"]


def test_compare_results_flags_mismatched_names():
    control = run_benchmark("op", lambda: None, warmup=0, repeat=1, timer=FakeTimer(0.1))
    treatment = run_benchmark(
        "other", lambda: None, warmup=0, repeat=1, timer=FakeTimer(0.2)
    )

    diff = compare_results(control, treatment)

    assert diff["names_match"] is False
    assert diff["comparable"] is False
    assert diff["control_name"] == "op"
    assert diff["treatment_name"] == "other"
    assert any("different operations" in warning for warning in diff["warnings"])


def test_latency_stats_report_median_and_stdev():
    timer = FakeTimer(step=0.5)

    result = run_benchmark("spread", lambda: None, warmup=0, repeat=4, timer=timer)

    stats = result.latency_stats()
    # FakeTimer returns one constant duration per iteration.
    assert stats["median"] == pytest.approx(0.5)
    assert stats["stdev"] == pytest.approx(0.0)

    manual = BenchmarkResult(name="manual", warmup=0, repeat=3)
    for duration in (0.1, 0.2, 0.6):
        manual.samples.append(BenchmarkSample(duration_s=duration))
    stats = manual.latency_stats()
    assert stats["median"] == pytest.approx(0.2)
    assert stats["stdev"] == pytest.approx(population_stdev([0.1, 0.2, 0.6]))


def test_benchmark_measures_real_token_counting():
    text = "the quick brown fox jumps over the lazy dog " * 50

    result = run_benchmark(
        "count_tokens", lambda: count_tokens(text), warmup=1, repeat=3
    )

    assert result.iterations == 3
    assert result.failed == 0
    assert all(duration >= 0.0 for duration in result.durations)
    assert result.cost_stats()["total_tokens"] == 0  # no LLM calls made


@pytest.fixture
def belief_db(tmp_path):
    """Create a reasons.db with a belief and a source summary for tracing.

    Uses only the public ``reasons.api`` helpers (``init_db``/``add_node``) so
    the test does not depend on private ``Storage`` internals or on schema
    columns the tracer never reads.
    """
    from reasons.api import add_node, init_db

    db_path = tmp_path / "fixture-expert" / "reasons.db"
    db_path.parent.mkdir()
    init_db(db_path=str(db_path))

    summary_path = db_path.parent / "summary.md"
    summary_path.write_text("From `module.py`:\n```\nVALUE = 1\n```\n")

    project_dir = tmp_path / "fixture"
    project_dir.mkdir()
    (project_dir / "module.py").write_text("VALUE = 1\n")

    add_node(
        "fixture-belief",
        "VALUE is 1",
        source=str(summary_path),
        db_path=str(db_path),
    )
    return db_path


def test_benchmark_measures_belief_tracing(belief_db, capsys):
    from worker_bee.tracer import trace_belief

    project_dir = belief_db.parent.parent / "fixture"

    result = run_benchmark(
        "trace_belief",
        lambda: trace_belief(belief_db, "fixture-belief", project_dir=project_dir),
        warmup=1,
        repeat=2,
        # Injected timer: this test asserts behaviour, not wall-clock speed, so
        # it must not depend on how loaded the machine is.
        timer=FakeTimer(),
    )

    assert result.iterations == 2
    assert result.failed == 0
    # trace_belief reports ~tokens on stderr; the harness itself does not bill.
    assert result.cost_stats()["total_tokens"] == 0
    assert "module.py" in capsys.readouterr().err


def _snapshot_nodes(db_path, connect=None):
    """Full contents of the nodes table, so any mutation is detectable."""
    conn = (connect or sqlite3.connect)(str(db_path))
    try:
        return conn.execute(
            "SELECT id, text, truth_value, source, source_hash, created_at, "
            "updated_at, retracted_at FROM nodes ORDER BY id"
        ).fetchall()
    finally:
        conn.close()


def test_benchmark_does_not_open_the_database_for_writes(belief_db, monkeypatch):
    """The measurement path must not mutate belief state."""
    import worker_bee.tracer as tracer

    real_connect = sqlite3.connect
    # Snapshot before instrumenting: worker_bee.tracer.sqlite3 *is* the sqlite3
    # module, so the spy below would also record the snapshot queries.
    before = _snapshot_nodes(belief_db)
    before_files = {path.name for path in belief_db.parent.iterdir()}

    statements: list[str] = []

    def traced_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(tracer.sqlite3, "connect", traced_connect)

    project_dir = belief_db.parent.parent / "fixture"
    traces = []

    def measure():
        traces.append(
            tracer.trace_belief(belief_db, "fixture-belief", project_dir=project_dir)
        )

    result = run_benchmark("trace_belief", measure, warmup=0, repeat=2, timer=FakeTimer())

    after = _snapshot_nodes(belief_db, connect=real_connect)
    after_files = {path.name for path in belief_db.parent.iterdir()}

    # The measurement really exercised the read path, and nothing was written:
    # a full-row snapshot catches a same-length UPDATE that COUNT/SUM(length)
    # would miss, the trace log catches any INSERT/UPDATE/DELETE/COMMIT, and
    # the directory listing catches newly created journal/WAL sidecars.
    assert result.iterations == 2
    assert [trace.belief_id for trace in traces] == ["fixture-belief"] * 2
    assert [trace.belief_text for trace in traces] == ["VALUE is 1"] * 2
    assert after == before
    assert statements, "tracer did not query the belief database"
    writes = [
        statement
        for statement in statements
        if statement.lstrip().upper().startswith(
            ("INSERT", "UPDATE", "DELETE", "REPLACE", "CREATE", "DROP", "ALTER")
        )
    ]
    assert writes == []
    assert after_files <= before_files


