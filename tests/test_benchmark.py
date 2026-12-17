"""Tests for the benchmark/measurement harness."""

import sqlite3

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
    assert result.latency_stats() == {
        "count": 0, "min": 0.0, "max": 0.0, "mean": 0.0, "total": 0.0,
    }
    assert result.cost_stats()["total_tokens"] == 0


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


def test_summary_reports_mean_latency_and_tokens():
    def one_call():
        llm._record_cost("test-model", 100, 20, 0.01)

    result = run_benchmark("summary", one_call, warmup=0, repeat=2, timer=FakeTimer())

    summary = result.summary()
    assert summary.startswith("summary: 2 iteration(s)")
    assert "240 tokens" in summary
    assert "$0.0200" in summary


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
    """Create a reasons.db with a belief and a source summary for tracing."""
    db_path = tmp_path / "fixture-expert" / "reasons.db"
    db_path.parent.mkdir()

    from reasons.storage import Storage

    store = Storage(str(db_path))
    summary_path = db_path.parent / "summary.md"
    summary_path.write_text("From `module.py`:\n```\nVALUE = 1\n```\n")

    project_dir = tmp_path / "fixture"
    project_dir.mkdir()
    (project_dir / "module.py").write_text("VALUE = 1\n")

    store.conn.execute(
        "INSERT INTO nodes (id, text, truth_value, source, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        ("fixture-belief", "VALUE is 1", "IN", str(summary_path), "2026-01-01T00:00:00"),
    )
    store.conn.commit()
    store.conn.close()
    return db_path


def test_benchmark_measures_belief_tracing(belief_db, capsys):
    from worker_bee.tracer import trace_belief

    project_dir = belief_db.parent.parent / "fixture"

    result = run_benchmark(
        "trace_belief",
        lambda: trace_belief(belief_db, "fixture-belief", project_dir=project_dir),
        warmup=1,
        repeat=2,
    )

    assert result.iterations == 2
    assert result.failed == 0
    # trace_belief reports ~tokens on stderr; the harness itself does not bill.
    assert result.cost_stats()["total_tokens"] == 0
    assert "module.py" in capsys.readouterr().err


def test_benchmark_does_not_open_the_database_for_writes(belief_db):
    """The measurement path must not mutate belief state."""
    from worker_bee.tracer import trace_belief

    project_dir = belief_db.parent.parent / "fixture"
    before = sqlite3.connect(str(belief_db)).execute(
        "SELECT COUNT(*), SUM(length(text)) FROM nodes"
    ).fetchone()

    run_benchmark(
        "trace_belief",
        lambda: trace_belief(belief_db, "fixture-belief", project_dir=project_dir),
        warmup=0,
        repeat=2,
    )

    after = sqlite3.connect(str(belief_db)).execute(
        "SELECT COUNT(*), SUM(length(text)) FROM nodes"
    ).fetchone()
    assert after == before
