"""Minimal benchmark harness for latency and cost/token measurement.

The harness is intentionally small and dependency-free so tests can measure
worker-bee operations (token counting, tracing, belief queries, dispatch) with
a warmup phase, repeated timed iterations, and the token/cost delta that each
iteration produced via :mod:`worker_bee.llm`.

Usage::

    from worker_bee.benchmark import run_benchmark

    result = run_benchmark("count_tokens", lambda: count_tokens(text))
    print(result.summary())

Only the measured (post-warmup) iterations contribute to the statistics.
Token/cost deltas are attributed per iteration while the iteration runs, so a
failing iteration still reports (and costs) the model calls it made.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from statistics import mean, median, pstdev
from typing import Callable

from worker_bee.llm import get_cost_summary

DEFAULT_WARMUP = 1
DEFAULT_REPEAT = 5


@dataclass
class BenchmarkSample:
    """One measured iteration of a benchmarked callable."""

    duration_s: float
    input_tokens: int = 0
    output_tokens: int = 0
    total_cost_usd: float = 0.0
    calls: int = 0
    usage_unknown_calls: int = 0

    @property
    def duration_ms(self) -> float:
        return self.duration_s * 1000.0

    def to_dict(self) -> dict:
        return {
            "duration_s": self.duration_s,
            "duration_ms": self.duration_ms,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_cost_usd": self.total_cost_usd,
            "calls": self.calls,
            "usage_unknown_calls": self.usage_unknown_calls,
        }


@dataclass
class BenchmarkResult:
    """Aggregate results of a benchmark run."""

    name: str
    warmup: int
    repeat: int
    samples: list[BenchmarkSample] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    failed_samples: list[BenchmarkSample] = field(default_factory=list)
    warmup_errors: list[str] = field(default_factory=list)

    @property
    def iterations(self) -> int:
        """Number of measured iterations that completed successfully."""
        return len(self.samples)

    @property
    def failed(self) -> int:
        """Number of measured iterations that raised an exception."""
        return len(self.errors)

    @property
    def durations(self) -> list[float]:
        return [s.duration_s for s in self.samples]

    def latency_stats(self) -> dict:
        """Latency statistics (seconds) over the successful iterations."""
        durations = self.durations
        if not durations:
            return {
                "count": 0,
                "min": 0.0,
                "max": 0.0,
                "mean": 0.0,
                "median": 0.0,
                "stdev": 0.0,
                "total": 0.0,
            }
        return {
            "count": len(durations),
            "min": min(durations),
            "max": max(durations),
            "mean": mean(durations),
            "median": median(durations),
            # Population stdev: a benchmark run is the whole population of
            # interest, and it needs no samples to be defined.
            "stdev": pstdev(durations),
            "total": sum(durations),
        }

    def _all_samples(self) -> list[BenchmarkSample]:
        """Successful and failed samples; failures still consumed tokens."""
        return [*self.samples, *self.failed_samples]

    def cost_stats(self) -> dict:
        """Token and cost totals accumulated over the measured iterations.

        Failed iterations are included: the model calls they made were billed
        even though they did not produce a usable latency measurement.
        """
        samples = self._all_samples()
        return {
            "input_tokens": sum(s.input_tokens for s in samples),
            "output_tokens": sum(s.output_tokens for s in samples),
            "total_tokens": sum(
                s.input_tokens + s.output_tokens for s in samples
            ),
            "total_cost_usd": sum(s.total_cost_usd for s in samples),
            "calls": sum(s.calls for s in samples),
            "usage_unknown_calls": sum(s.usage_unknown_calls for s in samples),
        }

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "warmup": self.warmup,
            "repeat": self.repeat,
            "iterations": self.iterations,
            "failed": self.failed,
            "errors": list(self.errors),
            "warmup_errors": list(self.warmup_errors),
            "latency": self.latency_stats(),
            "cost": self.cost_stats(),
            "samples": [s.to_dict() for s in self.samples],
            "failed_samples": [s.to_dict() for s in self.failed_samples],
        }

    def summary(self) -> str:
        """Format the aggregated measurement as one human-readable line."""
        latency = self.latency_stats()
        cost = self.cost_stats()
        parts = [
            f"{self.name}: {latency['count']} iteration(s)",
            f"mean {latency['mean'] * 1000.0:.2f} ms",
            f"median {latency['median'] * 1000.0:.2f} ms",
            f"stdev {latency['stdev'] * 1000.0:.2f} ms",
            f"min {latency['min'] * 1000.0:.2f} ms",
            f"max {latency['max'] * 1000.0:.2f} ms",
            f"{cost['total_tokens']:,} tokens",
        ]
        if cost["total_cost_usd"] > 0:
            parts.append(f"${cost['total_cost_usd']:.4f}")
        if cost["usage_unknown_calls"]:
            parts.append(f"{cost['usage_unknown_calls']} call(s) with unknown usage")
        if self.failed:
            parts.append(f"{self.failed} failed iteration(s)")
        if self.warmup_errors:
            parts.append(f"{len(self.warmup_errors)} warmup failure(s)")
        return " | ".join(parts)


def compare_results(control: BenchmarkResult, treatment: BenchmarkResult) -> dict:
    """Compare a control run against a treatment run of the same operation.

    Returns latency and token deltas (treatment minus control) plus ratios so a
    cost/quality regression can be read directly from a measurement instead of
    from impression. Ratios are ``None`` when the control value is zero.

    The comparison is only meaningful when both runs measured ``name`` and at
    least one iteration completed on each side. When that does not hold the
    deltas and ratios are ``None`` (rather than numbers computed from empty
    statistics) and a human-readable reason is appended to ``warnings``.
    """
    warnings: list[str] = []
    if control.name != treatment.name:
        warnings.append(
            f"compared different operations: control={control.name!r}, "
            f"treatment={treatment.name!r}"
        )
    if not control.iterations:
        warnings.append("control run has no successful iterations")
    if not treatment.iterations:
        warnings.append("treatment run has no successful iterations")

    comparable = not warnings
    control_latency = control.latency_stats()["mean"]
    treatment_latency = treatment.latency_stats()["mean"]
    control_tokens = control.cost_stats()["total_tokens"]
    treatment_tokens = treatment.cost_stats()["total_tokens"]
    return {
        "name": treatment.name,
        "control_name": control.name,
        "treatment_name": treatment.name,
        "names_match": control.name == treatment.name,
        "comparable": comparable,
        "warnings": warnings,
        "control_iterations": control.iterations,
        "treatment_iterations": treatment.iterations,
        "control_failed": control.failed,
        "treatment_failed": treatment.failed,
        "latency_delta_s": (
            treatment_latency - control_latency if comparable else None
        ),
        "latency_ratio": (
            treatment_latency / control_latency
            if comparable and control_latency
            else None
        ),
        "tokens_delta": treatment_tokens - control_tokens if comparable else None,
        "tokens_ratio": (
            treatment_tokens / control_tokens
            if comparable and control_tokens
            else None
        ),
        "cost_delta_usd": (
            treatment.cost_stats()["total_cost_usd"]
            - control.cost_stats()["total_cost_usd"]
            if comparable
            else None
        ),
    }


def run_benchmark(
    name: str,
    func: Callable[[], object],
    *,
    warmup: int = DEFAULT_WARMUP,
    repeat: int = DEFAULT_REPEAT,
    timer: Callable[[], float] = time.perf_counter,
) -> BenchmarkResult:
    """Run ``func`` ``warmup`` times untimed, then ``repeat`` times timed.

    Latency comes from ``timer``. Token and cost deltas are read from the
    global LLM cost tracker, so any model call made inside ``func`` is
    attributed to the iteration that made it. An exception in a measured
    iteration is recorded in ``errors`` and does not abort the remaining
    iterations, so a single failure cannot hide the rest of the measurements;
    its token/cost delta is still recorded in ``failed_samples`` so cost is
    never under-reported. A warmup exception is recorded in ``warmup_errors``
    and the measured iterations still run.

    Each iteration reads ``timer`` exactly twice (start and end), even when
    ``func`` raises, so read counts stay symmetric across iterations. Timer
    failures are harness failures, not benchmarked-function failures, so they
    propagate instead of being recorded in ``errors``.

    Attribution uses the process-global tracker exposed by
    :func:`worker_bee.llm.get_cost_summary`, mirroring how the rest of
    worker-bee bills. A model call made from another thread while an iteration
    is in flight is therefore attributed to that iteration.
    """
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if repeat < 1:
        raise ValueError("repeat must be >= 1")

    result = BenchmarkResult(name=name, warmup=warmup, repeat=repeat)
    for _ in range(warmup):
        try:
            func()
        except Exception as exc:  # warmup failure must not lose the run
            result.warmup_errors.append(f"{type(exc).__name__}: {exc}")

    for _ in range(repeat):
        before = get_cost_summary()
        start = timer()
        error: str | None = None
        try:
            func()
        except Exception as exc:  # measurement must survive a failing iteration
            error = f"{type(exc).__name__}: {exc}"
        duration = timer() - start
        after = get_cost_summary()
        sample = BenchmarkSample(
            duration_s=duration,
            input_tokens=after["input_tokens"] - before["input_tokens"],
            output_tokens=after["output_tokens"] - before["output_tokens"],
            total_cost_usd=after["total_cost_usd"] - before["total_cost_usd"],
            calls=after["calls"] - before["calls"],
            usage_unknown_calls=(
                after["usage_unknown_calls"] - before["usage_unknown_calls"]
            ),
        )
        if error is None:
            result.samples.append(sample)
        else:
            result.errors.append(error)
            result.failed_samples.append(sample)

    return result
