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
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from statistics import mean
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
        """Latency statistics (seconds) over the measured iterations."""
        durations = self.durations
        if not durations:
            return {"count": 0, "min": 0.0, "max": 0.0, "mean": 0.0, "total": 0.0}
        return {
            "count": len(durations),
            "min": min(durations),
            "max": max(durations),
            "mean": mean(durations),
            "total": sum(durations),
        }

    def cost_stats(self) -> dict:
        """Token and cost totals accumulated over the measured iterations."""
        return {
            "input_tokens": sum(s.input_tokens for s in self.samples),
            "output_tokens": sum(s.output_tokens for s in self.samples),
            "total_tokens": sum(
                s.input_tokens + s.output_tokens for s in self.samples
            ),
            "total_cost_usd": sum(s.total_cost_usd for s in self.samples),
            "calls": sum(s.calls for s in self.samples),
            "usage_unknown_calls": sum(s.usage_unknown_calls for s in self.samples),
        }

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "warmup": self.warmup,
            "repeat": self.repeat,
            "iterations": self.iterations,
            "failed": self.failed,
            "errors": list(self.errors),
            "latency": self.latency_stats(),
            "cost": self.cost_stats(),
            "samples": [s.to_dict() for s in self.samples],
        }

    def summary(self) -> str:
        """Format the aggregated measurement as one human-readable line."""
        latency = self.latency_stats()
        cost = self.cost_stats()
        parts = [
            f"{self.name}: {latency['count']} iteration(s)",
            f"mean {latency['mean'] * 1000.0:.2f} ms",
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
        return " | ".join(parts)


def compare_results(control: BenchmarkResult, treatment: BenchmarkResult) -> dict:
    """Compare a control run against a treatment run of the same operation.

    Returns latency and token deltas (treatment minus control) plus ratios so a
    cost/quality regression can be read directly from a measurement instead of
    from impression. Ratios are ``None`` when the control value is zero.
    """
    control_latency = control.latency_stats()["mean"]
    treatment_latency = treatment.latency_stats()["mean"]
    control_tokens = control.cost_stats()["total_tokens"]
    treatment_tokens = treatment.cost_stats()["total_tokens"]
    return {
        "name": treatment.name,
        "control_iterations": control.iterations,
        "treatment_iterations": treatment.iterations,
        "latency_delta_s": treatment_latency - control_latency,
        "latency_ratio": (
            treatment_latency / control_latency if control_latency else None
        ),
        "tokens_delta": treatment_tokens - control_tokens,
        "tokens_ratio": (
            treatment_tokens / control_tokens if control_tokens else None
        ),
        "cost_delta_usd": (
            treatment.cost_stats()["total_cost_usd"]
            - control.cost_stats()["total_cost_usd"]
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
    iterations, so a single failure cannot hide the rest of the measurements.
    """
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if repeat < 1:
        raise ValueError("repeat must be >= 1")

    for _ in range(warmup):
        func()

    result = BenchmarkResult(name=name, warmup=warmup, repeat=repeat)
    for _ in range(repeat):
        before = get_cost_summary()
        start = timer()
        try:
            func()
        except Exception as exc:  # measurement must survive a failing iteration
            result.errors.append(f"{type(exc).__name__}: {exc}")
            continue
        duration = timer() - start
        after = get_cost_summary()
        result.samples.append(
            BenchmarkSample(
                duration_s=duration,
                input_tokens=after["input_tokens"] - before["input_tokens"],
                output_tokens=after["output_tokens"] - before["output_tokens"],
                total_cost_usd=after["total_cost_usd"] - before["total_cost_usd"],
                calls=after["calls"] - before["calls"],
                usage_unknown_calls=(
                    after["usage_unknown_calls"] - before["usage_unknown_calls"]
                ),
            )
        )

    return result
