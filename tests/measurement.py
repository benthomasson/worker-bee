"""Minimal measurement harness for the test suite.

The issue tracker records that ``tests/`` had no warmup, repetition,
benchmark, latency, or metric harness: every test only asserted functional
correctness.  This module supplies the missing primitives so that cost and
quality degradation can actually be *measured* rather than asserted:

* :func:`measure` runs a callable ``warmup`` times (discarded) and then
  ``repeat`` times, returning the per-iteration latency samples.
* :class:`TimingStats` turns those samples into latency statistics
  (mean/median/min/max, standard deviation and a nearest-rank percentile).
* :class:`MetricCollector` accumulates named numeric metrics and can dump a
  JSON report so a run's cost/quality numbers are observable afterwards.

Everything is dependency free (stdlib only) and takes an injectable ``clock``
so the harness itself can be tested deterministically.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

DEFAULT_WARMUP = 1
DEFAULT_REPEAT = 5


def percentile(samples: Iterable[float], pct: float) -> float:
    """Nearest-rank percentile (``pct`` in 0..100) of ``samples``."""
    ordered = sorted(samples)
    if not ordered:
        raise ValueError("percentile() requires at least one sample")
    if not 0.0 <= pct <= 100.0:
        raise ValueError(f"percentile must be between 0 and 100, got {pct}")
    rank = math.ceil(pct / 100.0 * len(ordered)) - 1
    return ordered[min(max(rank, 0), len(ordered) - 1)]


@dataclass(frozen=True)
class TimingStats:
    """Latency samples (seconds) for one repeated measurement."""

    samples: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.samples:
            raise ValueError("TimingStats requires at least one sample")

    @property
    def count(self) -> int:
        return len(self.samples)

    @property
    def total(self) -> float:
        return sum(self.samples)

    @property
    def mean(self) -> float:
        return statistics.fmean(self.samples)

    @property
    def median(self) -> float:
        return statistics.median(self.samples)

    @property
    def minimum(self) -> float:
        return min(self.samples)

    @property
    def maximum(self) -> float:
        return max(self.samples)

    @property
    def stdev(self) -> float:
        return statistics.stdev(self.samples) if self.count > 1 else 0.0

    def p95(self) -> float:
        return percentile(self.samples, 95.0)

    def per_second(self) -> float:
        """Iterations per second implied by ``total`` latency."""
        return self.count / self.total if self.total > 0 else math.inf

    def to_dict(self) -> dict[str, float | int]:
        return {
            "count": self.count,
            "total_seconds": self.total,
            "mean_seconds": self.mean,
            "median_seconds": self.median,
            "min_seconds": self.minimum,
            "max_seconds": self.maximum,
            "p95_seconds": self.p95(),
            "stdev_seconds": self.stdev,
        }


def measure(
    fn: Callable[[], object],
    *,
    warmup: int = DEFAULT_WARMUP,
    repeat: int = DEFAULT_REPEAT,
    clock: Callable[[], float] | None = None,
) -> TimingStats:
    """Time ``fn`` ``repeat`` times after running it ``warmup`` times.

    Warmup iterations absorb one-off costs (imports, encoder caches, page
    faults) so they do not distort the reported latency.  ``clock`` defaults to
    ``time.perf_counter`` and is injectable for deterministic tests.
    """
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if repeat < 1:
        raise ValueError(f"repeat must be >= 1, got {repeat}")
    timer = clock or time.perf_counter

    for _ in range(warmup):
        fn()

    samples: list[float] = []
    for _ in range(repeat):
        start = timer()
        fn()
        samples.append(timer() - start)
    return TimingStats(tuple(samples))


class MetricCollector:
    """Accumulate named numeric metrics for later inspection or reporting."""

    def __init__(self) -> None:
        self._values: dict[str, list[float]] = {}

    def record(self, name: str, value: float) -> None:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError(f"metric {name!r} must be numeric, got {value!r}")
        self._values.setdefault(name, []).append(float(value))

    def increment(self, name: str, amount: float = 1.0) -> None:
        """Add ``amount`` to a running counter metric.

        Each increment is stored as its own sample so that mixing
        ``increment`` with ``record`` on the same name never rewrites samples
        that were already recorded.
        """
        if not isinstance(amount, (int, float)) or isinstance(amount, bool):
            raise TypeError(f"metric {name!r} must be numeric, got {amount!r}")
        self._values.setdefault(name, []).append(float(amount))

    def record_stats(self, name: str, stats: TimingStats) -> None:
        """Record every latency sample so metrics aggregate across benchmarks."""
        for sample in stats.samples:
            self.record(name, sample)

    def values(self, name: str) -> list[float]:
        return list(self._values.get(name, ()))

    def names(self) -> list[str]:
        return sorted(self._values)

    def total(self, name: str) -> float:
        return sum(self._values.get(name, ()))

    def summary(self) -> dict[str, dict[str, float | int]]:
        out: dict[str, dict[str, float | int]] = {}
        for name, values in self._values.items():
            if not values:
                continue
            out[name] = {
                "count": len(values),
                "sum": sum(values),
                "mean": statistics.fmean(values),
                "min": min(values),
                "max": max(values),
                "p95": percentile(values, 95.0),
            }
        return out

    def to_dict(self) -> dict[str, dict[str, float | int]]:
        return {"metrics": self.summary()}

    def write_report(self, path: str | Path) -> Path:
        """Write the metric summary as JSON and return the report path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True))
        return path
