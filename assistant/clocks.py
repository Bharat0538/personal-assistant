"""Latency clocks: per-stage wall-clock timing with percentile summaries.

The timer is injectable, so tests use a fake, deterministic timer. Stages used
by the orchestrator: `instant`, `recall`, `llm`, `tools`, `turn`.
"""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from typing import Callable, Iterator


class LatencyRecorder:
    def __init__(self, timer: Callable[[], float] = time.perf_counter) -> None:
        self._timer = timer
        self._samples: dict[str, list[float]] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = self._timer()
        try:
            yield
        finally:
            self.record(name, self._timer() - start)

    def record(self, name: str, seconds: float) -> None:
        self._samples.setdefault(name, []).append(float(seconds))

    def percentile(self, name: str, q: float) -> float | None:
        """Nearest-rank percentile in seconds, or None with no samples."""
        values = sorted(self._samples.get(name, []))
        if not values:
            return None
        rank = max(1, math.ceil(q / 100.0 * len(values)))
        return values[rank - 1]

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for name in sorted(self._samples):
            out[name] = {
                "count": float(len(self._samples[name])),
                "p50_ms": round(self.percentile(name, 50) * 1000, 3),  # type: ignore[operator]
                "p95_ms": round(self.percentile(name, 95) * 1000, 3),  # type: ignore[operator]
            }
        return out

    def clear(self) -> None:
        self._samples.clear()
