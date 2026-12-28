"""Latency and memory measurement in the current process."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import TracebackType

import numpy as np
import psutil

from ..backends.base import Runner
from ..calibration import Array
from ..config import BenchmarkConfig

_SAMPLE_INTERVAL_S = 0.005


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Measurements for one model. Memory figures are sampled and approximate."""

    provider: str
    iterations: int
    load_ms: float
    first_run_ms: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    runs_per_second: float
    load_rss_delta_bytes: int
    run_rss_delta_bytes: int
    peak_device_bytes: int | None


class _PeakMemory:
    """Highest resident set size above the starting point, sampled by a thread."""

    def __enter__(self) -> _PeakMemory:
        self._process = psutil.Process()
        self._start = self._peak = self._process.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def _sample(self) -> None:
        while not self._stop.wait(_SAMPLE_INTERVAL_S):
            self._peak = max(self._peak, self._process.memory_info().rss)

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._stop.set()
        self._thread.join()
        self._peak = max(self._peak, self._process.memory_info().rss)

    @property
    def delta(self) -> int:
        return int(self._peak - self._start)


@dataclass(slots=True)
class LoadedModel:
    runner: Runner
    load_ms: float
    load_rss: int


def timed_load(loader: Callable[[], Runner]) -> LoadedModel:
    with _PeakMemory() as memory:
        start = time.perf_counter()
        runner = loader()
        elapsed = (time.perf_counter() - start) * 1000
    return LoadedModel(runner, elapsed, memory.delta)


def _run_ms(runner: Runner, inputs: Mapping[str, Array]) -> float:
    start = time.perf_counter()
    runner(inputs)
    return (time.perf_counter() - start) * 1000


def benchmark(
    models: Mapping[str, LoadedModel], inputs: Mapping[str, Array], config: BenchmarkConfig
) -> dict[str, BenchmarkResult]:
    """Time every model on the same inputs, alternating between them each round.

    Alternation spreads thermal and frequency drift over all models instead of penalizing
    whichever runs last. Memory is sampled outside the timed section.
    """
    first: dict[str, float] = {}
    run_rss: dict[str, int] = {}
    for name, model in models.items():
        with _PeakMemory() as memory:
            first[name] = _run_ms(model.runner, inputs)
        run_rss[name] = memory.delta

    samples: dict[str, list[float]] = {name: [] for name in models}
    device_bytes: dict[str, int | None] = {}
    share, remainder = divmod(config.iterations, config.rounds)
    for index in range(config.rounds):
        for name, model in models.items():
            model.runner.reset_peak_memory()
            for _ in range(config.warmup):
                model.runner(inputs)
            for _ in range(share + (index < remainder)):
                samples[name].append(_run_ms(model.runner, inputs))
            device_bytes[name] = model.runner.peak_device_bytes()

    results = {}
    for name, model in models.items():
        times = np.asarray(samples[name])
        results[name] = BenchmarkResult(
            provider=model.runner.provider,
            iterations=len(times),
            load_ms=model.load_ms,
            first_run_ms=first[name],
            mean_ms=float(times.mean()),
            p50_ms=float(np.percentile(times, 50)),
            p95_ms=float(np.percentile(times, 95)),
            runs_per_second=float(1000 / times.mean()),
            load_rss_delta_bytes=model.load_rss,
            run_rss_delta_bytes=run_rss[name],
            peak_device_bytes=device_bytes[name],
        )
    return results
