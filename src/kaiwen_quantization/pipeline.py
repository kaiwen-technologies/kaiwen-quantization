"""The workflow behind the CLI, the Python API and the notebooks."""

from __future__ import annotations

import shutil
import tempfile
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import psutil

from . import __version__, capabilities
from .adapters import ModelAdapter, OnnxModel
from .artifacts import (
    MANIFEST,
    MANIFEST_VERSION,
    inventory,
    jsonable,
    read_manifest,
    require_free_space,
    staged_directory,
    verify_files,
    write_checksums,
    write_json,
)
from .backends import Runner, get_backend
from .backends.base import Baseline
from .calibration import Array, Tensors
from .config import Device, RunConfig
from .errors import ConfigError, UnsupportedError, ValidationError
from .evaluation.benchmark import BenchmarkResult, LoadedModel, benchmark, timed_load
from .evaluation.gates import (
    GateResult,
    Measurements,
    Status,
    checked_metrics,
    evaluate_gates,
    overall_status,
)
from .evaluation.metrics import sqnr_db
from .inspection import environment
from .reporting import auto_markdown, run_markdown

REPORT_JSON = "report.json"
REPORT_MD = "report.md"
_STREAMING_STEPS = 4


@dataclass(frozen=True, slots=True)
class RunResult:
    """Outcome of ``quantize``. ``status`` is passed, failed or unverified."""

    directory: Path
    status: Status
    report: dict[str, Any]
    manifest: dict[str, Any]


@dataclass(frozen=True, slots=True)
class AutoResult:
    """Outcome of ``auto``. ``winner`` is None when no candidate passed every gate."""

    directory: Path
    winner: str | None
    report: dict[str, Any]


# --- Structural validation -------------------------------------------------------------------


def check_contract(baseline: Runner, candidate: Runner) -> None:
    """Require identical input and output names, dtypes and static dimensions."""
    for kind in ("inputs", "outputs"):
        expected, actual = getattr(baseline, kind), getattr(candidate, kind)
        if list(expected) != list(actual):
            raise ValidationError(f"{kind} changed: {list(expected)} became {list(actual)}")
        for name, before in expected.items():
            after = actual[name]
            static = len(before.shape) == len(after.shape) and all(
                a == b or not (isinstance(a, int) and isinstance(b, int))
                for a, b in zip(before.shape, after.shape, strict=True)
            )
            if before.dtype != after.dtype or not static:
                raise ValidationError(f"{kind[:-1]} {name!r} changed: {before} became {after}")


def _next_inputs(
    inputs: Mapping[str, Array], outputs: Mapping[str, Array], state: Mapping[str, str]
) -> Tensors:
    following = dict(inputs)
    for source, target in state.items():
        if source not in outputs or target not in inputs:
            raise ConfigError(f"state mapping {source!r} -> {target!r} names an unknown tensor")
        before, after = inputs[target], outputs[source]
        if before.shape != after.shape or before.dtype != after.dtype:
            raise ValidationError(
                f"streaming state {source!r} {after.dtype}{after.shape} does not fit input "
                f"{target!r} {before.dtype}{before.shape}"
            )
        following[target] = after
    return following


def structural_check(
    baseline: Runner, candidate: Runner, inputs: Mapping[str, Array], state: Mapping[str, str]
) -> dict[str, Any]:
    """Compare interfaces and outputs. Streaming models also carry their state for some steps."""
    check_contract(baseline, candidate)
    steps = _STREAMING_STEPS if state else 1
    reference, quantized = dict(inputs), dict(inputs)
    pairs: dict[str, tuple[list[Array], list[Array]]] = {}
    for step in range(steps):
        expected, actual = baseline(reference), candidate(quantized)
        for name, before in expected.items():
            after = actual[name]
            if before.shape != after.shape or before.dtype != after.dtype:
                raise ValidationError(
                    f"output {name!r} changed from {before.dtype}{before.shape} "
                    f"to {after.dtype}{after.shape}"
                )
            if not np.issubdtype(before.dtype, np.floating):
                continue
            if np.isfinite(before).all() and not np.isfinite(after).all():
                raise ValidationError(f"output {name!r} has NaN or infinity at step {step}")
            left, right = pairs.setdefault(name, ([], []))
            left.append(before.ravel())
            right.append(after.ravel())
        if state:
            reference = _next_inputs(reference, expected, state)
            quantized = _next_inputs(quantized, actual, state)
    outputs = {}
    for name, (left, right) in pairs.items():
        before, after = np.concatenate(left), np.concatenate(right)
        if before.size == 0:
            continue
        error = np.abs(before.astype(np.float64) - after.astype(np.float64))
        outputs[name] = {"sqnr_db": sqnr_db(before, after), "max_abs_error": float(error.max())}
    worst = min((entry["sqnr_db"] for entry in outputs.values()), default=float("inf"))
    return {"steps": steps, "worst_sqnr_db": worst, "outputs": outputs}


# --- Shared measurement ----------------------------------------------------------------------


@contextmanager
def _threads(framework: str, count: int | None) -> Iterator[None]:
    """Apply the thread limit to PyTorch for one run. ONNX Runtime takes it per session."""
    if framework != "pytorch" or count is None:
        yield
        return
    import torch

    previous = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@dataclass(slots=True)
class _Subject:
    """One side of a comparison."""

    model: LoadedModel
    size_bytes: int
    metrics: dict[str, float] | None


def _measure(
    baseline: _Subject,
    candidate: _Subject,
    *,
    coverage: float,
    inputs: Mapping[str, Array],
    inputs_origin: str,
    state: Mapping[str, str],
    config: RunConfig,
) -> dict[str, Any]:
    fidelity = structural_check(baseline.model.runner, candidate.model.runner, inputs, state)
    timings: dict[str, BenchmarkResult] = benchmark(
        {"baseline": baseline.model, "candidate": candidate.model}, inputs, config.benchmark
    )
    before, after = timings["baseline"], timings["candidate"]
    gates: list[GateResult] = evaluate_gates(
        config.gates,
        Measurements(
            size_bytes=candidate.size_bytes,
            baseline_size_bytes=baseline.size_bytes,
            coverage=coverage,
            sqnr_db=fidelity["worst_sqnr_db"],
            p50_ms=after.p50_ms,
            baseline_p50_ms=before.p50_ms,
            metrics=candidate.metrics,
            baseline_metrics=baseline.metrics,
        ),
    )
    return {
        "status": overall_status(gates),
        "structure": "passed",
        "size": {
            "baseline_bytes": baseline.size_bytes,
            "candidate_bytes": candidate.size_bytes,
            "ratio": candidate.size_bytes / baseline.size_bytes,
        },
        "coverage": coverage,
        "fidelity": {"inputs": inputs_origin, **fidelity},
        "benchmark": {
            "baseline": before,
            "candidate": after,
            "p50_ratio": after.p50_ms / before.p50_ms,
        },
        "metrics": {"baseline": baseline.metrics, "candidate": candidate.metrics},
        "gates": gates,
    }


def _check_options(method: str, config: RunConfig) -> None:
    if not method.startswith("onnx-") and (config.per_channel or config.reduce_range):
        raise ConfigError(f"per_channel and reduce_range do not apply to {method}")


class _Session:
    """A checked baseline that one or more candidates are compared against."""

    def __init__(self, adapter: ModelAdapter, config: RunConfig, workdir: Path) -> None:
        self.adapter = adapter
        self.config = config
        self.backend = get_backend(adapter.framework)
        ids = adapter.data_ids
        if ids.get("calibration") and ids.get("calibration") == ids.get("evaluation"):
            raise ConfigError("calibration and evaluation must use different data")
        self.baseline: Baseline = self.backend.baseline(adapter, config, workdir)
        self.inputs, self.inputs_origin = self.backend.example_inputs(adapter)
        model = timed_load(self.baseline.load)
        metrics = checked_metrics(adapter.evaluate(model.runner))
        self.subject = _Subject(model, self.baseline.size_bytes, metrics)

    def run(self, method: str, directory: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        """Quantize into ``directory``, reload, measure and describe the result."""
        _check_options(method, self.config)
        config = replace(self.config, method=method)
        files = self.backend.quantize(self.adapter, self.baseline, method, config, directory)
        weights = inventory(directory)
        size = sum(entry["bytes"] for entry in weights.values())
        path = directory / files.primary
        loaded = timed_load(lambda: self.backend.load(self.adapter, method, path, config))
        try:
            metrics = checked_metrics(self.adapter.evaluate(loaded.runner))
            report = _measure(
                self.subject,
                _Subject(loaded, size, metrics),
                coverage=files.coverage,
                inputs=self.inputs,
                inputs_origin=self.inputs_origin,
                state=self.adapter.state,
                config=config,
            )
            interface = {"inputs": loaded.runner.inputs, "outputs": loaded.runner.outputs}
            provider = loaded.runner.provider
        finally:
            loaded.runner.close()
        report = jsonable(
            {"model": self.adapter.name, "method": method, "device": config.device, **report}
        )
        spec = capabilities.get_method(method)
        manifest = {
            "manifest_version": MANIFEST_VERSION,
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "tool_version": __version__,
            "status": report["status"],
            "model": {"name": self.adapter.name, "source_sha256": self.baseline.source_id},
            "method": method,
            "framework": spec.framework,
            "precision": spec.precision,
            "support": spec.devices[config.device],
            "device": config.device,
            "provider": provider,
            "backend": self.backend.versions(),
            "model_file": files.primary,
            "files": weights,
            "coverage": files.coverage,
            "quantization": files.details,
            "interface": interface,
            "example_shapes": {name: value.shape for name, value in self.inputs.items()},
            "state": self.adapter.state,
            "data": self.adapter.data_ids,
            "config": config.to_dict(),
            "metrics": report["metrics"],
            "environment": environment(gpus=config.device == "cuda"),
        }
        return report, jsonable(manifest)

    def close(self) -> None:
        self.subject.model.runner.close()


@contextmanager
def _session(adapter: ModelAdapter, config: RunConfig) -> Iterator[_Session]:
    with (
        _threads(adapter.framework, config.threads),
        tempfile.TemporaryDirectory(prefix="kquant-") as workdir,
    ):
        session = _Session(adapter, config, Path(workdir))
        try:
            yield session
        finally:
            session.close()


def _finish(directory: Path, report: dict[str, Any], manifest: dict[str, Any]) -> None:
    write_json(directory / REPORT_JSON, report)
    (directory / REPORT_MD).write_text(
        run_markdown(report, manifest), encoding="utf-8", newline="\n"
    )
    write_json(directory / MANIFEST, manifest)
    write_checksums(directory)


# --- Public functions ------------------------------------------------------------------------


def inspect(adapter: ModelAdapter) -> dict[str, Any]:
    """Describe a model: interface, parameters, operators and quantizable layers."""
    result: dict[str, Any] = jsonable(get_backend(adapter.framework).inspect(adapter))
    return result


def plan(adapter: ModelAdapter, config: RunConfig) -> dict[str, Any]:
    """Resolve a run without writing anything."""
    method = capabilities.get_method(config.method)
    capability = capabilities.require(method.name, config.device, adapter.framework)
    _check_options(method.name, config)
    if method.needs_calibration and adapter.calibration_batches() is None:
        raise ConfigError(f"{method.name} needs calibration data")
    details = get_backend(adapter.framework).plan(adapter, method.name, config)
    result: dict[str, Any] = jsonable(
        {
            "model": adapter.name,
            "method": method.name,
            "precision": method.precision,
            "device": config.device,
            "support": capability.support,
            "targets": details.targets,
            "excluded": details.excluded,
            "estimated_bytes": details.estimated_bytes,
            "quality_gates": sorted(config.gates.metrics),
            "config": replace(config, method=method.name).to_dict(),
        }
    )
    return result


def quantize(adapter: ModelAdapter, config: RunConfig, output: str | Path) -> RunResult:
    """Quantize, save, reload, compare with the baseline and publish an artifact directory.

    The directory is written even when a gate fails, with ``status`` recording the outcome.
    Structural failures raise and publish nothing.
    """
    output = Path(output)
    method = capabilities.get_method(config.method).name
    capabilities.require(method, config.device, adapter.framework)
    with staged_directory(output) as staging:
        with _session(adapter, config) as session:
            require_free_space(output.parent, 2 * session.baseline.size_bytes)
            report, manifest = session.run(method, staging)
        _finish(staging, report, manifest)
    return RunResult(output, report["status"], report, manifest)


def _candidates(adapter: ModelAdapter, config: RunConfig) -> list[str]:
    if config.auto.candidates:
        names = list(dict.fromkeys(config.auto.candidates))
        for name in names:
            capabilities.get_method(name)
    else:
        names = [m.name for m in capabilities.METHODS.values() if m.framework == adapter.framework]
        if adapter.calibration_batches() is None:
            names = [name for name in names if not capabilities.METHODS[name].needs_calibration]
    if len(names) > config.auto.max_candidates:
        raise ConfigError(
            f"{len(names)} candidates exceed auto.max_candidates = {config.auto.max_candidates}"
        )
    return names


def auto(adapter: ModelAdapter, config: RunConfig, output: str | Path) -> AutoResult:
    """Try a bounded list of methods and publish the best one that passes every gate.

    The time budget is checked between candidates: a running candidate is not interrupted.
    """
    if config.method is not None:
        raise ConfigError("auto chooses the method; remove it or use quantize")
    if not config.gates.metrics:
        raise ConfigError(
            "auto needs at least one [gates.metrics] limit: without a task metric every "
            "candidate stays unverified and none can win"
        )
    output = Path(output)
    names = _candidates(adapter, config)
    started = time.monotonic()
    entries: list[dict[str, Any]] = []
    results: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    with staged_directory(output) as staging:
        with _session(adapter, config) as session:
            size = session.baseline.size_bytes
            require_free_space(output.parent, (1 + len(names)) * size)
            for name in names:
                entry: dict[str, Any] = {"method": name}
                entries.append(entry)
                elapsed = time.monotonic() - started
                if elapsed >= config.auto.time_budget_s:
                    entry |= {"outcome": "skipped", "reason": "time budget exhausted"}
                    continue
                if psutil.virtual_memory().available < 3 * size:
                    entry |= {"outcome": "skipped", "reason": "not enough free memory"}
                    continue
                directory = staging / name
                directory.mkdir()
                begin = time.monotonic()
                try:
                    capabilities.require(name, config.device, adapter.framework)
                    results[name] = session.run(name, directory)
                    report = results[name][0]
                    entry |= {"outcome": report["status"], "report": report}
                except Exception as exc:  # user evaluators may raise anything; record and go on
                    entry |= {"outcome": "error", "reason": f"{type(exc).__name__}: {exc}"}
                entry["seconds"] = round(time.monotonic() - begin, 3)

        passed = {name: r for name, (r, _) in results.items() if r["status"] == "passed"}
        winner = min(
            passed,
            key=lambda name: (
                passed[name]["size"]["candidate_bytes"]
                if config.auto.objective == "size"
                else passed[name]["benchmark"]["candidate"]["p50_ms"]
            ),
            default=None,
        )
        for name in names:
            if name != winner:
                shutil.rmtree(staging / name, ignore_errors=True)
        if winner is not None:
            _finish(staging / winner, *results[winner])
        report = jsonable(
            {
                "model": adapter.name,
                "objective": config.auto.objective,
                "winner": winner,
                "seconds": round(time.monotonic() - started, 3),
                "candidates": entries,
                "config": config.to_dict(),
                "environment": environment(gpus=config.device == "cuda"),
            }
        )
        write_json(staging / REPORT_JSON, report)
        (staging / REPORT_MD).write_text(auto_markdown(report), encoding="utf-8", newline="\n")
    return AutoResult(output, winner, report)


def benchmark_model(adapter: ModelAdapter, config: RunConfig) -> dict[str, Any]:
    """Measure one unmodified model."""
    with _session(adapter, config) as session:
        timings = benchmark({"model": session.subject.model}, session.inputs, config.benchmark)
        result: dict[str, Any] = jsonable(
            {
                "model": adapter.name,
                "device": config.device,
                "inputs": session.inputs_origin,
                "size_bytes": session.baseline.size_bytes,
                "benchmark": timings["model"],
                "metrics": session.subject.metrics,
                "environment": environment(gpus=config.device == "cuda"),
            }
        )
        return result


def load(
    directory: str | Path,
    adapter: ModelAdapter | None = None,
    *,
    device: str | None = None,
    threads: int | None = None,
) -> Runner:
    """Verify an artifact's checksums and load it for inference.

    PyTorch artifacts contain weights only, so they also need the adapter that built the model.
    """
    directory = Path(directory)
    manifest = verify_files(directory)
    method = capabilities.get_method(manifest.get("method"))
    if adapter is not None and adapter.framework != method.framework:
        raise UnsupportedError(f"{method.name} needs a {method.framework} adapter")
    config = RunConfig(device=cast(Device, device or manifest["device"]), threads=threads)
    capabilities.require(method.name, config.device, method.framework)
    path = directory / manifest["model_file"]
    return get_backend(method.framework).load(adapter, method.name, path, config)


def compare(
    baseline: ModelAdapter, candidate: ModelAdapter | str | Path, config: RunConfig
) -> dict[str, Any]:
    """Compare a baseline with another model or an artifact directory, applying the gates."""
    with _session(baseline, config) as session, tempfile.TemporaryDirectory() as workdir:
        coverage = 0.0
        if isinstance(candidate, ModelAdapter):
            if candidate.framework != baseline.framework:
                raise UnsupportedError("compare needs two models of the same framework")
            other = session.backend.baseline(candidate, config, Path(workdir))
            size, name = other.size_bytes, candidate.name
            loader = other.load
        else:
            directory = Path(candidate)
            manifest = read_manifest(directory)
            size = sum(entry["bytes"] for entry in manifest["files"].values())
            name, coverage = manifest["method"], manifest["coverage"]

            def loader() -> Runner:
                return load(directory, baseline, device=config.device, threads=config.threads)

        loaded = timed_load(loader)
        try:
            metrics = checked_metrics(baseline.evaluate(loaded.runner))
            report = _measure(
                session.subject,
                _Subject(loaded, size, metrics),
                coverage=coverage,
                inputs=session.inputs,
                inputs_origin=session.inputs_origin,
                state=baseline.state,
                config=config,
            )
        finally:
            loaded.runner.close()
    result: dict[str, Any] = jsonable(
        {"model": baseline.name, "method": name, "device": config.device, **report}
    )
    return result


def verify(directory: str | Path, adapter: ModelAdapter | None = None) -> dict[str, Any]:
    """Check an artifact's files, then reload it and run one inference where possible."""
    directory = Path(directory)
    manifest = verify_files(directory)
    method = capabilities.get_method(manifest.get("method"))
    result = {"method": method.name, "status": manifest["status"], "files": "passed"}
    if adapter is None and method.framework == "pytorch":
        return {**result, "inference": "not run: PyTorch artifacts need their adapter"}
    source = adapter or OnnxModel(
        directory / manifest["model_file"], shapes=manifest["example_shapes"]
    )
    inputs, _ = get_backend(method.framework).example_inputs(source)
    runner = load(directory, adapter)
    try:
        outputs = runner(inputs)
    finally:
        runner.close()
    for name, value in outputs.items():
        if np.issubdtype(value.dtype, np.floating) and not np.isfinite(value).all():
            raise ValidationError(f"output {name!r} has NaN or infinity")
    return {**result, "inference": "passed"}


__all__ = [
    "AutoResult", "RunResult", "auto", "benchmark_model", "compare",
    "inspect", "load", "plan", "quantize", "verify",
]  # fmt: skip
