"""Typed run configuration and strict TOML loading."""

from __future__ import annotations

import dataclasses
import math
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

from .errors import ConfigError

SCHEMA_VERSION = 1

Device = Literal["cpu", "cuda"]
CalibrationMethod = Literal["minmax", "entropy", "percentile"]
Objective = Literal["size", "latency"]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _check_limit(name: str, value: float | None, *, minimum: float | None = None) -> None:
    if value is None:
        return
    _require(math.isfinite(value), f"{name} must be a finite number")
    if minimum is not None:
        _require(value >= minimum, f"{name} must be >= {minimum:g}, got {value:g}")


@dataclass(frozen=True, slots=True)
class CalibrationConfig:
    """How activation ranges are collected for static quantization."""

    method: CalibrationMethod = "minmax"
    max_batches: int = 128

    def __post_init__(self) -> None:
        _require(
            self.method in ("minmax", "entropy", "percentile"),
            f"calibration.method must be minmax, entropy or percentile, got {self.method!r}",
        )
        _require(self.max_batches >= 1, "calibration.max_batches must be >= 1")


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Latency measurement settings. Rounds alternate between the compared models."""

    warmup: int = 5
    iterations: int = 50
    rounds: int = 2

    def __post_init__(self) -> None:
        _require(self.warmup >= 0, "benchmark.warmup must be >= 0")
        _require(self.rounds >= 1, "benchmark.rounds must be >= 1")
        _require(self.iterations >= self.rounds, "benchmark.iterations must be >= rounds")


@dataclass(frozen=True, slots=True)
class MetricGate:
    """Limits for one task metric. Increases and decreases are relative to the baseline."""

    max_increase: float | None = None
    max_decrease: float | None = None
    min: float | None = None
    max: float | None = None

    def __post_init__(self) -> None:
        limits = (self.max_increase, self.max_decrease, self.min, self.max)
        _require(any(v is not None for v in limits), "a metric gate needs at least one limit")
        _check_limit("max_increase", self.max_increase, minimum=0)
        _check_limit("max_decrease", self.max_decrease, minimum=0)
        _check_limit("min", self.min)
        _check_limit("max", self.max)


@dataclass(frozen=True, slots=True)
class GateConfig:
    """Acceptance limits. There are no default thresholds: every limit is explicit."""

    max_size_mb: float | None = None
    max_size_ratio: float | None = None
    min_coverage: float | None = None
    min_sqnr_db: float | None = None
    max_latency_ratio: float | None = None
    metrics: Mapping[str, MetricGate] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("max_size_mb", "max_size_ratio", "min_coverage", "max_latency_ratio"):
            _check_limit(f"gates.{name}", getattr(self, name), minimum=0)
        _check_limit("gates.min_sqnr_db", self.min_sqnr_db)


@dataclass(frozen=True, slots=True)
class AutoConfig:
    """Bounds for the automatic search over implemented methods."""

    candidates: tuple[str, ...] = ()
    max_candidates: int = 4
    time_budget_s: float = 900.0
    objective: Objective = "size"

    def __post_init__(self) -> None:
        _require(1 <= self.max_candidates <= 16, "auto.max_candidates must be between 1 and 16")
        _check_limit("auto.time_budget_s", self.time_budget_s, minimum=0)
        _require(
            self.objective in ("size", "latency"),
            f"auto.objective must be size or latency, got {self.objective!r}",
        )


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Everything that determines a quantization run except the model itself."""

    method: str | None = None
    device: Device = "cpu"
    threads: int | None = None
    exclude: tuple[str, ...] = ()
    per_channel: bool = False
    reduce_range: bool = False
    optimize_graph: bool = True
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    gates: GateConfig = field(default_factory=GateConfig)
    auto: AutoConfig = field(default_factory=AutoConfig)

    def __post_init__(self) -> None:
        _require(self.device in ("cpu", "cuda"), f"device must be cpu or cuda, got {self.device!r}")
        _require(self.threads is None or self.threads >= 1, "threads must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True, slots=True)
class SourceConfig:
    """Model and data references read from a configuration file."""

    path: Path | None = None
    factory: str | None = None
    shapes: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    state: Mapping[str, str] = field(default_factory=dict)
    calibration_data: Path | None = None
    calibration_batch_size: int = 1
    evaluation_data: Path | None = None
    evaluation_batch_size: int = 1
    evaluation_labels: str = "labels"
    evaluation_output: str | None = None
    evaluator: str | None = None

    def __post_init__(self) -> None:
        _require(
            (self.path is None) != (self.factory is None),
            "[model] needs exactly one of 'path' (ONNX) or 'factory' (Python)",
        )
        _require(
            self.evaluation_data is None or self.evaluator is None,
            "[evaluation] accepts 'data' or 'evaluator', not both",
        )
        _require(self.calibration_batch_size >= 1, "calibration.batch_size must be >= 1")
        _require(self.evaluation_batch_size >= 1, "evaluation.batch_size must be >= 1")

    @property
    def references_code(self) -> bool:
        return self.factory is not None or self.evaluator is not None


@dataclass(frozen=True, slots=True)
class FileConfig:
    source: SourceConfig
    run: RunConfig
    output: Path | None = None


T = TypeVar("T")

_NUMBER = (int, float)
_SCALARS: dict[str, tuple[type, ...]] = {
    "bool": (bool,),
    "int": (int,),
    "float": _NUMBER,
    "str": (str,),
    "None": (type(None),),
}


def _check_type(where: str, annotation: str, value: Any) -> None:
    allowed: list[type] = []
    for part in annotation.split("|"):
        allowed.extend(_SCALARS.get(part.strip(), ()))
    if not set(allowed) - {type(None)}:
        return
    # bool is an int subclass; TOML keeps them distinct, so do we.
    if (isinstance(value, bool) and bool not in allowed) or not isinstance(value, tuple(allowed)):
        raise ConfigError(f"{where} must be {annotation}, got {type(value).__name__}")


def _build(cls: type[T], table: Mapping[str, Any], where: str) -> T:
    fields = {f.name: f for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = sorted(set(table) - set(fields))
    _require(not unknown, f"unknown key(s) in {where}: {', '.join(unknown)}")
    for key, value in table.items():
        _check_type(f"{where}.{key}", str(fields[key].type), value)
    return cls(**table)


def _table(data: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name, {})
    _require(isinstance(value, dict), f"[{name}] must be a table")
    return dict(value)


def _strings(value: Any, where: str) -> tuple[str, ...]:
    _require(
        isinstance(value, list) and all(isinstance(v, str) for v in value),
        f"{where} must be a list of strings",
    )
    return tuple(value)


def _string(table: dict[str, Any], key: str, where: str) -> str | None:
    value = table.pop(key, None)
    if value is not None and not isinstance(value, str):
        raise ConfigError(f"{where}.{key} must be a string")
    return value


def _reference(value: str | None, base: Path) -> str | None:
    """Anchor a ``file.py:name`` reference to the configuration file's directory."""
    if value is None:
        return None
    target, _, attribute = value.rpartition(":")
    return f"{os.path.normpath(base / target)}:{attribute}" if target.endswith(".py") else value


def load_config(path: str | Path) -> FileConfig:
    """Read a TOML file. Relative paths resolve against the file's directory."""
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc.strerror}") from exc
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc

    version = data.pop("schema_version", None)
    _require(
        version == SCHEMA_VERSION,
        f"schema_version must be {SCHEMA_VERSION}, got {version!r}",
    )
    known = {
        "model", "quantization", "calibration", "evaluation",
        "benchmark", "gates", "auto", "runtime", "output",
    }  # fmt: skip
    unknown = sorted(set(data) - known)
    _require(not unknown, f"unknown table(s): {', '.join(unknown)}")
    # normpath keeps "recipes/../outputs" out of messages without following symlinks.
    base = path.resolve().parent

    def anchored(value: str | None) -> Path | None:
        return Path(os.path.normpath(base / value)) if value else None

    model = _table(data, "model")
    calibration = _table(data, "calibration")
    evaluation = _table(data, "evaluation")
    model_path = _string(model, "path", "model")
    calibration_data = _string(calibration, "data", "calibration")
    evaluation_data = _string(evaluation, "data", "evaluation")
    shapes = {}
    for name, dims in _table(model, "shapes").items():
        valid = isinstance(dims, list) and all(type(d) is int and d >= 1 for d in dims)
        _require(valid, f"model.shapes.{name} must be a list of positive integers")
        shapes[name] = tuple(dims)
    state = _table(model, "state")
    _require(all(isinstance(v, str) for v in state.values()), "model.state values must be strings")
    source_table: dict[str, Any] = {
        "path": anchored(model_path),
        "factory": _reference(_string(model, "factory", "model"), base),
        "shapes": shapes,
        "state": state,
        "calibration_data": anchored(calibration_data),
        "calibration_batch_size": calibration.pop("batch_size", 1),
        "evaluation_data": anchored(evaluation_data),
        "evaluation_batch_size": evaluation.pop("batch_size", 1),
        "evaluation_labels": evaluation.pop("labels", "labels"),
        "evaluation_output": evaluation.pop("output", None),
        "evaluator": _reference(_string(evaluation, "evaluator", "evaluation"), base),
    }
    model.pop("shapes", None)
    model.pop("state", None)
    _require(not model, f"unknown key(s) in [model]: {', '.join(sorted(model))}")
    _require(not evaluation, f"unknown key(s) in [evaluation]: {', '.join(sorted(evaluation))}")

    gates = _table(data, "gates")
    gates["metrics"] = {
        name: _build(MetricGate, _table(_table(gates, "metrics"), name), f"gates.metrics.{name}")
        for name in _table(gates, "metrics")
    }
    auto = _table(data, "auto")
    if "candidates" in auto:
        auto["candidates"] = _strings(auto["candidates"], "auto.candidates")
    quantization = _table(data, "quantization")
    if "exclude" in quantization:
        quantization["exclude"] = _strings(quantization["exclude"], "quantization.exclude")
    runtime = _table(data, "runtime")
    for table, name, allowed in (
        (
            quantization,
            "quantization",
            {"method", "exclude", "per_channel", "reduce_range", "optimize_graph"},
        ),
        (runtime, "runtime", {"device", "threads"}),
    ):
        extra = sorted(set(table) - allowed)
        _require(not extra, f"unknown key(s) in [{name}]: {', '.join(extra)}")

    output = _table(data, "output")
    directory = _string(output, "directory", "output")
    _require(not output, f"unknown key(s) in [output]: {', '.join(sorted(output))}")

    run = _build(RunConfig, {**quantization, **runtime}, "configuration")
    run = dataclasses.replace(
        run,
        calibration=_build(CalibrationConfig, calibration, "calibration"),
        benchmark=_build(BenchmarkConfig, _table(data, "benchmark"), "benchmark"),
        gates=_build(GateConfig, gates, "gates"),
        auto=_build(AutoConfig, auto, "auto"),
    )
    return FileConfig(
        source=_build(SourceConfig, source_table, "model/calibration/evaluation"),
        run=run,
        output=anchored(directory),
    )
