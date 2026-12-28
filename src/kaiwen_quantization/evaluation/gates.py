"""Acceptance gates.

Structural checks, resource limits and task quality are reported separately. A model without a
task-metric gate is ``unverified``: it is never reported as passed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from ..config import GateConfig
from ..errors import ValidationError

Status = Literal["passed", "failed", "unverified"]
Kind = Literal["resource", "fidelity", "quality"]

# Absorbs binary rounding, e.g. 0.92 - 0.91 > 0.01. Far below any meaningful metric change.
_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class GateResult:
    name: str
    status: Status
    limit: float
    observed: float | None
    kind: Kind


@dataclass(frozen=True, slots=True)
class Measurements:
    """Inputs to gate evaluation."""

    size_bytes: int
    baseline_size_bytes: int
    coverage: float
    sqnr_db: float
    p50_ms: float
    baseline_p50_ms: float
    metrics: Mapping[str, float] | None
    baseline_metrics: Mapping[str, float] | None


def checked_metrics(metrics: Mapping[str, float] | None) -> dict[str, float] | None:
    """Reject evaluator output that cannot be compared."""
    if metrics is None:
        return None
    result = {}
    for name, value in metrics.items():
        number = float(value)
        if not math.isfinite(number):
            raise ValidationError(f"evaluator returned a non-finite value for {name!r}")
        result[str(name)] = number
    if not result:
        raise ValidationError("evaluator returned no metrics")
    return result


def _upper(name: str, kind: Kind, value: float, limit: float) -> GateResult:
    ok = value <= limit + _TOLERANCE
    return GateResult(name, "passed" if ok else "failed", limit, value, kind)


def _lower(name: str, kind: Kind, value: float, limit: float) -> GateResult:
    ok = value >= limit - _TOLERANCE
    return GateResult(name, "passed" if ok else "failed", limit, value, kind)


def evaluate_gates(config: GateConfig, observed: Measurements) -> list[GateResult]:
    results: list[GateResult] = []
    if config.max_size_mb is not None:
        size = observed.size_bytes / 1e6
        results.append(_upper("max_size_mb", "resource", size, config.max_size_mb))
    if config.max_size_ratio is not None:
        ratio = observed.size_bytes / observed.baseline_size_bytes
        results.append(_upper("max_size_ratio", "resource", ratio, config.max_size_ratio))
    if config.min_coverage is not None:
        value = observed.coverage
        results.append(_lower("min_coverage", "resource", value, config.min_coverage))
    if config.min_sqnr_db is not None:
        results.append(_lower("min_sqnr_db", "fidelity", observed.sqnr_db, config.min_sqnr_db))
    if config.max_latency_ratio is not None:
        ratio = observed.p50_ms / observed.baseline_p50_ms
        results.append(_upper("max_latency_ratio", "resource", ratio, config.max_latency_ratio))

    current, before = observed.metrics or {}, observed.baseline_metrics or {}
    for metric, gate in config.metrics.items():
        for rule in ("max_increase", "max_decrease", "min", "max"):
            limit = getattr(gate, rule)
            if limit is None:
                continue
            name = f"{metric}.{rule}"
            relative = rule in ("max_increase", "max_decrease")
            if metric not in current or (relative and metric not in before):
                results.append(GateResult(name, "unverified", limit, None, "quality"))
            elif rule == "min":
                results.append(_lower(name, "quality", current[metric], limit))
            elif rule == "max":
                results.append(_upper(name, "quality", current[metric], limit))
            else:
                change = current[metric] - before[metric]
                change = change if rule == "max_increase" else 0.0 - change
                results.append(_upper(name, "quality", change, limit))
    return results


def overall_status(results: list[GateResult]) -> Status:
    """Failed if any gate failed; passed only with verified task quality."""
    if any(result.status == "failed" for result in results):
        return "failed"
    quality = [result for result in results if result.kind == "quality"]
    if not quality or any(result.status == "unverified" for result in quality):
        return "unverified"
    return "passed"
