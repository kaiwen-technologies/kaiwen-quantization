"""Interfaces shared by every backend."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Generic, TypeVar

import numpy as np

from ..adapters import ModelAdapter
from ..calibration import Array, Tensors
from ..config import RunConfig
from ..errors import ConfigError

A = TypeVar("A", bound=ModelAdapter)


@dataclass(frozen=True, slots=True)
class TensorSpec:
    """Declared or observed type of one input or output. Strings and None are dynamic axes."""

    dtype: str
    shape: tuple[int | str | None, ...]


@dataclass(frozen=True, slots=True)
class QuantizationPlan:
    """Resolved targets, computed without writing anything."""

    targets: tuple[str, ...]
    excluded: tuple[str, ...]
    estimated_bytes: int


@dataclass(frozen=True, slots=True)
class QuantizedFiles:
    """Files a backend wrote into the staging directory."""

    primary: str
    coverage: float
    details: Mapping[str, Any] = field(default_factory=dict)


class Runner(ABC):
    """A loaded model that maps named NumPy inputs to named NumPy outputs."""

    provider: str
    inputs: Mapping[str, TensorSpec]
    outputs: Mapping[str, TensorSpec]

    @abstractmethod
    def __call__(self, inputs: Mapping[str, Array]) -> Tensors: ...

    def reset_peak_memory(self) -> None:  # noqa: B027 - optional hook
        """Start tracking accelerator memory, when the backend has any."""

    def peak_device_bytes(self) -> int | None:
        """Peak accelerator memory since the last reset, or None on CPU."""
        return None

    @abstractmethod
    def close(self) -> None:
        """Release the model and any file handles."""


class Baseline(ABC):
    """The unmodified source model, checked and ready for repeated use."""

    size_bytes: int
    source_id: str

    @abstractmethod
    def load(self) -> Runner: ...


class Backend(ABC, Generic[A]):
    """Wraps one upstream quantization stack."""

    name: str

    @abstractmethod
    def versions(self) -> dict[str, str]:
        """Versions of the upstream libraries in use."""

    @abstractmethod
    def inspect(self, adapter: A) -> dict[str, Any]:
        """Describe the model without changing it."""

    @abstractmethod
    def baseline(self, adapter: A, config: RunConfig, workdir: Path) -> Baseline: ...

    @abstractmethod
    def example_inputs(self, adapter: A) -> tuple[Tensors, str]:
        """Inputs plus their origin, ``provided`` or ``synthetic``."""

    @abstractmethod
    def plan(self, adapter: A, method: str, config: RunConfig) -> QuantizationPlan: ...

    @abstractmethod
    def quantize(
        self, adapter: A, baseline: Baseline, method: str, config: RunConfig, output: Path
    ) -> QuantizedFiles:
        """Write the quantized model into ``output``."""

    @abstractmethod
    def load(self, adapter: A | None, method: str, path: Path, config: RunConfig) -> Runner:
        """Reload a quantized model from disk."""


def select_excluded(names: list[str], patterns: tuple[str, ...]) -> list[str]:
    """Resolve glob patterns, refusing patterns that match nothing."""
    excluded: set[str] = set()
    for pattern in patterns:
        matches = [name for name in names if fnmatchcase(name, pattern)]
        if not matches:
            raise ConfigError(
                f"exclude pattern {pattern!r} matches no quantizable layer; "
                "run 'kquant inspect' to list layer names"
            )
        excluded.update(matches)
    return [name for name in names if name in excluded]


def specs_of(tensors: Mapping[str, Array]) -> dict[str, TensorSpec]:
    return {
        name: TensorSpec(np.asarray(value).dtype.name, tuple(np.asarray(value).shape))
        for name, value in tensors.items()
    }
