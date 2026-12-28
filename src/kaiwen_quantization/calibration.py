"""Tensor batches for calibration and evaluation, stored as plain ``.npz`` files."""

from __future__ import annotations

import zipfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .errors import ConfigError

Array = npt.NDArray[Any]
Tensors = dict[str, Array]


class NpzDataset:
    """Arrays keyed by model input name; the first axis of every array indexes samples."""

    def __init__(self, path: str | Path, *, batch_size: int = 1) -> None:
        self.path = Path(path)
        if batch_size < 1:
            raise ConfigError("batch_size must be >= 1")
        self.batch_size = batch_size
        try:
            # Object arrays need pickle, which can execute code. They are refused.
            archive = np.load(self.path, allow_pickle=False)
            if not isinstance(archive, np.lib.npyio.NpzFile):
                raise ConfigError(f"{self.path.name} is not an .npz archive")
            with archive:
                self.arrays: Tensors = {name: archive[name] for name in archive.files}
        except FileNotFoundError as exc:
            raise ConfigError(f"data file not found: {self.path}") from exc
        except (ValueError, OSError, EOFError, zipfile.BadZipFile) as exc:
            raise ConfigError(f"cannot read {self.path.name} as numeric .npz data: {exc}") from exc
        if not self.arrays:
            raise ConfigError(f"{self.path.name} contains no arrays")
        if any(array.ndim == 0 for array in self.arrays.values()):
            raise ConfigError(f"{self.path.name}: every array needs a leading sample axis")
        lengths = {name: len(array) for name, array in self.arrays.items()}
        if len(set(lengths.values())) != 1 or 0 in lengths.values():
            raise ConfigError(f"{self.path.name}: arrays need equal, non-zero lengths: {lengths}")
        self.samples = next(iter(lengths.values()))

    def __iter__(self) -> Iterator[Tensors]:
        for start in range(0, self.samples, self.batch_size):
            stop = start + self.batch_size
            yield {name: array[start:stop] for name, array in self.arrays.items()}


def check_batch(batch: Mapping[str, Array], expected: Mapping[str, Any], where: str) -> None:
    """Reject batches whose names do not match the model inputs."""
    missing = sorted(set(expected) - set(batch))
    extra = sorted(set(batch) - set(expected))
    if missing or extra:
        raise ConfigError(
            f"{where} does not match the model inputs (missing: {missing}, unexpected: {extra})"
        )
