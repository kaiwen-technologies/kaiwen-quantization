"""Deterministic synthetic classification data. No external datasets are used."""

from pathlib import Path

import numpy as np

FEATURES = 32
CLASSES = 4


def centers() -> np.ndarray:
    return np.random.default_rng(1).normal(size=(CLASSES, FEATURES)).astype(np.float32)


def samples(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(seed)
    labels = generator.integers(0, CLASSES, count)
    noise = generator.normal(scale=0.8, size=(count, FEATURES))
    return (centers()[labels] + noise).astype(np.float32), labels


def write_npz(path: Path, count: int, seed: int, *, labels: bool, name: str = "x") -> Path:
    values, truth = samples(count, seed)
    arrays = {name: values}
    if labels:
        arrays["labels"] = truth
    np.savez(path, **arrays)
    return path


def classifier_weights(hidden: int = 256) -> tuple[np.ndarray, ...]:
    """A two-layer classifier with closed-form weights, so accuracy is meaningful untrained."""
    mean = centers()
    lift = np.linalg.qr(np.random.default_rng(2).normal(size=(hidden, FEATURES)))[0]
    lift = np.concatenate([lift[: hidden // 2], -lift[: hidden // 2]]).astype(np.float32)
    # relu(Ax) - relu(-Ax) == Ax, and pinv(A) recovers x for the nearest-center rule.
    half = lift[: hidden // 2]
    recover = np.linalg.pinv(half)
    decision = (mean @ recover).astype(np.float32)
    second = np.concatenate([decision, -decision], axis=1)
    bias = (-0.5 * (mean**2).sum(axis=1)).astype(np.float32)
    return lift, np.zeros(hidden, np.float32), second, bias
