"""Small task metrics for evaluators.

Metrics that need a full protocol, such as mAP, belong in an established library called from
your evaluator.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from ..calibration import Array, NpzDataset, Tensors
from ..errors import ConfigError


def _edit_distance(reference: Sequence[Hashable], hypothesis: Sequence[Hashable]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, expected in enumerate(reference, 1):
        current = [row]
        for column, actual in enumerate(hypothesis, 1):
            substitution = previous[column - 1] + (expected != actual)
            current.append(min(previous[column] + 1, current[-1] + 1, substitution))
        previous = current
    return previous[-1]


def _error_rate(pairs: Iterable[tuple[Sequence[Hashable], Sequence[Hashable]]]) -> float:
    errors = total = 0
    for reference, hypothesis in pairs:
        errors += _edit_distance(reference, hypothesis)
        total += len(reference)
    if total == 0:
        raise ValueError("references are empty")
    return errors / total


def wer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Corpus word error rate as a fraction. Normalize text before calling."""
    pairs = zip(references, hypotheses, strict=True)
    return _error_rate((r.split(), h.split()) for r, h in pairs)


def cer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Corpus character error rate as a fraction, spaces included."""
    return _error_rate(zip(references, hypotheses, strict=True))


def _labels(labels: Any, predictions: Any) -> tuple[Array, Array]:
    labels, predictions = np.asarray(labels).ravel(), np.asarray(predictions).ravel()
    if labels.shape != predictions.shape or labels.size == 0:
        raise ValueError("labels and predictions need the same non-zero length")
    return labels, predictions


def accuracy(labels: Any, predictions: Any) -> float:
    labels, predictions = _labels(labels, predictions)
    return float(np.mean(labels == predictions))


def macro_f1(labels: Any, predictions: Any) -> float:
    """Unweighted mean F1 over every class present in the labels or predictions."""
    labels, predictions = _labels(labels, predictions)
    scores = []
    for value in np.union1d(labels, predictions):
        true_positive = np.sum((labels == value) & (predictions == value))
        support = np.sum(labels == value) + np.sum(predictions == value)
        scores.append(2 * true_positive / support)
    return float(np.mean(scores))


def perplexity(total_negative_log_likelihood: float, tokens: int) -> float:
    """Perplexity from a summed natural-log NLL and its token count."""
    if tokens < 1:
        raise ValueError("tokens must be >= 1")
    return math.exp(total_negative_log_likelihood / tokens)


def real_time_factor(processing_seconds: float, audio_seconds: float) -> float:
    """Processing time divided by audio duration. Below 1 is faster than real time."""
    if audio_seconds <= 0:
        raise ValueError("audio_seconds must be > 0")
    return processing_seconds / audio_seconds


def sqnr_db(reference: Any, candidate: Any) -> float:
    """Signal-to-quantization-noise ratio in dB. Infinite when the outputs are identical."""
    reference = np.asarray(reference, dtype=np.float64)
    noise = float(np.sum((reference - np.asarray(candidate, dtype=np.float64)) ** 2))
    signal = float(np.sum(reference**2))
    if noise == 0:
        return math.inf
    return 10 * math.log10(signal / noise) if signal > 0 else -math.inf


def si_sdr_db(reference: Any, estimate: Any) -> float:
    """Scale-invariant signal-to-distortion ratio for one audio signal, in dB."""
    reference = np.asarray(reference, dtype=np.float64).ravel()
    estimate = np.asarray(estimate, dtype=np.float64).ravel()
    reference = reference - reference.mean()
    estimate = estimate - estimate.mean()
    energy = float(reference @ reference)
    if energy == 0:
        raise ValueError("reference is silent")
    target = (estimate @ reference) / energy * reference
    return sqnr_db(target, estimate)


def classification_evaluator(
    dataset: NpzDataset, *, labels: str = "labels", output: str | None = None
) -> Callable[[Callable[[Mapping[str, Array]], Tensors]], dict[str, float]]:
    """Accuracy and Macro-F1 from the arg-max over the last axis of a logits output."""
    if labels not in dataset.arrays:
        raise ConfigError(f"{dataset.path.name} has no {labels!r} array")

    def evaluate(predict: Callable[[Mapping[str, Array]], Tensors]) -> dict[str, float]:
        expected, predicted = [], []
        for batch in dataset:
            expected.append(batch.pop(labels).ravel())
            outputs = predict(batch)
            name = output or next(iter(outputs))
            if name not in outputs:
                raise ConfigError(f"model has no output {name!r}; found {sorted(outputs)}")
            predicted.append(np.argmax(outputs[name], axis=-1).ravel())
        truth, guess = np.concatenate(expected), np.concatenate(predicted)
        return {"accuracy": accuracy(truth, guess), "macro_f1": macro_f1(truth, guess)}

    return evaluate
