import math
from dataclasses import replace

import numpy as np
import pytest

from kaiwen_quantization import GateConfig, MetricGate, ValidationError
from kaiwen_quantization.evaluation import metrics as m
from kaiwen_quantization.evaluation.gates import (
    Measurements,
    checked_metrics,
    evaluate_gates,
    overall_status,
)


def test_error_rates():
    assert m.wer(["a b c d"], ["a x c"]) == 0.5
    assert m.wer(["a b"], ["a b"]) == 0
    assert m.cer(["abc", "d"], ["abd", "d"]) == 0.25
    with pytest.raises(ValueError, match="empty"):
        m.wer([""], ["a"])
    with pytest.raises(ValueError, match="zip"):
        m.wer(["a"], [])


def test_classification():
    assert m.accuracy([0, 1, 1, 0], [0, 1, 0, 0]) == 0.75
    # class 0: 2*2/5, class 1: 2*1/3
    assert m.macro_f1([0, 1, 1, 0], [0, 1, 0, 0]) == pytest.approx((0.8 + 2 / 3) / 2)
    with pytest.raises(ValueError, match="length"):
        m.accuracy([1], [1, 2])


def test_signal_metrics():
    assert m.sqnr_db([1, 1], [1, 1]) == math.inf
    assert m.sqnr_db([1.0], [0.9]) == pytest.approx(20)
    assert m.sqnr_db([0.0], [1.0]) == -math.inf
    signal = np.sin(np.linspace(0, 20, 500))
    assert m.si_sdr_db(signal, 3 * signal) > 100
    noise = np.random.default_rng(0).normal(scale=0.1, size=500)
    assert 10 < m.si_sdr_db(signal, signal + noise) < 25
    assert m.perplexity(math.log(4) * 10, 10) == pytest.approx(4)
    assert m.real_time_factor(1, 4) == 0.25


BASE = Measurements(
    size_bytes=30,
    baseline_size_bytes=100,
    coverage=0.9,
    sqnr_db=30,
    p50_ms=2,
    baseline_p50_ms=4,
    metrics={"wer": 0.11},
    baseline_metrics={"wer": 0.10},
)


@pytest.mark.parametrize(
    ("gate", "expected"),
    [
        (MetricGate(max_increase=0.01), "passed"),  # 0.11 - 0.10 rounds above 0.01
        (MetricGate(max_increase=0.009), "failed"),
        (MetricGate(max_decrease=0), "passed"),
        (MetricGate(max=0.1), "failed"),
        (MetricGate(min=0.1, max=0.2), "passed"),
    ],
)
def test_metric_gates(gate, expected):
    assert overall_status(evaluate_gates(GateConfig(metrics={"wer": gate}), BASE)) == expected


def test_resource_gates_alone_never_pass():
    gates = GateConfig(max_size_ratio=0.5, max_latency_ratio=1, min_coverage=0.5, min_sqnr_db=10)
    results = evaluate_gates(gates, BASE)
    assert {r.status for r in results} == {"passed"}
    assert overall_status(results) == "unverified"
    assert overall_status([]) == "unverified"


def test_missing_metric_is_unverified():
    gates = GateConfig(metrics={"wer": MetricGate(max=1)})
    observed = replace(BASE, metrics=None, baseline_metrics=None)
    assert overall_status(evaluate_gates(gates, observed)) == "unverified"
    with_failure = replace(gates, max_size_ratio=0.1)
    assert overall_status(evaluate_gates(with_failure, observed)) == "failed"


def test_checked_metrics():
    assert checked_metrics(None) is None
    assert checked_metrics({"a": np.float32(1)}) == {"a": 1.0}
    for bad in ({}, {"a": math.nan}):
        with pytest.raises(ValidationError):
            checked_metrics(bad)
