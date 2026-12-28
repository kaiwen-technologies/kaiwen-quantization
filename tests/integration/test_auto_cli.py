import json
from pathlib import Path

import pytest

from kaiwen_quantization import (
    AutoConfig,
    ConfigError,
    GateConfig,
    MetricGate,
    RunConfig,
    auto,
    verify,
)
from kaiwen_quantization.cli import main

pytest.importorskip("onnxruntime")

from tests.fixtures.data import write_npz
from tests.fixtures.onnx_models import classifier

GATES = GateConfig(metrics={"accuracy": MetricGate(max_decrease=0.01)})


def test_auto_picks_smallest_passing(classifier_model, tmp_path, fast):
    result = auto(classifier_model, RunConfig(benchmark=fast, gates=GATES), tmp_path / "out")
    sizes = {
        entry["method"]: entry["report"]["size"]["candidate_bytes"]
        for entry in result.report["candidates"]
    }
    assert set(sizes) == {"onnx-dynamic-int8", "onnx-static-int8"}
    assert result.winner == min(sizes, key=sizes.get)
    assert verify(result.directory / result.winner)["status"] == "passed"
    kept = {p.name for p in result.directory.iterdir()}
    assert kept == {result.winner, "report.json", "report.md"}


def test_auto_has_no_winner_when_gates_fail(classifier_model, tmp_path, fast):
    gates = GateConfig(metrics={"accuracy": MetricGate(min=1.01)})
    result = auto(classifier_model, RunConfig(benchmark=fast, gates=gates), tmp_path / "out")
    assert result.winner is None
    assert [e["outcome"] for e in result.report["candidates"]] == ["failed", "failed"]


def test_auto_bounds(classifier_model, tmp_path, fast):
    with pytest.raises(ConfigError, match="metric"):
        auto(classifier_model, RunConfig(benchmark=fast), tmp_path / "a")
    with pytest.raises(ConfigError, match="max_candidates"):
        limited = RunConfig(gates=GATES, auto=AutoConfig(max_candidates=1))
        auto(classifier_model, limited, tmp_path / "b")
    exhausted = RunConfig(benchmark=fast, gates=GATES, auto=AutoConfig(time_budget_s=0))
    result = auto(classifier_model, exhausted, tmp_path / "c")
    assert {e["reason"] for e in result.report["candidates"]} == {"time budget exhausted"}


def test_auto_reports_candidate_errors(classifier_model, tmp_path, fast):
    config = RunConfig(
        benchmark=fast,
        gates=GATES,
        auto=AutoConfig(candidates=("torch-fp16", "onnx-dynamic-int8")),
    )
    result = auto(classifier_model, config, tmp_path / "out")
    first = result.report["candidates"][0]
    assert first["outcome"] == "error"
    assert "needs a pytorch model" in first["reason"]
    assert result.winner == "onnx-dynamic-int8"


@pytest.fixture
def project(tmp_path: Path) -> Path:
    classifier(tmp_path / "model.onnx")
    write_npz(tmp_path / "cal.npz", 64, 21, labels=False)
    write_npz(tmp_path / "eval.npz", 200, 22, labels=True)
    (tmp_path / "run.toml").write_text(
        """
schema_version = 1
[model]
path = "model.onnx"
[model.shapes]
x = [1, 32]
[quantization]
method = "onnx-static-int8"
[calibration]
data = "cal.npz"
batch_size = 8
[evaluation]
data = "eval.npz"
batch_size = 50
[benchmark]
warmup = 1
iterations = 4
[gates.metrics.accuracy]
max_decrease = 0.01
[output]
directory = "result"
"""
    )
    return tmp_path


def test_cli_workflow(project, capsys):
    config = str(project / "run.toml")
    model = str(project / "model.onnx")
    assert main(["inspect", model]) == 0
    assert main(["plan", config]) == 0
    assert not (project / "result").exists()
    assert main(["quantize", config, "--strict"]) == 0
    assert "Status: passed" in capsys.readouterr().out
    assert main(["verify", str(project / "result")]) == 0
    assert main(["compare", config, str(project / "result"), "--strict"]) == 0
    assert main(["compare", model, model, "--iterations", "2"]) == 0
    assert main(["benchmark", model, "--iterations", "2"]) == 0
    capsys.readouterr()
    assert main(["doctor", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["environment"]["packages"]


def test_cli_exit_codes(project, capsys):
    model = str(project / "model.onnx")
    base = ["quantize", model, "--method", "onnx-dynamic-int8", "--iterations", "2"]
    assert main([*base, "--output", str(project / "a")]) == 0
    assert "quality is unknown" in capsys.readouterr().out
    assert main([*base, "--output", str(project / "b"), "--strict"]) == 3
    assert main([*base, "--output", str(project / "a")]) == 1
    assert "already exists" in capsys.readouterr().err
    assert main(base) == 1


def test_config_code_needs_trust(project, capsys):
    marker = project / "ran.txt"
    (project / "evil.py").write_text(f"open({str(marker)!r}, 'w').close()\ndef f(p): return {{}}\n")
    (project / "code.toml").write_text(
        'schema_version = 1\n[model]\npath = "model.onnx"\n[evaluation]\nevaluator = "evil.py:f"\n'
    )
    assert main(["benchmark", str(project / "code.toml")]) == 1
    assert "--trust-code" in capsys.readouterr().err
    assert not marker.exists()
