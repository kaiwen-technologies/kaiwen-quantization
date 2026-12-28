import json
from dataclasses import replace

import numpy as np
import pytest

from kaiwen_quantization import (
    ConfigError,
    GateConfig,
    MetricGate,
    RunConfig,
    UnsupportedError,
    ValidationError,
    compare,
    inspect,
    load,
    plan,
    quantize,
    verify,
)

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")

from safetensors import safe_open

from tests.fixtures.torch_models import ClassifierAdapter, LanguageModelAdapter

METHODS = {"torch-int8-weight-only": 0.4, "torch-fp16": 0.55, "torch-bf16": 0.55}


@pytest.mark.parametrize("method", METHODS)
def test_quantize_reload_and_pass_gates(tmp_path, fast, method):
    adapter = ClassifierAdapter()
    gates = GateConfig(
        max_size_ratio=METHODS[method], metrics={"accuracy": MetricGate(max_decrease=0.01)}
    )
    config = RunConfig(method=method, benchmark=fast, gates=gates)
    result = quantize(adapter, config, tmp_path / "out")
    assert result.status == "passed", result.report["gates"]
    assert result.report["metrics"]["baseline"]["accuracy"] > 0.9
    assert result.manifest["model_file"] == "model.safetensors"

    runner = load(result.directory, adapter)
    outputs = runner(adapter.example_inputs())
    assert outputs["logits"].dtype == np.float32
    runner.close()
    assert verify(result.directory, adapter)["inference"] == "passed"
    assert "not run" in verify(result.directory)["inference"]
    assert compare(adapter, result.directory, config)["status"] == "passed"


@pytest.mark.parametrize("method", METHODS)
def test_tied_weights_state_and_reload(tmp_path, fast, method):
    adapter = LanguageModelAdapter()
    result = quantize(adapter, RunConfig(method=method, benchmark=fast), tmp_path / "out")
    assert result.status == "unverified"
    assert result.report["fidelity"]["steps"] == 4
    assert result.report["fidelity"]["worst_sqnr_db"] > 20


def test_shared_tensors_are_stored_once(tmp_path, fast):
    config = RunConfig(method="torch-fp16", benchmark=fast)
    result = quantize(LanguageModelAdapter(), config, tmp_path / "out")
    with safe_open(str(result.directory / "model.safetensors"), "pt") as stream:
        names = set(stream.keys())
        aliases = json.loads(stream.metadata()["kquant_aliases"])
    assert aliases == {"head.weight": "embedding.weight"}
    assert "model.head.weight" not in names


def test_excluded_linear_stays_float(tmp_path, fast):
    config = RunConfig(method="torch-int8-weight-only", benchmark=fast, exclude=("head",))
    result = quantize(ClassifierAdapter(), config, tmp_path / "out")
    with safe_open(str(result.directory / "model.safetensors"), "pt") as stream:
        assert stream.get_tensor("model.head.weight").dtype == torch.float32
        assert stream.get_tensor("model.encoder._weight_qdata").dtype == torch.int8


def test_inapplicable_options_are_refused():
    adapter = ClassifierAdapter()
    with pytest.raises(UnsupportedError, match="exclude"):
        plan(adapter, RunConfig(method="torch-fp16", exclude=("head",)))
    with pytest.raises(ConfigError, match="per_channel"):
        plan(adapter, RunConfig(method="torch-int8-weight-only", per_channel=True))
    with pytest.raises(UnsupportedError, match="needs a onnx model"):
        plan(adapter, RunConfig(method="onnx-dynamic-int8"))


def test_plan_matches_result(tmp_path, fast):
    config = RunConfig(method="torch-int8-weight-only", benchmark=fast)
    planned = plan(ClassifierAdapter(), config)
    assert planned["targets"] == ["encoder", "head"]
    result = quantize(ClassifierAdapter(), config, tmp_path / "out")
    actual = result.report["size"]["candidate_bytes"]
    assert planned["estimated_bytes"] <= actual < planned["estimated_bytes"] * 1.5


def test_inspect_lists_layers():
    report = inspect(ClassifierAdapter())
    assert report["quantizable"]["torch-int8-weight-only"] == ["encoder", "head"]
    assert report["inputs"]["x"]["shape"] == [4, 32]


def test_reload_rejects_wrong_architecture(tmp_path, fast):
    config = RunConfig(method="torch-int8-weight-only", benchmark=fast)
    result = quantize(ClassifierAdapter(), config, tmp_path / "out")
    with pytest.raises(ValidationError, match="do not fit"):
        load(result.directory, LanguageModelAdapter())
    with pytest.raises(ConfigError, match="adapter"):
        load(result.directory)


def test_model_without_linear_layers(tmp_path):
    class Convolution(ClassifierAdapter):
        def build(self):
            return torch.nn.Conv1d(1, 1, 3)

    with pytest.raises(UnsupportedError, match=r"nn\.Linear"):
        plan(Convolution(), RunConfig(method="torch-int8-weight-only"))


def test_nan_output_fails_and_publishes_nothing(tmp_path, fast):
    class Overflow(ClassifierAdapter):
        """Finite in float32, infinite in float16."""

        def build(self):
            model = super().build()
            with torch.no_grad():
                model.head.weight.mul_(1e5)
            return model

    with pytest.raises(ValidationError, match="NaN or infinity"):
        quantize(Overflow(), RunConfig(method="torch-fp16", benchmark=fast), tmp_path / "out")
    assert list(tmp_path.iterdir()) == []


def test_thread_limit_is_restored(tmp_path, fast):
    before = torch.get_num_threads()
    config = replace(RunConfig(method="torch-fp16", benchmark=fast), threads=1)
    quantize(ClassifierAdapter(), config, tmp_path / "out")
    assert torch.get_num_threads() == before


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
@pytest.mark.parametrize("method", METHODS)
def test_cuda(tmp_path, fast, method):
    config = RunConfig(method=method, benchmark=fast, device="cuda")
    for adapter in (ClassifierAdapter(), LanguageModelAdapter()):
        result = quantize(adapter, config, tmp_path / adapter.name)
        assert result.manifest["provider"].startswith("cuda")
        assert result.report["benchmark"]["candidate"]["peak_device_bytes"] > 0
        assert result.report["fidelity"]["worst_sqnr_db"] > 20
