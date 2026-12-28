import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from kaiwen_quantization import (
    ConfigError,
    GateConfig,
    KQuantError,
    MetricGate,
    OnnxModel,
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

pytest.importorskip("onnxruntime")

import onnx

from tests.fixtures import onnx_models

GATES = GateConfig(
    max_size_ratio=0.5, min_coverage=0.9, metrics={"accuracy": MetricGate(max_decrease=0.01)}
)
METHODS = ("onnx-dynamic-int8", "onnx-static-int8")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("per_channel", [False, True])
def test_quantize_reload_and_pass_gates(classifier_model, tmp_path, fast, method, per_channel):
    source = classifier_model.path.read_bytes()
    config = RunConfig(method=method, benchmark=fast, gates=GATES, per_channel=per_channel)
    result = quantize(classifier_model, config, tmp_path / "out")

    assert result.status == "passed", result.report["gates"]
    assert result.report["metrics"]["baseline"]["accuracy"] > 0.9
    assert result.report["fidelity"]["worst_sqnr_db"] > 15
    assert result.manifest["quantization"]["not_converted"] == []
    assert classifier_model.path.read_bytes() == source
    assert result.manifest["provider"] == "CPUExecutionProvider"
    names = {path.name for path in result.directory.iterdir()}
    assert names == {"model.onnx", "manifest.json", "report.json", "report.md", "SHA256SUMS"}

    runner = load(result.directory)
    outputs = runner({"x": np.zeros((2, 32), np.float32)})
    assert outputs["logits"].shape == (2, 4)
    runner.close()
    assert verify(result.directory)["inference"] == "passed"


def test_manifest_has_no_local_paths(classifier_model, tmp_path, fast):
    config = RunConfig(method="onnx-dynamic-int8", benchmark=fast)
    result = quantize(classifier_model, config, tmp_path / "out")
    for name in ("manifest.json", "report.json", "report.md"):
        text = (result.directory / name).read_text(encoding="utf-8")
        assert tmp_path.name not in text
        assert str(Path.home()) not in text
        assert Path.home().as_posix() not in text
    manifest = json.loads((result.directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["data"]["evaluation"].startswith("sha256:")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("layer", ["encoder", "head"])
def test_excluded_layer_keeps_float_weights(classifier_model, tmp_path, fast, method, layer):
    config = RunConfig(method=method, benchmark=fast, exclude=(layer,), optimize_graph=False)
    result = quantize(classifier_model, config, tmp_path / "out")
    model = onnx.load(str(result.directory / "model.onnx"))
    shapes = [
        tuple(sorted(t.dims))
        for t in model.graph.initializer
        if t.data_type == onnx.TensorProto.FLOAT and len(t.dims) == 2
    ]
    expected = (32, 256) if layer == "encoder" else (4, 256)
    assert shapes == [expected]
    assert result.manifest["quantization"]["excluded"] == [layer]


def test_exclusion_lost_to_fusion_is_reported(classifier_model, tmp_path, fast):
    config = RunConfig(method="onnx-static-int8", benchmark=fast, exclude=("encoder",))
    with pytest.raises(ConfigError, match="optimize_graph = false"):
        quantize(classifier_model, config, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_unmatched_exclusion_is_an_error(classifier_model):
    with pytest.raises(ConfigError, match="matches no quantizable layer"):
        plan(classifier_model, RunConfig(method="onnx-dynamic-int8", exclude=("nope*",)))


@pytest.mark.parametrize("method", ["minmax", "entropy", "percentile"])
def test_static_convnet(tmp_path, fast, method):
    path = onnx_models.convnet(tmp_path / "conv.onnx")
    generator = np.random.default_rng(5)
    batches = [{"x": generator.normal(size=(1, 3, 16, 16)).astype(np.float32)} for _ in range(8)]
    config = RunConfig(method="onnx-static-int8", benchmark=fast)
    config = replace(config, calibration=replace(config.calibration, method=method))
    result = quantize(OnnxModel(path, calibration=batches), config, tmp_path / "out")
    assert result.status == "unverified"
    assert result.report["coverage"] > 0.9
    assert result.report["fidelity"]["worst_sqnr_db"] > 10


def test_dynamic_refuses_conv_only_graph(tmp_path):
    path = onnx_models.convnet(tmp_path / "conv.onnx")
    model = onnx.load(str(path))
    del model.graph.node[-1], model.graph.initializer[-1]
    model.graph.output[0].name = "f"
    model.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 16
    onnx.save(model, str(path))
    with pytest.raises(UnsupportedError, match="onnx-static-int8"):
        plan(OnnxModel(path), RunConfig(method="onnx-dynamic-int8"))


def test_streaming_state_is_carried(tmp_path, fast):
    path = onnx_models.streaming(tmp_path / "stream.onnx")
    config = RunConfig(method="onnx-dynamic-int8", benchmark=fast)
    result = quantize(OnnxModel(path, state={"h_out": "h_in"}), config, tmp_path / "out")
    assert result.report["fidelity"]["steps"] == 4
    assert result.manifest["state"] == {"h_out": "h_in"}


def test_wrong_state_mapping_fails(tmp_path, fast):
    path = onnx_models.streaming(tmp_path / "stream.onnx")
    config = RunConfig(method="onnx-dynamic-int8", benchmark=fast)
    with pytest.raises(ValidationError, match="does not fit"):
        quantize(OnnxModel(path, state={"y": "h_in"}), config, tmp_path / "out")
    assert list(tmp_path.glob("*out*")) == []


def test_external_data_is_loaded_and_unnamed_nodes_work(tmp_path, fast):
    path = onnx_models.classifier(tmp_path / "ext.onnx", named=False, external=True)
    assert inspect(OnnxModel(path))["external_data_files"] == 1
    config = RunConfig(method="onnx-dynamic-int8", benchmark=fast)
    result = quantize(OnnxModel(path), config, tmp_path / "out")
    assert result.report["size"]["ratio"] < 0.5


def test_external_output_is_checksummed(classifier_model, tmp_path, fast, monkeypatch):
    monkeypatch.setattr("kaiwen_quantization.backends.onnx.EXTERNAL_DATA_THRESHOLD", 0)
    for method in METHODS:
        out = tmp_path / method
        result = quantize(classifier_model, RunConfig(method=method, benchmark=fast), out)
        assert len(result.manifest["files"]) == 2
        assert verify(out)["inference"] == "passed"


@pytest.mark.parametrize("location", ["../secret.bin", "/etc/passwd", "C:\\secret.bin", "missing"])
def test_unsafe_external_data_is_refused(tmp_path, location):
    path = onnx_models.classifier(tmp_path / "ext.onnx", external=True)
    model = onnx.load(str(path), load_external_data=False)
    for tensor in model.graph.initializer:
        for entry in tensor.external_data:
            if entry.key == "location":
                entry.value = location
    path.write_bytes(model.SerializeToString())
    with pytest.raises(ValidationError, match="external data"):
        inspect(OnnxModel(path))


def test_static_needs_calibration_data(classifier_path):
    with pytest.raises(ConfigError, match="calibration"):
        plan(OnnxModel(classifier_path), RunConfig(method="onnx-static-int8"))


def test_bad_calibration_data(classifier_path, tmp_path, fast):
    config = RunConfig(method="onnx-static-int8", benchmark=fast)
    for value in ({"wrong": np.zeros((1, 32), np.float32)}, {"x": np.full((1, 32), np.nan, "f4")}):
        with pytest.raises(ConfigError, match="calibration batch 0"):
            quantize(OnnxModel(classifier_path, calibration=[value]), config, tmp_path / "out")


def test_already_quantized_model_is_refused(classifier_model, tmp_path, fast):
    config = RunConfig(method="onnx-dynamic-int8", benchmark=fast)
    result = quantize(classifier_model, config, tmp_path / "out")
    with pytest.raises(UnsupportedError, match="already"):
        plan(OnnxModel(result.directory / "model.onnx"), config)


def test_existing_output_is_never_overwritten(classifier_model, tmp_path, fast):
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("mine")
    with pytest.raises(ConfigError, match="already exists"):
        quantize(classifier_model, RunConfig(method="onnx-dynamic-int8", benchmark=fast), out)
    assert [p.name for p in out.iterdir()] == ["keep.txt"]


def test_failed_gate_is_recorded(classifier_model, tmp_path, fast):
    gates = GateConfig(max_size_ratio=0.01, metrics={"accuracy": MetricGate(min=0.5)})
    config = RunConfig(method="onnx-dynamic-int8", benchmark=fast, gates=gates)
    result = quantize(classifier_model, config, tmp_path / "out")
    assert result.status == "failed"
    assert result.manifest["status"] == "failed"


def test_compare_artifact_and_model(classifier_model, tmp_path, fast):
    config = RunConfig(method="onnx-dynamic-int8", benchmark=fast, gates=GATES)
    result = quantize(classifier_model, config, tmp_path / "out")
    assert compare(classifier_model, result.directory, config)["status"] == "passed"
    other = OnnxModel(classifier_model.path)
    report = compare(classifier_model, other, replace(config, gates=GateConfig()))
    assert report["fidelity"]["worst_sqnr_db"] == "inf"


def test_corrupt_model_is_refused(tmp_path):
    path = tmp_path / "bad.onnx"
    path.write_bytes(b"not a model")
    with pytest.raises(KQuantError):
        inspect(OnnxModel(path))


def test_dynamic_lstm_and_gather(tmp_path, fast):
    adapter = OnnxModel(onnx_models.token_lstm(tmp_path / "lstm.onnx"))
    config = RunConfig(method="onnx-dynamic-int8", benchmark=fast)
    result = quantize(adapter, config, tmp_path / "out")
    quantization = result.manifest["quantization"]
    assert quantization["targets"] == ["embedding", "lstm"]
    assert quantization["not_converted"] == []
    assert quantization["operators"]["DynamicQuantizeLSTM"] == 1
    assert result.report["coverage"] == 1.0
    assert result.report["fidelity"]["worst_sqnr_db"] > 15


def test_static_conv_transpose(tmp_path, fast):
    generator = np.random.default_rng(8)
    batches = [{"x": generator.normal(size=(1, 8, 8, 8)).astype(np.float32)} for _ in range(8)]
    adapter = OnnxModel(onnx_models.upsampler(tmp_path / "up.onnx"), calibration=batches)
    result = quantize(adapter, RunConfig(method="onnx-static-int8", benchmark=fast), tmp_path / "o")
    assert result.manifest["quantization"]["not_converted"] == []
    assert result.report["fidelity"]["worst_sqnr_db"] > 15
