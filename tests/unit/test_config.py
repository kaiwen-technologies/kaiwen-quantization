import pytest

from kaiwen_quantization import ConfigError, MetricGate, RunConfig, load_config
from kaiwen_quantization.config import AutoConfig, BenchmarkConfig, GateConfig

HEAD = 'schema_version = 1\n[model]\npath = "m.onnx"\n'


def _load(tmp_path, text):
    path = tmp_path / "c.toml"
    path.write_text(text, encoding="utf-8")
    return load_config(path)


def test_paths_resolve_against_the_file(tmp_path):
    config = _load(tmp_path, HEAD + '[calibration]\ndata = "d/c.npz"\n[output]\ndirectory = "o"\n')
    assert config.source.path == tmp_path / "m.onnx"
    assert config.source.calibration_data == tmp_path / "d" / "c.npz"
    assert config.output == tmp_path / "o"


def test_full_file(tmp_path):
    config = _load(
        tmp_path,
        HEAD + "[model.state]\nh_out = 'h_in'\n[quantization]\nmethod = 'onnx-dynamic-int8'\n"
        "exclude = ['a*']\n[runtime]\nthreads = 2\n[gates]\nmax_size_mb = 150\n"
        "[gates.metrics.wer]\nmax_increase = 0.01\n[auto]\ncandidates = ['onnx-dynamic-int8']\n",
    )
    assert config.run.exclude == ("a*",)
    assert config.run.threads == 2
    assert config.run.gates.metrics["wer"] == MetricGate(max_increase=0.01)
    assert config.source.state == {"h_out": "h_in"}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "schema_version"),
        ("schema_version = 2", "schema_version"),
        ("schema_version = 1", "exactly one of"),
        (HEAD + 'factory = "a.py:b"', "exactly one of"),
        (HEAD + "typo = 1", "unknown key"),
        (HEAD + "[quantisation]\nx = 1", "unknown table"),
        (HEAD + "[quantization]\ndevice = 'cpu'", "unknown key"),
        (HEAD + "[quantization]\nper_channel = 1", "must be bool"),
        (HEAD + "[runtime]\nthreads = true", "must be int"),
        (HEAD + "[runtime]\nthreads = 0", "threads"),
        (HEAD + "[runtime]\ndevice = 'tpu'", "device"),
        (HEAD + "[quantization]\nexclude = 'a'", "list of strings"),
        (HEAD + "[gates]\nmax_size_ratio = nan", "finite"),
        (HEAD + "[gates.metrics.wer]", "at least one limit"),
        (HEAD + "[gates.metrics.wer]\nmax_increase = -1", ">= 0"),
        (HEAD + "[model.shapes]\nx = [0]", "positive integers"),
        (HEAD + "[benchmark]\niterations = 1", "iterations"),
        (HEAD + "[evaluation]\ndata = 'a.npz'\nevaluator = 'a.py:b'", "not both"),
        ("not toml", "invalid TOML"),
    ],
)
def test_invalid_files(tmp_path, text, message):
    with pytest.raises(ConfigError, match=message):
        _load(tmp_path, text)


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "none.toml")


@pytest.mark.parametrize(
    "build",
    [
        lambda: AutoConfig(max_candidates=0),
        lambda: AutoConfig(objective="speed"),
        lambda: BenchmarkConfig(warmup=-1),
        lambda: GateConfig(max_size_mb=-1),
        lambda: RunConfig(threads=0),
    ],
)
def test_invalid_values(build):
    with pytest.raises(ConfigError):
        build()
