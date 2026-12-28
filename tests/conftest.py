from pathlib import Path

import pytest

from kaiwen_quantization import BenchmarkConfig, OnnxModel, adapter_from_config
from kaiwen_quantization.config import SourceConfig

from .fixtures.data import write_npz

FAST = BenchmarkConfig(warmup=1, iterations=4, rounds=2)


@pytest.fixture
def fast() -> BenchmarkConfig:
    return FAST


@pytest.fixture
def classifier_path(tmp_path: Path) -> Path:
    pytest.importorskip("onnxruntime")
    from .fixtures.onnx_models import classifier

    return classifier(tmp_path / "classifier.onnx")


@pytest.fixture
def classifier_model(classifier_path: Path, tmp_path: Path) -> OnnxModel:
    adapter = adapter_from_config(
        SourceConfig(
            path=classifier_path,
            shapes={"x": (4, 32)},
            calibration_data=write_npz(tmp_path / "cal.npz", 64, 21, labels=False),
            calibration_batch_size=8,
            evaluation_data=write_npz(tmp_path / "eval.npz", 400, 22, labels=True),
            evaluation_batch_size=50,
        )
    )
    assert isinstance(adapter, OnnxModel)
    return adapter
