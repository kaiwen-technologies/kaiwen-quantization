"""Quantize, evaluate and gate ONNX and PyTorch models with reproducible artifacts."""

__version__ = "0.1.0"

from .adapters import ModelAdapter, OnnxModel, TorchModel, adapter_from_config
from .calibration import NpzDataset
from .config import (
    AutoConfig,
    BenchmarkConfig,
    CalibrationConfig,
    GateConfig,
    MetricGate,
    RunConfig,
    load_config,
)
from .errors import (
    BackendUnavailableError,
    ConfigError,
    KQuantError,
    UnsupportedError,
    ValidationError,
)
from .pipeline import (
    AutoResult,
    RunResult,
    auto,
    benchmark_model,
    compare,
    inspect,
    load,
    plan,
    quantize,
    verify,
)

__all__ = [
    "AutoConfig",
    "AutoResult",
    "BackendUnavailableError",
    "BenchmarkConfig",
    "CalibrationConfig",
    "ConfigError",
    "GateConfig",
    "KQuantError",
    "MetricGate",
    "ModelAdapter",
    "NpzDataset",
    "OnnxModel",
    "RunConfig",
    "RunResult",
    "TorchModel",
    "UnsupportedError",
    "ValidationError",
    "__version__",
    "adapter_from_config",
    "auto",
    "benchmark_model",
    "compare",
    "inspect",
    "load",
    "load_config",
    "plan",
    "quantize",
    "verify",
]
