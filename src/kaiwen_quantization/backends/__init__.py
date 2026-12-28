"""Backend lookup. Optional dependencies are imported only when a backend is used."""

from __future__ import annotations

import importlib.util
from typing import Any

from ..errors import BackendUnavailableError
from .base import Backend, Runner, TensorSpec

__all__ = ["Backend", "Runner", "TensorSpec", "get_backend", "missing_packages"]

REQUIREMENTS = {
    "onnx": ("onnx", "onnxruntime"),
    "pytorch": ("torch", "torchao", "safetensors"),
}
EXTRAS = {"onnx": "onnx", "pytorch": "torch"}


def missing_packages(name: str) -> list[str]:
    return [p for p in REQUIREMENTS[name] if importlib.util.find_spec(p) is None]


def get_backend(name: str) -> Backend[Any]:
    missing = missing_packages(name)
    if missing:
        raise BackendUnavailableError(
            f"the {name} backend needs {', '.join(missing)}; "
            f"install it with: pip install 'kaiwen-quantization[{EXTRAS[name]}]'"
        )
    if name == "onnx":
        from .onnx import OnnxBackend

        return OnnxBackend()
    from .pytorch import PyTorchBackend

    return PyTorchBackend()
