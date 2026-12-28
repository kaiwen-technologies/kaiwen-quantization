"""What each method supports: static declarations refined by runtime probes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from .adapters import Framework
from .backends import missing_packages
from .errors import BackendUnavailableError, ConfigError, UnsupportedError

#: ``tested``: covered by the automated suite. ``experimental``: works in limited manual tests.
#: ``untested``: may work, never verified. ``unsupported``: refused.
Support = Literal["tested", "experimental", "untested", "unsupported"]


@dataclass(frozen=True, slots=True)
class Method:
    name: str
    framework: Framework
    precision: str
    summary: str
    devices: Mapping[str, Support]
    needs_calibration: bool = False


@dataclass(frozen=True, slots=True)
class Capability:
    """A method on a device in the current environment."""

    method: str
    device: str
    support: Support
    available: bool
    reason: str = ""


METHODS: dict[str, Method] = {
    method.name: method
    for method in (
        Method(
            "onnx-dynamic-int8",
            "onnx",
            "int8 weights, dynamic uint8 activations",
            "MatMul, Gemm, LSTM and Gather. No calibration data.",
            {"cpu": "tested", "cuda": "unsupported"},
        ),
        Method(
            "onnx-static-int8",
            "onnx",
            "int8 weights and activations (QDQ)",
            "Conv, ConvTranspose, MatMul and Gemm. Needs calibration data.",
            {"cpu": "tested", "cuda": "unsupported"},
            needs_calibration=True,
        ),
        Method(
            "torch-int8-weight-only",
            "pytorch",
            "int8 weights, floating-point activations",
            "nn.Linear layers through TorchAO.",
            {"cpu": "tested", "cuda": "experimental"},
        ),
        Method(
            "torch-fp16",
            "pytorch",
            "float16",
            "Whole-model conversion.",
            {"cpu": "tested", "cuda": "experimental"},
        ),
        Method(
            "torch-bf16",
            "pytorch",
            "bfloat16",
            "Whole-model conversion.",
            {"cpu": "tested", "cuda": "experimental"},
        ),
    )
}


def get_method(name: str | None) -> Method:
    if name is None:
        raise ConfigError(f"choose a method: {', '.join(METHODS)}")
    try:
        return METHODS[name]
    except KeyError:
        raise ConfigError(f"unknown method {name!r}; available: {', '.join(METHODS)}") from None


@lru_cache(maxsize=64)
def check(name: str, device: str) -> Capability:
    """Combine the declaration with a probe of the installed libraries and hardware."""
    method = get_method(name)
    support = method.devices.get(device, "unsupported")
    if support == "unsupported":
        return Capability(name, device, support, False, f"{name} does not support {device}")
    missing = missing_packages(method.framework)
    if missing:
        return Capability(name, device, support, False, f"not installed: {', '.join(missing)}")
    try:
        if method.framework == "onnx":
            import onnxruntime

            if "CPUExecutionProvider" not in onnxruntime.get_available_providers():
                raise RuntimeError("ONNX Runtime has no CPU execution provider")
        else:
            import torch

            from .backends.pytorch import may_crash, probe, probe_isolated

            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("PyTorch reports no usable CUDA device")
            run = probe_isolated if may_crash(name, device) else probe
            run(name, device)
    except Exception as exc:
        return Capability(name, device, support, False, f"{type(exc).__name__}: {exc}")
    return Capability(name, device, support, True)


def require(name: str, device: str, framework: Framework) -> Capability:
    """Return a usable capability or explain why there is none. Never falls back."""
    method = get_method(name)
    if method.framework != framework:
        raise UnsupportedError(f"{name} needs a {method.framework} model, got {framework}")
    capability = check(name, device)
    if not capability.available:
        if capability.support != "unsupported" and missing_packages(framework):
            raise BackendUnavailableError(capability.reason)
        raise UnsupportedError(f"{name} is unavailable on {device}: {capability.reason}")
    return capability
