"""PyTorch backend: TorchAO INT8 weight-only, plus FP16 and BF16 conversion."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import subprocess
import sys
import warnings
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import safetensors
import torch
from safetensors.torch import save_file

from ..adapters import TorchModel
from ..calibration import Array, Tensors
from ..config import RunConfig
from ..errors import ConfigError, KQuantError, UnsupportedError, ValidationError
from .base import (
    Backend,
    Baseline,
    QuantizationPlan,
    QuantizedFiles,
    Runner,
    TensorSpec,
    select_excluded,
    specs_of,
)

MODEL_FILE = "model.safetensors"
DTYPES = {"torch-fp16": torch.float16, "torch-bf16": torch.bfloat16}
_PREFIX = "model."  # TorchAO's flattening requires every tensor name to contain a dot
_ALIASES = "kquant_aliases"


@contextmanager
def _torchao_import() -> Iterator[None]:
    """Silence import-time deprecation noise that users cannot act on."""
    logger = logging.getLogger("torch.utils._pytree")
    level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        logger.setLevel(level)


with _torchao_import():
    import torchao
    from torchao.prototype.safetensors.safetensors_support import (
        flatten_tensor_state_dict,
        unflatten_tensor_state_dict,
    )
    from torchao.quantization import Int8WeightOnlyConfig, quantize_


def save_state(state: Mapping[str, torch.Tensor], path: Path) -> None:
    """Write a state dict, including TorchAO tensors, as safetensors. Shared tensors stay shared."""
    unique: dict[str, torch.Tensor] = {}
    aliases: dict[str, str] = {}
    seen: dict[tuple[Any, ...], str] = {}
    for name, value in state.items():
        tensor = value.detach()
        if type(tensor) is torch.Tensor and tensor.numel():
            key = (
                tensor.device, tensor.untyped_storage().data_ptr(), tensor.storage_offset(),
                tensor.dtype, tuple(tensor.shape), tuple(tensor.stride()),
            )  # fmt: skip
            if key in seen:
                aliases[name] = seen[key]
                continue
            seen[key] = name
        unique[_PREFIX + name] = tensor.cpu()
    tensors, metadata = flatten_tensor_state_dict(unique)
    # clone() gives overlapping views their own storage, which safetensors requires.
    tensors = {k: v.contiguous().clone() for k, v in tensors.items()}
    save_file(tensors, str(path), metadata={**metadata, _ALIASES: json.dumps(aliases)})


def load_state(path: Path, device: str = "cpu") -> dict[str, torch.Tensor]:
    """Read a file written by ``save_state``. No pickle is involved."""
    try:
        with safetensors.safe_open(str(path), framework="pt", device="cpu") as stream:
            metadata = dict(stream.metadata() or {})
            # clone() releases the memory map so the file can be moved on Windows.
            tensors = {key: stream.get_tensor(key).clone() for key in stream.keys()}  # noqa: SIM118
        aliases = json.loads(metadata.pop(_ALIASES))
        state, leftover = unflatten_tensor_state_dict(tensors, metadata)
    except KQuantError:
        raise
    except Exception as exc:
        raise ValidationError(f"cannot read {path.name}: {exc}") from exc
    if leftover:
        raise ValidationError(f"{path.name} has unexpected tensors: {sorted(leftover)[:5]}")
    result = {name.removeprefix(_PREFIX): value.to(device) for name, value in state.items()}
    for name, target in aliases.items():
        result[name] = result[target]
    return result


class TorchRunner(Runner):
    def __init__(
        self,
        adapter: TorchModel,
        model: torch.nn.Module,
        device: str,
        dtype: torch.dtype | None = None,
    ) -> None:
        self._adapter = adapter
        self._model: torch.nn.Module | None = model
        self._device = torch.device(device)
        self._dtype = dtype
        self.provider = device
        if device == "cuda":
            self.provider = f"cuda ({torch.cuda.get_device_name()})"

    @cached_property
    def inputs(self) -> dict[str, TensorSpec]:  # type: ignore[override]
        return specs_of(self._adapter.example_inputs())

    @cached_property
    def outputs(self) -> dict[str, TensorSpec]:  # type: ignore[override]
        # PyTorch modules declare no output types, so they are observed on example inputs.
        return specs_of(self(self._adapter.example_inputs()))

    def __call__(self, inputs: Mapping[str, Array]) -> Tensors:
        assert self._model is not None, "runner is closed"  # noqa: S101
        tensors = {}
        for name, value in inputs.items():
            tensor = torch.tensor(np.asarray(value), device=self._device)
            if self._dtype is not None and tensor.is_floating_point():
                tensor = tensor.to(self._dtype)
            tensors[name] = tensor
        try:
            with torch.inference_mode():
                outputs = self._adapter.named_outputs(self._adapter.forward(self._model, tensors))
        except KQuantError:
            raise
        except Exception as exc:
            raise ValidationError(f"inference failed: {type(exc).__name__}: {exc}") from exc
        result = {}
        for name, output in outputs.items():
            if output.dtype in (torch.float16, torch.bfloat16):
                output = output.float()  # noqa: PLW2901 - callers keep the original interface
            result[name] = output.cpu().numpy()
        return result

    def reset_peak_memory(self) -> None:
        if self._device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def peak_device_bytes(self) -> int | None:
        return torch.cuda.max_memory_allocated() if self._device.type == "cuda" else None

    def close(self) -> None:
        self._model = None
        if self._device.type == "cuda":
            torch.cuda.empty_cache()


class TorchBaseline(Baseline):
    def __init__(self, adapter: TorchModel, device: str, workdir: Path) -> None:
        self.adapter = adapter
        self.device = device
        self.model = _build(adapter)
        path = workdir / "baseline.safetensors"
        save_state(adapter.state_dict(self.model), path)
        self.size_bytes = path.stat().st_size
        with path.open("rb") as stream:
            self.source_id = hashlib.file_digest(stream, "sha256").hexdigest()
        path.unlink()

    def load(self) -> TorchRunner:
        return TorchRunner(self.adapter, copy.deepcopy(self.model).to(self.device), self.device)


def _build(adapter: TorchModel) -> torch.nn.Module:
    model = adapter.build()
    if not isinstance(model, torch.nn.Module):
        raise ConfigError(f"build() must return a torch.nn.Module, got {type(model).__name__}")
    return model.eval()


def _parameters(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: tensor for name, tensor in state.items() if tensor.is_floating_point()}


class PyTorchBackend(Backend[TorchModel]):
    name = "pytorch"

    def versions(self) -> dict[str, str]:
        return {
            "torch": torch.__version__,
            "torchao": torchao.__version__,
            "safetensors": safetensors.__version__,
        }

    def inspect(self, adapter: TorchModel) -> dict[str, Any]:
        model = _build(adapter)
        runner = TorchRunner(adapter, model, "cpu")
        state = adapter.state_dict(model)
        types: Counter[str] = Counter()
        for tensor in state.values():
            types[str(tensor.dtype).removeprefix("torch.")] += tensor.numel()
        return {
            "framework": "pytorch",
            "name": adapter.name,
            "size_bytes": sum(t.numel() * t.element_size() for t in state.values()),
            "inputs": runner.inputs,
            "outputs": runner.outputs,
            "parameters": dict(types),
            "operators": dict(
                Counter(
                    type(m).__name__ for m in model.modules() if not list(m.children())
                ).most_common()
            ),
            "quantizable": {
                "torch-int8-weight-only": self._linear(model),
                "torch-fp16": ["*"],
                "torch-bf16": ["*"],
            },
        }

    def baseline(self, adapter: TorchModel, config: RunConfig, workdir: Path) -> TorchBaseline:
        return TorchBaseline(adapter, config.device, workdir)

    def example_inputs(self, adapter: TorchModel) -> tuple[Tensors, str]:
        return adapter.example_inputs(), "provided"

    @staticmethod
    def _linear(model: torch.nn.Module) -> list[str]:
        return [
            name
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear) and module.weight.is_floating_point()
        ]

    def _resolve(
        self, model: torch.nn.Module, method: str, config: RunConfig
    ) -> tuple[list[str], list[str]]:
        if method in DTYPES:
            if config.exclude:
                raise UnsupportedError(f"{method} converts the whole model; exclude is unsupported")
            source = {p.dtype for p in model.parameters() if p.is_floating_point()}
            if not source - {torch.float16, torch.bfloat16}:
                raise UnsupportedError("the model has no full-precision parameters to convert")
            return ["*"], []
        linear = self._linear(model)
        if not linear:
            raise UnsupportedError(f"{method} quantizes nn.Linear layers and the model has none")
        excluded = select_excluded(linear, config.exclude)
        selected = [name for name in linear if name not in excluded]
        if not selected:
            raise ConfigError("every quantizable layer is excluded")
        return selected, excluded

    def plan(self, adapter: TorchModel, method: str, config: RunConfig) -> QuantizationPlan:
        model = _build(adapter)
        selected, excluded = self._resolve(model, method, config)
        state = adapter.state_dict(model)
        size = sum(t.numel() * t.element_size() for t in state.values())
        if method in DTYPES:
            saved = sum(t.numel() * (t.element_size() - 2) for t in _parameters(state).values())
        else:
            weights = [model.get_submodule(name).weight for name in selected]
            saved = sum(w.numel() * (w.element_size() - 1) for w in weights)  # type: ignore[operator, misc]
        return QuantizationPlan(tuple(selected), tuple(excluded), size - int(saved))

    def quantize(
        self,
        adapter: TorchModel,
        baseline: Baseline,
        method: str,
        config: RunConfig,
        output: Path,
    ) -> QuantizedFiles:
        assert isinstance(baseline, TorchBaseline)  # noqa: S101
        model = copy.deepcopy(baseline.model).to(config.device)
        selected, excluded = self._resolve(model, method, config)
        total = sum(t.numel() for t in _parameters(adapter.state_dict(model)).values())
        if method in DTYPES:
            dtype = DTYPES[method]
            model.to(dtype)
            state = adapter.state_dict(model)
            converted = sum(t.numel() for t in state.values() if t.dtype == dtype)
        else:
            names = frozenset(selected)
            quantize_(model, Int8WeightOnlyConfig(), filter_fn=lambda _, name: name in names)
            state = adapter.state_dict(model)
            converted = sum(t.numel() for t in state.values() if type(t) is not torch.Tensor)
        if not converted:
            raise UnsupportedError(f"{method} left the model unchanged")
        save_state(state, output / MODEL_FILE)
        return QuantizedFiles(
            primary=MODEL_FILE,
            coverage=min(converted / total, 1.0),
            details={"targets": selected, "excluded": excluded},
        )

    def load(
        self, adapter: TorchModel | None, method: str, path: Path, config: RunConfig
    ) -> TorchRunner:
        if adapter is None:
            raise ConfigError("PyTorch artifacts store weights only; pass the model adapter")
        dtype = DTYPES.get(method)
        model = _build(adapter)
        if dtype is not None:
            model.to(dtype)
        try:
            adapter.load_state(model, load_state(path))
        except (RuntimeError, KeyError) as exc:
            raise ValidationError(f"weights do not fit the model: {exc}") from exc
        model.eval().to(config.device)
        for module in model.modules():
            if isinstance(module, torch.nn.RNNBase):
                module.flatten_parameters()  # assigning weights splits cuDNN's buffer
        return TorchRunner(adapter, model, config.device, dtype)


def probe(method: str, device: str) -> None:
    """Run small layers with the method on the device. Raises when they do not work."""
    # PyTorch picks its kernels by size, so one tiny layer would miss some of them.
    for rows, inputs, outputs in ((1, 8, 8), (4, 32, 256), (400, 32, 256), (400, 256, 4)):
        model = torch.nn.Sequential(torch.nn.Linear(inputs, outputs)).to(device).eval()
        values = torch.ones(rows, inputs, device=device)
        if method in DTYPES:
            model, values = model.to(DTYPES[method]), values.to(DTYPES[method])
        else:
            quantize_(model, Int8WeightOnlyConfig())
        with torch.inference_mode():
            if not torch.isfinite(model(values)).all():
                raise RuntimeError("non-finite output")


def may_crash(method: str, device: str) -> bool:
    """Whether the probe could end the process instead of raising.

    PyTorch 2.16 ended with an illegal instruction in a BF16 layer on a Windows virtual machine with
    an Intel Xeon Platinum 8573C. Another machine with that processor worked, so the model name is
    no reliable sign, and every AVX-512 processor is checked.
    """
    return (
        sys.platform == "win32"
        and device == "cpu"
        and method in DTYPES
        and torch.backends.cpu.get_cpu_capability().startswith("AVX512")
    )


def probe_isolated(method: str, device: str) -> None:
    """Run the probe in a second process, so that a crash there becomes an error here."""
    code = f"from {__name__} import probe; probe({method!r}, {device!r})"
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-P", "-c", code], capture_output=True, text=True, timeout=300, check=False
    )
    if result.returncode:
        lines = result.stderr.strip().splitlines()
        detail = lines[-1] if lines else f"exit code {result.returncode & 0xFFFFFFFF:#x}"
        raise RuntimeError(f"PyTorch fails with {method} on this processor ({detail})")
