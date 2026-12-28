"""Adapters describe a model, its inputs and how to evaluate it.

Adapters are trusted user code. Nothing here downloads or executes code referenced by model
metadata, and architectures are never inferred from checkpoints.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from .calibration import Array, NpzDataset, Tensors
from .config import SourceConfig
from .errors import ConfigError
from .evaluation.metrics import classification_evaluator

if TYPE_CHECKING:
    import torch

Framework = Literal["onnx", "pytorch"]
Predict = Callable[[Mapping[str, Array]], Tensors]
Evaluator = Callable[[Predict], Mapping[str, float]]


class ModelAdapter(ABC):
    """Common contract for every model source."""

    framework: ClassVar[Framework]
    name: str = "model"

    #: Streaming models: maps each state output to the input that receives it on the next step.
    state: Mapping[str, str] = {}

    #: Free-form identifiers recorded in the manifest. Never put sample contents here.
    data_ids: Mapping[str, str] = {}

    @abstractmethod
    def example_inputs(self) -> Tensors | None:
        """Representative inputs for validation and benchmarking."""

    def calibration_batches(self) -> Iterable[Mapping[str, Array]] | None:
        """Batches for static quantization, or None. Must differ from evaluation data."""
        return None

    def evaluate(self, predict: Predict) -> Mapping[str, float] | None:
        """Return task metrics, or None when no evaluator exists (quality stays unverified)."""
        return None


class OnnxModel(ModelAdapter):
    """An ONNX file plus optional data and evaluator."""

    framework = "onnx"

    def __init__(
        self,
        path: str | Path,
        *,
        inputs: Mapping[str, Array] | None = None,
        shapes: Mapping[str, Sequence[int]] | None = None,
        calibration: Iterable[Mapping[str, Array]] | None = None,
        evaluator: Evaluator | None = None,
        state: Mapping[str, str] | None = None,
        data_ids: Mapping[str, str] | None = None,
        name: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.name = name or self.path.stem
        self.shapes = dict(shapes or {})
        self.state = dict(state or {})
        self.data_ids = dict(data_ids or {})
        self._inputs = dict(inputs) if inputs is not None else None
        self._calibration = calibration
        self._evaluator = evaluator

    def example_inputs(self) -> Tensors | None:
        """Explicit inputs, or None to let the backend synthesize them from the graph."""
        return self._inputs

    def calibration_batches(self) -> Iterable[Mapping[str, Array]] | None:
        return self._calibration

    def evaluate(self, predict: Predict) -> Mapping[str, float] | None:
        return self._evaluator(predict) if self._evaluator else None


class TorchModel(ModelAdapter):
    """Base class for custom PyTorch models. Subclass it and implement ``build``."""

    framework = "pytorch"

    #: Names for tuple outputs. A single tensor is named ``output`` by default.
    output_names: Sequence[str] | None = None

    @abstractmethod
    def build(self) -> torch.nn.Module:
        """Create the module with its weights loaded. Prefer safetensors checkpoints."""

    @abstractmethod
    def example_inputs(self) -> Tensors: ...

    def forward(self, model: torch.nn.Module, inputs: dict[str, torch.Tensor]) -> Any:
        """Run inference. Override when inputs are not plain keyword arguments."""
        return model(**inputs)

    def state_dict(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        """Save hook: the tensors written to the artifact."""
        return dict(model.state_dict())

    def load_state(self, model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
        """Reload hook. ``assign=True`` keeps quantized tensor types."""
        model.load_state_dict(state, strict=True, assign=True)

    def named_outputs(self, result: Any) -> dict[str, torch.Tensor]:
        """Normalize model outputs into named tensors."""
        import torch

        if isinstance(result, torch.Tensor):
            names = list(self.output_names or ["output"])
            values: list[Any] = [result]
        elif isinstance(result, Mapping):
            # Hugging Face ModelOutput objects are mappings; nested caches are not tensors.
            tensors = {str(k): v for k, v in result.items() if isinstance(v, torch.Tensor)}
            names, values = list(tensors), list(tensors.values())
        elif isinstance(result, (tuple, list)):
            values = list(result)
            names = list(self.output_names or [f"output_{i}" for i in range(len(values))])
        else:
            raise ConfigError(f"unsupported model output type: {type(result).__name__}")
        if len(names) != len(values) or not values:
            raise ConfigError(f"{len(values)} outputs do not match output_names {names}")
        if not all(isinstance(value, torch.Tensor) for value in values):
            raise ConfigError("every output must be a tensor; flatten it in forward()")
        return dict(zip(names, values, strict=True))


def load_reference(reference: str) -> Any:
    """Import ``path/to/file.py:name`` or ``package.module:name``. This executes user code."""
    target, separator, attribute = reference.rpartition(":")
    if not separator or not target or not attribute.isidentifier():
        raise ConfigError(f"expected 'file.py:name' or 'module:name', got {reference!r}")
    if target.endswith(".py"):
        path = Path(target).resolve()
        if not path.is_file():
            raise ConfigError(f"Python file not found: {target}")
        digest = hashlib.sha256(str(path).encode()).hexdigest()[:12]
        module_name = f"_kquant_user_{digest}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ConfigError(f"cannot import {target}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    else:
        try:
            module = importlib.import_module(target)
        except ModuleNotFoundError as exc:
            raise ConfigError(f"cannot import module {target!r}: {exc}") from exc
    try:
        return getattr(module, attribute)
    except AttributeError as exc:
        raise ConfigError(f"{target} has no attribute {attribute!r}") from exc


def load_factory(reference: str) -> ModelAdapter:
    """Call a user factory (function or adapter class) and check what it returns."""
    adapter = load_reference(reference)()
    if not isinstance(adapter, ModelAdapter):
        raise ConfigError(f"{reference} must return a ModelAdapter, got {type(adapter).__name__}")
    return adapter


def _dataset_id(dataset: NpzDataset) -> str:
    with dataset.path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return f"sha256:{digest} ({dataset.samples} samples)"


def adapter_from_config(source: SourceConfig, *, trust_code: bool = False) -> ModelAdapter:
    """Build the adapter named by a configuration file."""
    if source.references_code and not trust_code:
        raise ConfigError(
            "this configuration runs Python code (model.factory or evaluation.evaluator). "
            "Review it, then pass --trust-code (trust_code=True in Python)"
        )
    if source.factory is not None:
        ignored = (
            source.shapes, source.state, source.calibration_data,
            source.evaluation_data, source.evaluator,
        )  # fmt: skip
        if any(ignored):
            raise ConfigError(
                "with model.factory, the adapter defines inputs, state, calibration and "
                "evaluation; remove those keys from the configuration"
            )
        return load_factory(source.factory)

    assert source.path is not None  # noqa: S101 - guaranteed by SourceConfig
    data_ids: dict[str, str] = {}
    calibration: NpzDataset | None = None
    evaluator: Evaluator | None = None
    if source.calibration_data:
        calibration = NpzDataset(source.calibration_data, batch_size=source.calibration_batch_size)
        data_ids["calibration"] = _dataset_id(calibration)
    if source.evaluation_data:
        dataset = NpzDataset(source.evaluation_data, batch_size=source.evaluation_batch_size)
        data_ids["evaluation"] = _dataset_id(dataset)
        evaluator = classification_evaluator(
            dataset, labels=source.evaluation_labels, output=source.evaluation_output
        )
    elif source.evaluator:
        evaluator = load_reference(source.evaluator)
        data_ids["evaluation"] = f"evaluator:{source.evaluator.rpartition(':')[2]}"
    return OnnxModel(
        source.path,
        shapes=source.shapes,
        calibration=calibration,
        evaluator=evaluator,
        state=source.state,
        data_ids=data_ids,
    )
