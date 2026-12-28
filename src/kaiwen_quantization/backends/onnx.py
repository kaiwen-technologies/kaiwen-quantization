"""ONNX Runtime INT8 backend (CPU execution provider)."""

from __future__ import annotations

import hashlib
import itertools
import logging
import math
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from ..adapters import OnnxModel
from ..artifacts import is_confined
from ..calibration import Array, Tensors, check_batch
from ..config import RunConfig
from ..errors import ConfigError, UnsupportedError, ValidationError
from .base import (
    Backend,
    Baseline,
    QuantizationPlan,
    QuantizedFiles,
    Runner,
    TensorSpec,
    select_excluded,
)

PROVIDER = "CPUExecutionProvider"
MODEL_FILE = "model.onnx"

# Protobuf cannot serialize messages of 2 GiB or more. Switch well below that.
EXTERNAL_DATA_THRESHOLD = 1_500_000_000

# Dynamic Conv is left out on purpose: ConvInteger has no accelerated CPU kernel for signed
# weights, and upstream recommends static quantization for convolutional models.
DYNAMIC_OPS = ("Gather", "Gemm", "LSTM", "MatMul")
STATIC_OPS = ("Conv", "ConvTranspose", "Gemm", "MatMul")

QUANTIZED_OPS = frozenset(
    {
        "ConvInteger", "DequantizeLinear", "DynamicQuantizeLSTM", "DynamicQuantizeLinear",
        "DynamicQuantizeMatMul", "MatMulInteger", "MatMulIntegerToFloat", "MatMulNBits",
        "QAttention", "QGemm", "QLinearConv", "QLinearMatMul", "QuantizeLinear",
    }
)  # fmt: skip

_FLOAT_TYPES = {
    onnx.TensorProto.FLOAT,
    onnx.TensorProto.FLOAT16,
    onnx.TensorProto.BFLOAT16,
    onnx.TensorProto.DOUBLE,
}
_INT8_TYPES = {onnx.TensorProto.INT8, onnx.TensorProto.UINT8}
_CALIBRATION = {
    "minmax": CalibrationMethod.MinMax,
    "entropy": CalibrationMethod.Entropy,
    "percentile": CalibrationMethod.Percentile,
}


def _graphs(graph: onnx.GraphProto) -> Iterator[onnx.GraphProto]:
    """The graph and every nested subgraph (If, Loop, Scan)."""
    yield graph
    for node in graph.node:
        for attribute in node.attribute:
            for nested in (attribute.g, *attribute.graphs):
                if nested.node or nested.initializer:
                    yield from _graphs(nested)


def _tensors(model: onnx.ModelProto) -> Iterator[onnx.TensorProto]:
    for graph in _graphs(model.graph):
        yield from graph.initializer
        for node in graph.node:
            for attribute in node.attribute:
                if attribute.HasField("t"):
                    yield attribute.t
                yield from attribute.tensors


def _elements(tensor: onnx.TensorProto) -> int:
    return math.prod(tensor.dims)


def model_files(path: Path) -> list[Path]:
    """The model file followed by its external weight files, confined to its directory."""
    if not path.is_file():
        raise ConfigError(f"model file not found: {path}")
    try:
        model = onnx.load(str(path), load_external_data=False)
    except Exception as exc:
        raise ValidationError(f"{path.name} is not a readable ONNX model: {exc}") from exc
    root = path.resolve().parent
    files = [path]
    locations = {
        entry.value
        for tensor in _tensors(model)
        if tensor.data_location == onnx.TensorProto.EXTERNAL
        for entry in tensor.external_data
        if entry.key == "location"
    }
    for location in sorted(locations):
        if not is_confined(location):
            raise ValidationError(f"unsafe external data path in {path.name}: {location!r}")
        file = root / location
        if not file.is_file() or not file.resolve().is_relative_to(root):
            raise ValidationError(f"external data file missing or outside the model: {location!r}")
        files.append(file)
    return files


def _load(path: Path) -> onnx.ModelProto:
    model_files(path)  # validates external data paths before any weight is read
    return onnx.load(str(path))


def _is_quantized(model: onnx.ModelProto) -> bool:
    return any(
        node.op_type in QUANTIZED_OPS for graph in _graphs(model.graph) for node in graph.node
    )


def _name_nodes(model: onnx.ModelProto) -> bool:
    """Give unnamed nodes stable names so they can be reported and excluded."""
    used = {node.name for graph in _graphs(model.graph) for node in graph.node if node.name}
    changed = False
    counter = itertools.count()
    for graph in _graphs(model.graph):
        for node in graph.node:
            if node.name:
                continue
            while (name := f"{node.op_type}_{next(counter)}") in used:
                pass
            node.name = name
            used.add(name)
            changed = True
    return changed


def _targets(model: onnx.ModelProto, method: str) -> list[onnx.NodeProto]:
    """Top-level nodes with constant float weights that the method can quantize."""
    supported = DYNAMIC_OPS if method == "onnx-dynamic-int8" else STATIC_OPS
    weights = {
        tensor.name
        for tensor in model.graph.initializer
        if tensor.data_type == onnx.TensorProto.FLOAT and len(tensor.dims) >= 2
    }
    for node in model.graph.node:
        if node.op_type == "Constant":
            weights.update(
                node.output[0]
                for a in node.attribute
                if a.name == "value"
                and a.t.data_type == onnx.TensorProto.FLOAT
                and len(a.t.dims) >= 2
            )
    return [
        node
        for node in model.graph.node
        if node.op_type in supported and any(name in weights for name in node.input)
    ]


def _spec(value: ort.NodeArg) -> TensorSpec:
    dtype = value.type.removeprefix("tensor(").removesuffix(")")
    names = {"float": "float32", "double": "float64"}
    return TensorSpec(names.get(dtype, dtype), tuple(value.shape))


class OnnxRunner(Runner):
    def __init__(self, path: Path, threads: int | None = None) -> None:
        options = ort.SessionOptions()
        if threads is not None:
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
        try:
            session = ort.InferenceSession(str(path), options, providers=[PROVIDER])
        except Exception as exc:
            raise UnsupportedError(f"ONNX Runtime cannot load {path.name}: {exc}") from exc
        self._session: ort.InferenceSession | None = session
        self.provider = ", ".join(session.get_providers())
        self.inputs = {value.name: _spec(value) for value in session.get_inputs()}
        self.outputs = {value.name: _spec(value) for value in session.get_outputs()}

    def __call__(self, inputs: Mapping[str, Array]) -> Tensors:
        assert self._session is not None, "runner is closed"  # noqa: S101
        check_batch(inputs, self.inputs, "input batch")
        try:
            values = self._session.run(None, dict(inputs))
        except Exception as exc:
            raise ValidationError(f"inference failed: {exc}") from exc
        return dict(zip(self.outputs, (np.asarray(v) for v in values), strict=True))

    def close(self) -> None:
        self._session = None


class OnnxBaseline(Baseline):
    def __init__(self, path: Path, threads: int | None) -> None:
        self.path = path
        self.threads = threads
        files = model_files(path)
        self.size_bytes = sum(file.stat().st_size for file in files)
        digests = [_sha256(file) for file in files]
        # One file keeps its plain checksum; with external data, hash the list of checksums.
        combined = hashlib.sha256("\n".join(digests).encode()).hexdigest()
        self.source_id = digests[0] if len(digests) == 1 else combined

    def load(self) -> OnnxRunner:
        return OnnxRunner(self.path, self.threads)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class _Reader(CalibrationDataReader):  # type: ignore[misc]
    def __init__(self, batches: list[Tensors]) -> None:
        self._batches = batches
        self.rewind()

    def get_next(self) -> Tensors | None:
        return next(self._iterator, None)

    def rewind(self) -> None:
        self._iterator = iter(self._batches)


class OnnxBackend(Backend[OnnxModel]):
    name = "onnx"

    def versions(self) -> dict[str, str]:
        return {"onnx": onnx.__version__, "onnxruntime": ort.__version__}

    def inspect(self, adapter: OnnxModel) -> dict[str, Any]:
        files = model_files(adapter.path)
        model = _load(adapter.path)
        _name_nodes(model)
        types: Counter[str] = Counter()
        for tensor in _tensors(model):
            types[onnx.TensorProto.DataType.Name(tensor.data_type).lower()] += _elements(tensor)
        nodes = [node for graph in _graphs(model.graph) for node in graph.node]
        runner = OnnxRunner(adapter.path)
        try:
            return {
                "framework": "onnx",
                "name": adapter.name,
                "size_bytes": sum(file.stat().st_size for file in files),
                "external_data_files": len(files) - 1,
                "ir_version": model.ir_version,
                "opsets": {o.domain or "ai.onnx": o.version for o in model.opset_import},
                "inputs": runner.inputs,
                "outputs": runner.outputs,
                "parameters": dict(types),
                "operators": dict(Counter(node.op_type for node in nodes).most_common()),
                "already_quantized": _is_quantized(model),
                "quantizable": {
                    method: [node.name for node in _targets(model, method)]
                    for method in ("onnx-dynamic-int8", "onnx-static-int8")
                },
            }
        finally:
            runner.close()

    def baseline(self, adapter: OnnxModel, config: RunConfig, workdir: Path) -> OnnxBaseline:
        model_files(adapter.path)
        try:
            onnx.checker.check_model(str(adapter.path))
        except Exception as exc:
            raise ValidationError(f"{adapter.path.name} fails the ONNX checker: {exc}") from exc
        return OnnxBaseline(adapter.path, config.threads)

    def example_inputs(self, adapter: OnnxModel) -> tuple[Tensors, str]:
        provided = adapter.example_inputs()
        if provided is not None:
            return provided, "provided"
        runner = OnnxRunner(adapter.path)
        specs = runner.inputs
        runner.close()
        unknown = sorted(set(adapter.shapes) - set(specs))
        if unknown:
            raise ConfigError(f"shapes given for unknown inputs: {', '.join(unknown)}")
        generator = np.random.default_rng(0)
        inputs: Tensors = {}
        for name, spec in specs.items():
            shape = tuple(
                adapter.shapes.get(name, [d if isinstance(d, int) else 1 for d in spec.shape])
            )
            if spec.dtype.startswith("float"):
                inputs[name] = generator.standard_normal(shape).astype(spec.dtype)
            elif spec.dtype == "bool":
                inputs[name] = np.ones(shape, dtype=bool)
            elif spec.dtype.startswith(("int", "uint")):
                inputs[name] = np.zeros(shape, dtype=spec.dtype)
            else:
                raise UnsupportedError(
                    f"cannot synthesize {spec.dtype} input {name!r}; pass example inputs"
                )
        return inputs, "synthetic"

    def _resolve(
        self, model: onnx.ModelProto, method: str, config: RunConfig
    ) -> tuple[list[onnx.NodeProto], list[str]]:
        if _is_quantized(model):
            raise UnsupportedError("the model already contains quantized operators")
        targets = _targets(model, method)
        if not targets:
            hint = (
                "convolutional models need onnx-static-int8"
                if method == "onnx-dynamic-int8"
                else "supported operators: " + ", ".join(STATIC_OPS)
            )
            raise UnsupportedError(f"{method} finds no quantizable float32 layer; {hint}")
        excluded = select_excluded([node.name for node in targets], config.exclude)
        selected = [node for node in targets if node.name not in excluded]
        if not selected:
            raise ConfigError("every quantizable layer is excluded")
        return selected, excluded

    def plan(self, adapter: OnnxModel, method: str, config: RunConfig) -> QuantizationPlan:
        model = _load(adapter.path)
        _name_nodes(model)
        selected, excluded = self._resolve(model, method, config)
        inputs = {name for node in selected for name in node.input}
        weights = sum(
            _elements(tensor)
            for tensor in model.graph.initializer
            if tensor.name in inputs
            and tensor.data_type == onnx.TensorProto.FLOAT
            and len(tensor.dims) >= 2
        )
        size = sum(file.stat().st_size for file in model_files(adapter.path))
        # float32 weights shrink from four bytes to one.
        return QuantizationPlan(
            tuple(node.name for node in selected), tuple(excluded), max(size - 3 * weights, 0)
        )

    def quantize(
        self,
        adapter: OnnxModel,
        baseline: Baseline,
        method: str,
        config: RunConfig,
        output: Path,
    ) -> QuantizedFiles:
        source = _load(adapter.path)
        _name_nodes(source)
        selected, excluded = self._resolve(source, method, config)
        original = sum(_elements(t) for t in _tensors(source) if t.data_type in _FLOAT_TYPES)
        external = baseline.size_bytes > EXTERNAL_DATA_THRESHOLD
        destination = output / MODEL_FILE
        with tempfile.TemporaryDirectory(prefix="kquant-") as temporary:
            work = Path(temporary) / "source.onnx"
            onnx.save(source, str(work), save_as_external_data=external, location="source.data")
            del source
            if method == "onnx-dynamic-int8":
                _quiet(
                    quantize_dynamic,
                    str(work),
                    str(destination),
                    op_types_to_quantize=list(DYNAMIC_OPS),
                    per_channel=config.per_channel,
                    reduce_range=config.reduce_range,
                    weight_type=QuantType.QInt8,
                    # ONNX Runtime first splits Gemm into "<name>_MatMul" and Add. Selecting by
                    # the original name would silently skip it, so exclude both names instead.
                    nodes_to_exclude=[*excluded, *(f"{name}_MatMul" for name in excluded)],
                    use_external_data_format=external,
                )
            else:
                self._static(
                    adapter, work, destination, config=config, excluded=excluded, external=external
                )
        result = _load(destination)
        if not _is_quantized(result):
            raise UnsupportedError(f"{method} left the model unchanged")
        converted = sum(
            _elements(tensor)
            for tensor in _tensors(result)
            if tensor.data_type in _INT8_TYPES and not tensor.name.endswith("zero_point")
        )
        remaining = {
            tensor.name
            for tensor in _tensors(result)
            if tensor.data_type in _FLOAT_TYPES and len(tensor.dims) >= 2
        }
        skipped = [node.name for node in selected if remaining.intersection(node.input)]
        operators = Counter(node.op_type for g in _graphs(result.graph) for node in g.node)
        return QuantizedFiles(
            primary=MODEL_FILE,
            coverage=min(converted / original, 1.0) if original else 0.0,
            details={
                "targets": [node.name for node in selected],
                "excluded": excluded,
                "not_converted": skipped,
                "operators": dict(operators.most_common()),
            },
        )

    def _static(
        self,
        adapter: OnnxModel,
        work: Path,
        destination: Path,
        *,
        config: RunConfig,
        excluded: list[str],
        external: bool,
    ) -> None:
        batches = self._calibration(adapter, config)
        prepared = work.with_name("prepared.onnx")
        _quiet(
            quant_pre_process,
            str(work),
            str(prepared),
            skip_optimization=not config.optimize_graph,
            skip_symbolic_shape=True,
            save_as_external_data=external,
        )
        remaining = {
            node.name for node in onnx.load(str(prepared), load_external_data=False).graph.node
        }
        lost = [name for name in excluded if name not in remaining]
        if lost:
            raise ConfigError(
                f"graph optimization fused excluded layer(s) {', '.join(lost)}; "
                "set optimize_graph = false to keep them separate"
            )
        _quiet(
            quantize_static,
            str(prepared),
            str(destination),
            _Reader(batches),
            quant_format=QuantFormat.QDQ,
            per_channel=config.per_channel,
            reduce_range=config.reduce_range,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            nodes_to_exclude=excluded,
            use_external_data_format=external,
            calibrate_method=_CALIBRATION[config.calibration.method],
            calibration_providers=[PROVIDER],
        )

    def _calibration(self, adapter: OnnxModel, config: RunConfig) -> list[Tensors]:
        source = adapter.calibration_batches()
        if source is None:
            raise ConfigError("onnx-static-int8 needs calibration data")
        runner = OnnxRunner(adapter.path)
        expected = runner.inputs
        runner.close()
        batches = [dict(b) for b in itertools.islice(source, config.calibration.max_batches)]
        if not batches:
            raise ConfigError("calibration data is empty")
        for index, batch in enumerate(batches):
            check_batch(batch, expected, f"calibration batch {index}")
            for name, value in batch.items():
                if np.issubdtype(value.dtype, np.floating) and not np.isfinite(value).all():
                    raise ConfigError(f"calibration batch {index}: {name!r} has NaN or infinity")
        return batches

    def load(
        self, adapter: OnnxModel | None, method: str, path: Path, config: RunConfig
    ) -> OnnxRunner:
        model_files(path)
        return OnnxRunner(path, config.threads)


def _quiet(function: Any, *args: Any, **kwargs: Any) -> None:
    """Call an upstream quantizer without its root-logger advice, and translate its errors."""
    root = logging.getLogger()
    level = root.level
    root.setLevel(logging.ERROR)
    try:
        function(*args, **kwargs)
    except Exception as exc:
        raise UnsupportedError(f"ONNX Runtime quantization failed: {exc}") from exc
    finally:
        root.setLevel(level)
