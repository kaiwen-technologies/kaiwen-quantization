"""Small ONNX graphs built in code."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .data import FEATURES, classifier_weights


def _save(graph: onnx.GraphProto, path: Path, **kwargs) -> Path:
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, str(path), **kwargs)
    return path


def _init(name: str, value: np.ndarray) -> onnx.TensorProto:
    return numpy_helper.from_array(np.ascontiguousarray(value), name)


def classifier(path: Path, *, named: bool = True, external: bool = False) -> Path:
    """MatMul + Add, Relu, Gemm with a dynamic batch axis."""
    w1, b1, w2, b2 = classifier_weights()
    names = ["encoder", "shift", "relu", "head"] if named else [""] * 4
    nodes = [
        helper.make_node("MatMul", ["x", "w1"], ["h0"], name=names[0]),
        helper.make_node("Add", ["h0", "b1"], ["h1"], name=names[1]),
        helper.make_node("Relu", ["h1"], ["h2"], name=names[2]),
        helper.make_node("Gemm", ["h2", "w2", "b2"], ["logits"], name=names[3], transB=1),
    ]
    graph = helper.make_graph(
        nodes,
        "classifier",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", FEATURES])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", w2.shape[0]])],
        [_init("w1", w1.T), _init("b1", b1), _init("w2", w2), _init("b2", b2)],
    )
    options = {}
    if external:
        options = {"save_as_external_data": True, "location": "weights.bin", "size_threshold": 0}
    return _save(graph, path, **options)


def convnet(path: Path) -> Path:
    generator = np.random.default_rng(3)
    kernel = generator.normal(scale=0.1, size=(16, 3, 3, 3)).astype(np.float32)
    dense = generator.normal(scale=0.1, size=(16, 4)).astype(np.float32)
    nodes = [
        helper.make_node("Conv", ["x", "k"], ["c"], name="conv", pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c"], ["r"], name="relu"),
        helper.make_node("GlobalAveragePool", ["r"], ["p"], name="pool"),
        helper.make_node("Flatten", ["p"], ["f"], name="flat"),
        helper.make_node("MatMul", ["f", "d"], ["y"], name="fc"),
    ]
    graph = helper.make_graph(
        nodes,
        "convnet",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 16, 16])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        [_init("k", kernel), _init("d", dense)],
    )
    return _save(graph, path)


def streaming(path: Path) -> Path:
    """A recurrent cell with explicit state: h' = tanh(xW + hU)."""
    generator = np.random.default_rng(4)
    nodes = [
        helper.make_node("MatMul", ["x", "w"], ["a"], name="input_proj"),
        helper.make_node("MatMul", ["h_in", "u"], ["b"], name="state_proj"),
        helper.make_node("Add", ["a", "b"], ["s"], name="sum"),
        helper.make_node("Tanh", ["s"], ["h_out"], name="tanh"),
        helper.make_node("MatMul", ["h_out", "v"], ["y"], name="output_proj"),
    ]

    def value(name: str, size: int) -> onnx.ValueInfoProto:
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, size])

    def weight(name: str, rows: int, columns: int) -> onnx.TensorProto:
        scale = 1 / np.sqrt(rows)
        return _init(name, generator.normal(scale=scale, size=(rows, columns)).astype(np.float32))

    graph = helper.make_graph(
        nodes,
        "streaming",
        [value("x", 40), value("h_in", 64)],
        [value("y", 8), value("h_out", 64)],
        [weight("w", 40, 64), weight("u", 64, 64), weight("v", 64, 8)],
    )
    return _save(graph, path)


def token_lstm(path: Path) -> Path:
    """Integer tokens through Gather (embedding) and LSTM."""
    generator = np.random.default_rng(6)

    def weight(name: str, *shape: int) -> onnx.TensorProto:
        return _init(name, generator.normal(scale=0.2, size=shape).astype(np.float32))

    nodes = [
        helper.make_node("Gather", ["table", "tokens"], ["e"], name="embedding"),
        helper.make_node("LSTM", ["e", "w", "r"], ["y"], name="lstm", hidden_size=32),
    ]
    graph = helper.make_graph(
        nodes,
        "token_lstm",
        [helper.make_tensor_value_info("tokens", TensorProto.INT64, [6, 1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [6, 1, 1, 32])],
        [weight("table", 50, 24), weight("w", 1, 128, 24), weight("r", 1, 128, 32)],
    )
    return _save(graph, path)


def upsampler(path: Path) -> Path:
    kernel = np.random.default_rng(7).normal(scale=0.2, size=(8, 4, 4, 4)).astype(np.float32)
    node = helper.make_node("ConvTranspose", ["x", "k"], ["y"], name="up", strides=[2, 2])
    graph = helper.make_graph(
        [node],
        "upsampler",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 18, 18])],
        [_init("k", kernel)],
    )
    return _save(graph, path)
