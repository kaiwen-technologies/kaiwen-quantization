"""Quantize an ONNX classifier to INT8 with static calibration and an accuracy gate.

    python examples/onnx_classifier.py

Everything is generated locally. The files under ``outputs/onnx`` are also what the ONNX
recipes use, so run this once before trying them. Needs ``kaiwen-quantization[onnx]``.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

import kaiwen_quantization as kq

OUTPUT = Path("outputs/onnx")
FEATURES, HIDDEN, CLASSES = 256, 2048, 10


def samples(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Noisy points around one fixed center per class."""
    centers = np.random.default_rng(0).normal(size=(CLASSES, FEATURES))
    generator = np.random.default_rng(seed)
    labels = generator.integers(0, CLASSES, count)
    noise = generator.normal(scale=4.0, size=(count, FEATURES))
    return (centers[labels] + noise).astype(np.float32), labels


def create_model(path: Path) -> None:
    """Random ReLU features with a least-squares classifier on top."""
    generator = np.random.default_rng(1)
    encoder = generator.normal(scale=FEATURES**-0.5, size=(FEATURES, HIDDEN)).astype(np.float32)
    x, labels = samples(8000, seed=2)
    hidden = np.maximum(x @ encoder, 0)
    targets = np.eye(CLASSES)[labels] - 1 / CLASSES
    penalty = 100 * np.eye(HIDDEN)
    head = np.linalg.solve(hidden.T @ hidden + penalty, hidden.T @ targets).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["features", "encoder.weight"], ["h"], name="encoder"),
            helper.make_node("Relu", ["h"], ["r"], name="relu"),
            helper.make_node("MatMul", ["r", "head.weight"], ["logits"], name="head"),
        ],
        "classifier",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", FEATURES])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", CLASSES])],
        [
            numpy_helper.from_array(encoder, "encoder.weight"),
            numpy_helper.from_array(head, "head.weight"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def create_files(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    create_model(directory / "model.onnx")
    # Calibration and evaluation data must not overlap.
    calibration, _ = samples(256, seed=3)
    np.savez(directory / "calibration.npz", features=calibration)
    evaluation, labels = samples(2000, seed=4)
    np.savez(directory / "evaluation.npz", features=evaluation, labels=labels)


def main() -> None:
    create_files(OUTPUT)
    config = kq.load_config("recipes/onnx-static-int8.toml")
    adapter = kq.adapter_from_config(config.source)
    result = kq.quantize(adapter, config.run, OUTPUT / "static-int8")
    size, metrics = result.report["size"], result.report["metrics"]
    print(f"status:   {result.status}")
    print(f"size:     {size['baseline_bytes']} -> {size['candidate_bytes']} bytes")
    print(f"accuracy: {metrics['baseline']['accuracy']} -> {metrics['candidate']['accuracy']}")
    print(f"report:   {result.directory / 'report.md'}")


if __name__ == "__main__":
    main()
