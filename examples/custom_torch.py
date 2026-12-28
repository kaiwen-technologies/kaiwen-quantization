"""Quantize a custom PyTorch model through an adapter.

    python examples/custom_torch.py
    kquant quantize examples/custom_torch.py:SequenceClassifier \\
        --method torch-int8-weight-only --output outputs/torch/cli

The first run trains a small model on synthetic data for about ten seconds and stores it as
safetensors. Needs ``kaiwen-quantization[torch]``.
"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn

import kaiwen_quantization as kq
from kaiwen_quantization.evaluation.metrics import accuracy, macro_f1

WEIGHTS = Path("outputs/torch/weights.safetensors")
STEPS, FEATURES, CLASSES = 50, 40, 8


class Network(nn.Module):
    """Any nn.Module works. Quantization never needs to know the architecture."""

    def __init__(self, width: int = 256) -> None:
        super().__init__()
        self.project = nn.Linear(FEATURES, width)
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(width, CLASSES)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(self.project(features)).mean(dim=1))


def samples(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """One fixed spectrogram-like pattern per class, buried in noise."""
    patterns = np.random.default_rng(0).normal(size=(CLASSES, STEPS, FEATURES))
    generator = np.random.default_rng(seed)
    labels = generator.integers(0, CLASSES, count)
    noise = generator.normal(scale=2.0, size=(count, STEPS, FEATURES))
    return (patterns[labels] + noise).astype(np.float32), labels


def train() -> None:
    torch.manual_seed(0)
    torch.set_num_threads(4)
    model = Network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for step in range(80):
        features, labels = samples(16, seed=1000 + step)
        loss = nn.functional.cross_entropy(
            model(torch.from_numpy(features)), torch.from_numpy(labels)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    save_file(model.state_dict(), str(WEIGHTS))


class SequenceClassifier(kq.TorchModel):
    """The adapter: how to build the model, feed it and judge it."""

    name = "sequence-classifier"
    output_names = ("logits",)
    data_ids = {"evaluation": "synthetic, seed 5, 512 samples"}

    def build(self) -> nn.Module:
        if not WEIGHTS.exists():
            train()
        model = Network()
        model.load_state_dict(load_file(str(WEIGHTS)))
        return model

    def example_inputs(self) -> dict[str, np.ndarray]:
        return {"features": samples(1, seed=4)[0]}

    def evaluate(self, predict) -> Mapping[str, float]:
        features, labels = samples(512, seed=5)
        batches = [predict({"features": part})["logits"] for part in np.split(features, 16)]
        predictions = np.concatenate(batches).argmax(axis=-1)
        return {
            "accuracy": accuracy(labels, predictions),
            "macro_f1": macro_f1(labels, predictions),
        }


def main() -> None:
    config = kq.RunConfig(
        method="torch-int8-weight-only",
        exclude=("head",),
        threads=4,
        gates=kq.GateConfig(
            # nn.MultiheadAttention keeps its input projections in a plain parameter, which
            # stays float32, so this model shrinks less than fourfold.
            max_size_ratio=0.6,
            metrics={"accuracy": kq.MetricGate(max_decrease=0.01)},
        ),
    )
    adapter = SequenceClassifier()
    result = kq.quantize(adapter, config, "outputs/torch/int8")
    print((result.directory / "report.md").read_text(encoding="utf-8"))

    # Artifacts hold weights only, so reloading takes the adapter as well.
    model = kq.load(result.directory, adapter)
    print("logits:", model(adapter.example_inputs())["logits"].round(3))
    model.close()


if __name__ == "__main__":
    main()
