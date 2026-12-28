"""Custom PyTorch adapters used by the tests."""

from collections.abc import Mapping

import numpy as np
import torch
from torch import nn

from kaiwen_quantization import TorchModel
from kaiwen_quantization.adapters import Predict
from kaiwen_quantization.evaluation.metrics import accuracy

from .data import FEATURES, classifier_weights, samples


class Classifier(nn.Module):
    def __init__(self, hidden: int = 256) -> None:
        super().__init__()
        self.encoder = nn.Linear(FEATURES, hidden)
        self.head = nn.Linear(hidden, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.relu(self.encoder(x)))


class ClassifierAdapter(TorchModel):
    name = "torch-classifier"
    output_names = ("logits",)
    data_ids = {"evaluation": "synthetic:seed-12"}  # noqa: RUF012

    def build(self) -> nn.Module:
        model = Classifier()
        weights = [torch.from_numpy(np.ascontiguousarray(w)) for w in classifier_weights()]
        names = ("encoder.weight", "encoder.bias", "head.weight", "head.bias")
        model.load_state_dict(dict(zip(names, weights, strict=True)))
        return model

    def example_inputs(self) -> dict[str, np.ndarray]:
        return {"x": samples(4, 11)[0]}

    def evaluate(self, predict: Predict) -> Mapping[str, float]:
        x, labels = samples(400, 12)
        return {"accuracy": accuracy(labels, predict({"x": x})["logits"].argmax(-1))}


class TiedLanguageModel(nn.Module):
    """Embedding and output projection share one weight; also has a top-level parameter."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(50, 32)
        self.block = nn.GRU(32, 32, batch_first=True)
        self.project = nn.Linear(32, 32)
        self.head = nn.Linear(32, 50, bias=False)
        self.head.weight = self.embedding.weight
        self.scale = nn.Parameter(torch.tensor([0.5]))

    def forward(self, tokens: torch.Tensor, state: torch.Tensor):
        hidden, state = self.block(self.embedding(tokens), state)
        return self.head(self.project(hidden) * self.scale), state


class LanguageModelAdapter(TorchModel):
    name = "tied-lm"
    output_names = ("logits", "state_out")
    state = {"state_out": "state"}  # noqa: RUF012

    def build(self) -> nn.Module:
        torch.manual_seed(0)
        return TiedLanguageModel()

    def example_inputs(self) -> dict[str, np.ndarray]:
        return {
            "tokens": np.arange(6, dtype=np.int64).reshape(1, 6),
            "state": np.zeros((1, 1, 32), dtype=np.float32),
        }


def broken_factory() -> str:
    return "not an adapter"
