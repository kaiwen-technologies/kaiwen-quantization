"""Adapter for a Hugging Face encoder.

    pip install transformers
    kquant quantize examples/huggingface_bert.py:TinyBert \\
        --method torch-int8-weight-only --output outputs/bert

This uses a small randomly initialized model so that nothing is downloaded. For a real
checkpoint, replace the body of ``build`` with::

    return AutoModelForSequenceClassification.from_pretrained(
        "org/model", revision="<commit>", use_safetensors=True, trust_remote_code=False
    )

and implement ``evaluate`` with your own labelled data.
"""

import numpy as np
import torch
from transformers import BertConfig, BertForSequenceClassification

import kaiwen_quantization as kq


class TinyBert(kq.TorchModel):
    name = "tiny-bert"

    def build(self) -> torch.nn.Module:
        torch.manual_seed(0)
        config = BertConfig(
            vocab_size=2000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=1024,
            num_labels=3,
        )
        return BertForSequenceClassification(config)

    def example_inputs(self) -> dict[str, np.ndarray]:
        tokens = np.random.default_rng(0).integers(5, 2000, size=(1, 64))
        return {"input_ids": tokens, "attention_mask": np.ones_like(tokens)}
