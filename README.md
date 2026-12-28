# Kaiwen Quantization

Shrink ONNX and PyTorch models, measure what changed, and reject the result when quality drops too far.

Kaiwen Quantization is a small Python toolkit around ONNX Runtime and TorchAO. For every run it saves the quantized model, reloads it, compares it with the original on the same inputs, applies your limits, and records how the artifact was made.

[PyPI](https://pypi.org/project/kaiwen-quantization/) | [Documentation](https://quantization.kaiwen.com.tr) | [Changelog](https://github.com/kaiwen-technologies/kaiwen-quantization/blob/main/CHANGELOG.md)

**Status:** alpha, version 0.1.0. The API may change before 1.0.

## Install

Python 3.11 to 3.14, Windows or Linux.

```bash
pip install "kaiwen-quantization[onnx]"
```

Use the `torch` extra for PyTorch, or `onnx,torch` for both. Then check your machine:

```bash
kquant doctor
```

## Use

```bash
kquant inspect model.onnx
kquant quantize model.onnx --method onnx-dynamic-int8 --output outputs/int8
kquant verify outputs/int8
```

Add labelled data and a limit, and the result can pass or fail:

```toml
schema_version = 1

[model]
path = "model.onnx"

[quantization]
method = "onnx-static-int8"

[calibration]
data = "calibration.npz"

[evaluation]
data = "evaluation.npz"

[gates.metrics.accuracy]
max_decrease = 0.01
```

```bash
kquant quantize run.toml --output outputs/static --strict
```

Without a task metric the status is `unverified`, never `passed`.

For a custom PyTorch model, write an adapter:

```python
import numpy as np
import kaiwen_quantization as kq


class MyModel(kq.TorchModel):
    def build(self):
        return load_my_network()

    def example_inputs(self):
        return {"features": np.zeros((1, 40), dtype=np.float32)}


config = kq.RunConfig(method="torch-int8-weight-only")
result = kq.quantize(MyModel(), config, "outputs/int8")
```

Runnable versions are in [examples](https://github.com/kaiwen-technologies/kaiwen-quantization/tree/main/examples), [recipes](https://github.com/kaiwen-technologies/kaiwen-quantization/tree/main/recipes) and [notebooks](https://github.com/kaiwen-technologies/kaiwen-quantization/tree/main/notebooks).

## Methods

| Method | CPU | CUDA |
| --- | --- | --- |
| `onnx-dynamic-int8` | Tested | Unsupported |
| `onnx-static-int8` | Tested | Unsupported |
| `torch-int8-weight-only` | Tested | Experimental |
| `torch-fp16` | Tested | Experimental |
| `torch-bf16` | Tested | Experimental |

INT4, GPTQ, AWQ, GGUF, FP8 and quantization-aware training are not implemented. Smaller models are not always faster: weight-only INT8, FP16 and BF16 can be slower on a CPU. The toolkit measures this for you.

## Documentation

The documentation is at [quantization.kaiwen.com.tr](https://quantization.kaiwen.com.tr). Its source is in [website/src/content/docs](https://github.com/kaiwen-technologies/kaiwen-quantization/tree/main/website/src/content/docs).

## Development

```bash
uv sync --all-extras
uv run pytest
```

[CONTRIBUTING.md](https://github.com/kaiwen-technologies/kaiwen-quantization/blob/main/CONTRIBUTING.md) covers all checks and the website. Report vulnerabilities as described in [SECURITY.md](https://github.com/kaiwen-technologies/kaiwen-quantization/blob/main/SECURITY.md).

## License

[Apache-2.0](https://github.com/kaiwen-technologies/kaiwen-quantization/blob/main/LICENSE). Backends are separate packages with their own licenses. No model weights are included.
