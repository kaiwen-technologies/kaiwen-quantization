# Changelog

This project follows [Semantic Versioning](https://semver.org/). Before 1.0, minor versions may contain breaking changes, which are listed here.

## 0.1.0 (2026-12-28)

First version of the toolkit.

- ONNX dynamic and static INT8 quantization through ONNX Runtime, on the CPU.
- PyTorch INT8 weight-only quantization through TorchAO, and FP16 and BF16 conversion. CUDA is experimental.
- Adapters for custom PyTorch models and ONNX files, including streaming models with state.
- Calibration, layer exclusion, benchmarks, task metrics and configurable gates.
- Automatic search over the implemented methods, with limits on candidates and time.
- Artifacts with a manifest, checksums and reports, published in one step.
- The `kquant` command, a Python API, TOML configuration, examples and two notebooks.
