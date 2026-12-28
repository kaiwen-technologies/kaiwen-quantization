# Security policy

## Supported versions

Only the latest version receives fixes.

## Reporting a vulnerability

Please do not open a public issue. Use [private vulnerability reporting](https://github.com/kaiwen-technologies/kaiwen-quantization/security/advisories/new) on GitHub.

Include the version, the steps to reproduce, and the impact you expect. Remove private models, data and credentials.

## Checking a download

Releases are built and uploaded by the [release workflow](https://github.com/kaiwen-technologies/kaiwen-quantization/blob/main/.github/workflows/release.yml), without stored passwords or tokens. PyPI and the GitHub release contain the same files, and each GitHub release lists their checksums in `SHA256SUMS`.

## What the toolkit protects against

- **Unsafe weights.** PyTorch artifacts are read and written as safetensors. The toolkit never unpickles files, and `.npz` files with Python objects are rejected.
- **Paths outside the model.** External data references in ONNX files and names in checksum files may not leave their directory.
- **Unexpected code.** A configuration file that references Python code needs `--trust-code`. Code is never loaded from model metadata.
- **Lost data.** Input files are never written, and existing output directories are never changed.
- **Leaks in reports.** Manifests and reports leave out paths, user names, host names, environment variables and data samples.
- **Network access.** The toolkit makes no network requests and has no telemetry.

## What it does not protect against

- **Your own code.** Adapters, evaluators and factories run with your permissions. So does any reference you type on the command line.
- **Hostile models.** ONNX Runtime and PyTorch parse and run the models you give them. Use an isolated environment for models from untrusted sources.
- **Forged artifacts.** Checksums detect damage, not authorship. Get artifacts from a source you trust.
- **Resource exhaustion.** Disk and memory checks are estimates.
