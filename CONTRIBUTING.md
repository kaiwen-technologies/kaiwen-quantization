# Contributing

Bug reports and focused pull requests are welcome. For a new method or backend, please open an issue first.

## Python package

You need [uv](https://docs.astral.sh/uv/). It installs the right Python version and locked dependencies.

```bash
uv sync --all-extras
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

Tests build their own small models, so they need no downloads. GPU tests run only when PyTorch finds a CUDA device:

```bash
uv run pytest -m gpu
```

After changing the command line, the public API or the list of methods, update the reference pages:

```bash
uv run python scripts/generate_reference.py
```

## Website

You need [pnpm](https://pnpm.io/) 11. It downloads the matching Node.js version by itself.

```bash
cd website
pnpm install
pnpm dev
```

Search works only in a finished build, because the index is created from it:

```bash
pnpm build
pnpm check
pnpm lint
pnpm links
pnpm exec playwright install chromium
pnpm test
```

## Pull requests

- `main` accepts changes only through pull requests with passing checks. Create a branch from it and use a short prefix such as `feat/`, `fix/` or `docs/`.
- Write commit messages in the style of [Conventional Commits](https://www.conventionalcommits.org/).
- Add a test for every change in behaviour, and a line in `CHANGELOG.md` when users will notice it.
- Describe how you checked the change. If something was not tested, say so.
- Mark a method as tested only when the automated tests quantize, save, reload and compare a model with it.

Do not commit model weights, datasets, credentials or generated output. New dependencies need a reason, active maintenance and a license that is compatible with Apache-2.0.

By contributing, you agree that your work is licensed under [Apache-2.0](https://github.com/kaiwen-technologies/kaiwen-quantization/blob/main/LICENSE).
