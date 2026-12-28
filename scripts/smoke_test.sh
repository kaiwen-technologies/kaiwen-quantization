#!/usr/bin/env bash
# Installs each given distribution into its own clean environment and uses it from outside the
# repository. Usage: scripts/smoke_test.sh dist/*.whl dist/*.tar.gz
set -euo pipefail

repository=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
index=0

for file in "$@"; do
  file=$(cd "$(dirname "$file")" && pwd)/$(basename "$file")
  if command -v cygpath > /dev/null; then file=$(cygpath -m "$file"); fi
  index=$((index + 1))
  mkdir "$work/$index"
  cd "$work/$index"
  uv venv --quiet --no-project --python 3.12 env
  bin=env/bin
  if [ -d env/Scripts ]; then bin=env/Scripts; fi

  echo "== $(basename "$file"): base install"
  uv pip install --quiet --python env "$file"
  "$bin/kquant" --version
  "$bin/kquant" doctor

  echo "== $(basename "$file"): onnx extra"
  uv pip install --quiet --python env "${file}[onnx]"
  cp -r "$repository/examples" "$repository/recipes" .
  "$bin/python" examples/onnx_classifier.py
  "$bin/kquant" quantize outputs/onnx/model.onnx --method onnx-dynamic-int8 --output dynamic
  "$bin/kquant" verify dynamic
  uv pip check --python env
  cd "$repository"
done
