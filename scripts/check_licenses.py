"""List the licenses of the installed runtime dependencies and fail on any not accepted here."""

from __future__ import annotations

import re
import sys
from importlib.metadata import PackageNotFoundError, distribution

PROJECT = "kaiwen-quantization"

ACCEPTED = {
    "0BSD",
    "Apache-2.0",
    "Apache-2.0 WITH LLVM-exception",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "BSL-1.0",
    "CC0-1.0",
    "ISC",
    "MIT",
    "PSF-2.0",
    "Zlib",
}

# Metadata without a valid SPDX expression. Each entry was checked against the license file.
REVIEWED = {
    "flatbuffers": "Apache-2.0",
    "jinja2": "BSD-3-Clause",
    "mpmath": "BSD-3-Clause",
    "onnxruntime": "MIT",
    "safetensors": "Apache-2.0",
    "sympy": "BSD-3-Clause",
    "torchao": "BSD-3-Clause",
}


def runtime_dependencies() -> dict[str, str]:
    """Map every installed dependency of all extras to its license expression."""
    found: dict[str, str] = {}
    queue = [PROJECT]
    while queue:
        name = re.sub(r"[-_.]+", "-", queue.pop()).lower()
        if name in found:
            continue
        try:
            dist = distribution(name)
        except PackageNotFoundError:
            continue  # Not needed on this platform or Python version.
        legacy = dist.metadata.get("License", "")
        found[name] = (
            dist.metadata.get("License-Expression")
            or (legacy if legacy in ACCEPTED else None)
            or REVIEWED.get(name, "unknown")
        )
        for requirement in dist.requires or []:
            # Extras of other packages are not installed by this project.
            if name == PROJECT or "extra ==" not in requirement:
                queue.append(re.split(r"[^A-Za-z0-9_.-]", requirement, maxsplit=1)[0])
    del found[PROJECT]
    return found


def is_accepted(expression: str) -> bool:
    groups = expression.replace("(", "").replace(")", "").split(" AND ")
    return all(any(part.strip() in ACCEPTED for part in group.split(" OR ")) for group in groups)


def main() -> int:
    found = runtime_dependencies()
    missing = {"numpy", "psutil", "onnx", "onnxruntime", "torch", "torchao", "safetensors"} - set(
        found
    )
    if missing:
        print(f"install all extras first, missing: {', '.join(sorted(missing))}", file=sys.stderr)
        return 2
    for name, license_ in sorted(found.items()):
        print(f"{name:20} {license_}")
    rejected = [name for name, license_ in found.items() if not is_accepted(license_)]
    if rejected:
        print(f"not accepted: {', '.join(sorted(rejected))}", file=sys.stderr)
    return 1 if rejected else 0


if __name__ == "__main__":
    raise SystemExit(main())
