"""Artifact directories: atomic publication, manifests and checksum verification."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import shutil
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from .errors import ConfigError, ValidationError

MANIFEST = "manifest.json"
CHECKSUMS = "SHA256SUMS"
MANIFEST_VERSION = 1


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def is_confined(name: str) -> bool:
    """Whether a relative path is safe on every platform: no root, drive or parent step."""
    path = PureWindowsPath(name)
    return bool(name) and not (path.drive or path.root or ".." in path.parts)


def jsonable(value: Any) -> Any:
    """Convert to strict JSON. Non-finite floats become strings instead of invalid JSON."""
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def write_json(path: Path, value: Any) -> None:
    text = json.dumps(jsonable(value), indent=2, allow_nan=False, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


@contextmanager
def staged_directory(destination: Path) -> Iterator[Path]:
    """Yield a hidden sibling directory and rename it to ``destination`` on success.

    An existing destination is never touched, and a failure leaves nothing behind.
    """
    destination = destination.absolute()
    if destination.exists():
        raise ConfigError(f"output already exists: {destination}. Choose a new directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent))
    try:
        yield staging
        try:
            staging.rename(destination)
        except OSError as exc:
            raise ConfigError(f"cannot publish to {destination}: {exc}") from exc
    finally:
        with contextlib.suppress(OSError):
            shutil.rmtree(staging)


def require_free_space(directory: Path, needed: int) -> None:
    """Fail early when the disk clearly cannot hold the output."""
    directory = directory.absolute()
    while not directory.exists():
        directory = directory.parent
    free = shutil.disk_usage(directory).free
    if free < needed:
        raise ConfigError(
            f"not enough disk space: {needed / 1e6:.0f} MB needed, {free / 1e6:.0f} free"
        )


def inventory(directory: Path) -> dict[str, dict[str, Any]]:
    """Relative path, size and checksum of every file, external weights included."""
    return {
        path.relative_to(directory).as_posix(): {
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def write_checksums(directory: Path) -> None:
    """Write a ``sha256sum -c`` compatible list covering everything, manifest included."""
    lines = [f"{entry['sha256']}  {name}\n" for name, entry in inventory(directory).items()]
    (directory / CHECKSUMS).write_text("".join(lines), encoding="utf-8", newline="\n")


def read_manifest(directory: Path) -> dict[str, Any]:
    path = directory / MANIFEST
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValidationError(f"{directory} is not an artifact: {MANIFEST} is missing") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValidationError(f"{MANIFEST} is not valid JSON: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("manifest_version") != MANIFEST_VERSION:
        raise ValidationError(f"unsupported manifest version in {directory}")
    return manifest


def _checksums(directory: Path) -> dict[str, str]:
    try:
        lines = (directory / CHECKSUMS).read_text(encoding="utf-8").splitlines()
    except (FileNotFoundError, UnicodeDecodeError) as exc:
        raise ValidationError(f"{CHECKSUMS} is missing or unreadable") from exc
    entries = {}
    for line in lines:
        digest, separator, name = line.partition("  ")
        if not separator or not is_confined(name):
            raise ValidationError(f"invalid line in {CHECKSUMS}: {line!r}")
        entries[name] = digest
    return entries


def verify_files(directory: str | Path) -> dict[str, Any]:
    """Check every file against the recorded checksums and return the manifest."""
    directory = Path(directory)
    manifest = read_manifest(directory)
    expected = _checksums(directory)
    actual = {k: v["sha256"] for k, v in inventory(directory).items() if k != CHECKSUMS}
    problems = [f"missing: {name}" for name in sorted(expected.keys() - actual.keys())]
    problems += [f"unexpected: {name}" for name in sorted(actual.keys() - expected.keys())]
    problems += [
        f"checksum mismatch: {name}"
        for name in sorted(expected.keys() & actual.keys())
        if expected[name] != actual[name]
    ]
    files = manifest.get("files")
    if not isinstance(files, dict) or manifest.get("model_file") not in files:
        problems.append("the manifest does not list the model file")
    else:
        problems += [
            f"manifest disagrees with file: {name}"
            for name, entry in files.items()
            if not isinstance(entry, dict) or entry.get("sha256") != actual.get(name)
        ]
    if problems:
        raise ValidationError("artifact verification failed: " + "; ".join(problems))
    return manifest
