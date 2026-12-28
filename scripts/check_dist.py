"""Check a built wheel and sdist: names, version, metadata, contents, then write checksums."""

from __future__ import annotations

import argparse
import hashlib
import re
import tarfile
import zipfile
from email.parser import Parser
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
SDIST_ROOTS = {"src", "tests", "examples", "recipes"}
SDIST_FILES = {
    "PKG-INFO",
    "README.md",
    "LICENSE",
    "CHANGELOG.md",
    "SECURITY.md",
    "pyproject.toml",
    ".gitignore",
}
SUFFIXES = {".py", ".toml", ".typed"}


def source_version() -> str:
    text = (ROOT / "src/kaiwen_quantization/__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__ = "([^"]+)"$', text, re.MULTILINE)
    if not match:
        raise SystemExit("version not found in __init__.py")
    return match[1]


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"distribution check failed: {message}")


def check_wheel(path: Path, version: str) -> None:
    info = f"kaiwen_quantization-{version}.dist-info/"
    with zipfile.ZipFile(path) as wheel:
        names = set(wheel.namelist())
        for name in names:
            allowed = name.startswith(info) or (
                name.startswith("kaiwen_quantization/") and PurePosixPath(name).suffix in SUFFIXES
            )
            check(allowed, f"unexpected file in wheel: {name}")
        expected = {
            path.relative_to(ROOT / "src").as_posix()
            for path in (ROOT / "src/kaiwen_quantization").rglob("*")
            if path.suffix in SUFFIXES
        }
        check(expected <= names, f"missing from wheel: {sorted(expected - names)}")
        license_ = wheel.read(f"{info}licenses/LICENSE")
        check(license_ == (ROOT / "LICENSE").read_bytes(), "LICENSE differs from the repository")
        entry_points = wheel.read(f"{info}entry_points.txt").decode()
        check("kquant = kaiwen_quantization.cli:main" in entry_points, "kquant command missing")
        metadata = Parser().parsestr(wheel.read(f"{info}METADATA").decode())
    check(metadata["Name"] == "kaiwen-quantization", "wrong name")
    check(metadata["Version"] == version, "wrong version")
    check(metadata["License-Expression"] == "Apache-2.0", "wrong license expression")
    check(metadata["Description-Content-Type"] == "text/markdown", "README is not Markdown")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    check(metadata.get_payload().strip() == readme.strip(), "README differs from the repository")
    check(metadata.get_all("Provides-Extra") == ["onnx", "torch"], "unexpected extras")


def check_sdist(path: Path, version: str) -> None:
    with tarfile.open(path) as archive:
        for member in archive.getmembers():
            root, _, name = member.name.partition("/")
            check(root == f"kaiwen_quantization-{version}", f"unexpected root: {root}")
            check(member.isfile(), f"not a regular file: {member.name}")
            in_tree = name.split("/")[0] in SDIST_ROOTS and PurePosixPath(name).suffix in SUFFIXES
            check(in_tree or name in SDIST_FILES, f"unexpected file in sdist: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tag", help="release tag that must match the version, such as v0.1.0")
    args = parser.parse_args()

    version = source_version()
    if args.tag is not None:
        check(args.tag == f"v{version}", f"tag {args.tag} does not match version {version}")
        heading = rf"^## {re.escape(version)} \(\d{{4}}-\d{{2}}-\d{{2}}\)$"
        changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        check(
            bool(re.search(heading, changelog, re.MULTILINE)),
            f"CHANGELOG.md has no dated entry for {version}",
        )

    stem = f"kaiwen_quantization-{version}"
    wheel = args.directory / f"{stem}-py3-none-any.whl"
    sdist = args.directory / f"{stem}.tar.gz"
    found = {path.name for path in args.directory.iterdir()} - {"SHA256SUMS", ".gitignore"}
    check(found == {wheel.name, sdist.name}, f"unexpected files: {sorted(found)}")
    check_wheel(wheel, version)
    check_sdist(sdist, version)

    lines = [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in (wheel, sdist)
    ]
    (args.directory / "SHA256SUMS").write_text("".join(lines), encoding="utf-8", newline="\n")
    print("".join(lines), end="")


if __name__ == "__main__":
    main()
