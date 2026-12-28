"""Set the version and date its changelog entry. Merging the result into main publishes it."""

from __future__ import annotations

import argparse
import datetime
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INIT = ROOT / "src/kaiwen_quantization/__init__.py"
CHANGELOG = ROOT / "CHANGELOG.md"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="for example 0.1.1")
    version = parser.parse_args().version
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise SystemExit("the version must look like 0.1.1")

    changelog = CHANGELOG.read_text(encoding="utf-8")
    heading = f"## {version} (unreleased)"
    if heading not in changelog:
        raise SystemExit(f'describe the changes under "{heading}" in CHANGELOG.md first')
    today = datetime.datetime.now(tz=datetime.UTC).date().isoformat()
    source = INIT.read_text(encoding="utf-8")
    source, count = re.subn(
        r'^__version__ = "[^"]+"$', f'__version__ = "{version}"', source, flags=re.MULTILINE
    )
    if count != 1:
        raise SystemExit("version not found in __init__.py")

    INIT.write_text(source, encoding="utf-8", newline="\n")
    changelog = changelog.replace(heading, f"## {version} ({today})")
    CHANGELOG.write_text(changelog, encoding="utf-8", newline="\n")
    print(f"{version} is ready. Merge this change into main to publish it.")


if __name__ == "__main__":
    main()
