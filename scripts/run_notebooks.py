"""Run every notebook from top to bottom in a temporary directory. Needs nbclient and ipykernel."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent

for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
    notebook = nbformat.read(path, as_version=4)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        client = NotebookClient(notebook, timeout=600, resources={"metadata": {"path": directory}})
        client.execute()
    print(f"{path.name}: {time.perf_counter() - start:.0f} s, all cells ran")
