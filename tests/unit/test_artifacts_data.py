import json

import numpy as np
import pytest

from kaiwen_quantization import ConfigError, NpzDataset, ValidationError
from kaiwen_quantization import artifacts as a
from kaiwen_quantization.adapters import load_factory, load_reference
from kaiwen_quantization.reporting import table


def _artifact(root):
    with a.staged_directory(root) as staging:
        (staging / "model.onnx").write_bytes(b"weights")
        files = a.inventory(staging)
        manifest = {"manifest_version": 1, "model_file": "model.onnx", "files": files}
        a.write_json(staging / a.MANIFEST, manifest)
        a.write_checksums(staging)
    return root


def test_publish_is_atomic(tmp_path):
    with pytest.raises(RuntimeError), a.staged_directory(tmp_path / "out") as staging:
        (staging / "partial").write_text("x")
        raise RuntimeError
    assert list(tmp_path.iterdir()) == []


def test_verify_detects_changes(tmp_path):
    root = _artifact(tmp_path / "out")
    a.verify_files(root)
    (root / "extra").write_text("x")
    with pytest.raises(ValidationError, match="unexpected: extra"):
        a.verify_files(root)
    (root / "extra").unlink()
    (root / "model.onnx").write_bytes(b"tampered")
    with pytest.raises(ValidationError, match=r"mismatch: model\.onnx"):
        a.verify_files(root)
    (root / "model.onnx").unlink()
    with pytest.raises(ValidationError, match="missing"):
        a.verify_files(root)


@pytest.mark.parametrize("name", ["../x", "/etc/passwd", "C:\\x", "..\\x"])
def test_checksum_paths_stay_inside(tmp_path, name):
    root = _artifact(tmp_path / "out")
    (root / a.CHECKSUMS).write_text(f"{'0' * 64}  {name}\n")
    with pytest.raises(ValidationError, match="invalid line"):
        a.verify_files(root)


def test_manifest_errors(tmp_path):
    with pytest.raises(ValidationError, match="not an artifact"):
        a.read_manifest(tmp_path)
    (tmp_path / a.MANIFEST).write_text("{")
    with pytest.raises(ValidationError, match="valid JSON"):
        a.read_manifest(tmp_path)
    (tmp_path / a.MANIFEST).write_text('{"manifest_version": 9}')
    with pytest.raises(ValidationError, match="version"):
        a.read_manifest(tmp_path)


def test_json_is_strict(tmp_path):
    a.write_json(tmp_path / "x.json", {"v": float("inf"), "t": (1, 2)})
    assert json.loads((tmp_path / "x.json").read_text()) == {"v": "inf", "t": [1, 2]}


def test_disk_space_check(tmp_path):
    a.require_free_space(tmp_path / "missing" / "child", 1)
    with pytest.raises(ConfigError, match="disk space"):
        a.require_free_space(tmp_path, 10**18)


def test_npz_batches(tmp_path):
    np.savez(tmp_path / "d.npz", x=np.arange(5), y=np.arange(5))
    batches = list(NpzDataset(tmp_path / "d.npz", batch_size=2))
    assert [len(b["x"]) for b in batches] == [2, 2, 1]


def test_npz_rejects_unsafe_or_malformed(tmp_path):
    np.savez(tmp_path / "pickle.npz", x=np.array([{"a": 1}], dtype=object))
    np.savez(tmp_path / "uneven.npz", x=np.arange(2), y=np.arange(3))
    np.savez(tmp_path / "scalar.npz", x=np.float32(1))
    np.save(tmp_path / "single.npy", np.arange(2))
    (tmp_path / "text.npz").write_text("hello")
    for name in ("pickle.npz", "uneven.npz", "scalar.npz", "single.npy", "text.npz", "none.npz"):
        with pytest.raises(ConfigError):
            NpzDataset(tmp_path / name)


def test_references(tmp_path):
    (tmp_path / "mod.py").write_text("def build():\n    return 1\n")
    assert load_reference(f"{tmp_path / 'mod.py'}:build")() == 1
    with pytest.raises(ConfigError, match="must return a ModelAdapter"):
        load_factory(f"{tmp_path / 'mod.py'}:build")
    for bad in ("nocolon", f"{tmp_path / 'mod.py'}:nope", "missing.py:x", "no_such_module:x"):
        with pytest.raises(ConfigError):
            load_reference(bad)


def test_markdown_cells_are_escaped():
    assert "a\\|b &lt;img&gt;" in table(("h",), [("a|b\n<img>",)])
