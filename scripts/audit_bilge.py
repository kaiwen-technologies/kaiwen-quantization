"""Audit existing Bilge artifacts without changing any model files."""
import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

REPO = "BILGEM-AI/Bilge-9B-base"
REVISION = "80a1afcddd45b33cebad7924d3233316d33dde88"
COMMIT = "2ce91a907516f72be176f3bd9eb39a578b033060"
BASE_NAME = "9b-80a1afcddd45-2ce91a907516-BF16.gguf"
FORMATS = (
    "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_0", "Q4_1",
    "Q4_K_S", "Q4_K_M", "Q5_0", "Q5_1", "Q5_K_S", "Q5_K_M",
    "Q6_K", "Q8_0",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_artifact(directory, fmt):
    """Validate manifest identity, required model payload and listed hashes."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for key, expected in (
        ("source_repo", REPO), ("source_revision", REVISION), ("format", fmt)
    ):
        if manifest.get(key) != expected:
            raise ValueError(f"Unexpected manifest {key}")
    files = manifest["files"]
    if not isinstance(files, dict) or not files:
        raise ValueError("Empty or invalid file inventory")
    if fmt == "NF4":
        if not any(name.endswith(".safetensors") for name in files):
            raise ValueError("No listed safetensors payload")
    else:
        model_name = f"Bilge-9B-base-{fmt}.gguf"
        if model_name not in files:
            raise ValueError("GGUF missing from manifest")
        with (directory / model_name).open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError("Invalid GGUF magic")
    total = 0
    for name, metadata in files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe manifest path: {name}")
        path = directory / relative
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"Escaping manifest path: {name}")
        if not path.is_file():
            raise ValueError(f"Missing file: {name}")
        if path.stat().st_size != metadata["bytes"]:
            raise ValueError(f"Size mismatch: {name}")
        if sha256(path) != metadata["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {name}")
        total += path.stat().st_size
    extra = sorted(
        str(p.relative_to(directory)) for p in directory.rglob("*")
        if p.is_file() and str(p.relative_to(directory)) not in files
        and p.name != "manifest.json"
    )
    return {
        "status": "PASS", "manifested_bytes": total,
        "manifest_sha256": sha256(directory / "manifest.json"),
        "unmanifested_files": extra,
        "llama_cpp_commit": manifest.get("llama_cpp_commit"),
    }


def audit(root, local_bf16=None):
    root = Path(root)
    model_dir = root / "models" / "Bilge-9B-base" / REVISION
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_repo": REPO, "source_revision": REVISION,
        "expected_llama_cpp_commit": COMMIT,
        "artifacts": {}, "scope": "file_integrity_only",
        "deferred": {"Q2_K_S": "requires_imatrix"},
    }
    for fmt in (*FORMATS, "NF4"):
        try:
            result = audit_artifact(model_dir / fmt, fmt)
            if fmt != "NF4" and result["llama_cpp_commit"] != COMMIT:
                raise ValueError("Unexpected or missing llama.cpp revision")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            result = {"status": "FAIL", "error": str(exc)}
        report["artifacts"][fmt] = result
        print(fmt, result["status"], result.get("error", ""), flush=True)
    backup = root / "source-cache" / BASE_NAME
    try:
        with backup.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError("Invalid BF16 GGUF magic")
        digest = sha256(backup)
        status = "HASH_RECORDED"
        if local_bf16 is not None:
            if sha256(Path(local_bf16)) != digest:
                raise ValueError("BF16 backup differs from local source")
            status = "MATCHES_LOCAL"
        report["bf16"] = {
            "status": status, "bytes": backup.stat().st_size, "sha256": digest
        }
    except (OSError, ValueError) as exc:
        report["bf16"] = {"status": "FAIL", "error": str(exc)}
    print("BF16", report["bf16"]["status"], flush=True)
    report["partial_directories"] = sorted(
        p.name for p in model_dir.iterdir() if p.is_dir() and ".partial" in p.name
    ) if model_dir.is_dir() else []
    report["standard_pass_count"] = sum(
        report["artifacts"][fmt]["status"] == "PASS" for fmt in FORMATS
    )
    report["status"] = "PASS" if (
        report["standard_pass_count"] == len(FORMATS)
        and report["bf16"]["status"] == "MATCHES_LOCAL"
    ) else "REVIEW_REQUIRED"
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = reports / f"bilge-9b-artifact-audit-{stamp}.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("AUDIT", report["status"], output, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--local-bf16", type=Path)
    args = parser.parse_args()
    result = audit(args.root, args.local_bf16)
    raise SystemExit(0 if result["status"] == "PASS" else 1)
