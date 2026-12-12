"""Run reproducible CPU-only llama-bench on the audited Bilge GGUF artifacts."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REV = "80a1afcddd45b33cebad7924d3233316d33dde88"
COMMIT = "2ce91a907516f72be176f3bd9eb39a578b033060"
BASE = "9b-80a1afcddd45-2ce91a907516-BF16.gguf"
FORMATS = ("BF16", "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_0",
           "Q4_1", "Q4_K_S", "Q4_K_M", "Q5_0", "Q5_1", "Q5_K_S",
           "Q5_K_M", "Q6_K", "Q8_0")
FIELDS = ("format", "bytes", "sha256", "pp512_ts", "pp512_stddev",
          "tg64_ts", "tg64_stddev")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def put(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def capture(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def run(args):
    root, work = args.root, args.work
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    if audit["status"] != "PASS" or audit["source_revision"] != REV:
        raise ValueError("Expected successful source-revision audit")
    if audit["bf16"]["status"] != "MATCHES_LOCAL":
        raise ValueError("Expected verified BF16 backup")
    llama = work / "llama.cpp"
    if capture("git", "-C", str(llama), "rev-parse", "HEAD") != COMMIT:
        raise ValueError("Unexpected llama.cpp commit")
    threads = args.threads
    if not 1 <= threads <= len(os.sched_getaffinity(0)):
        raise ValueError("Invalid CPU thread count")
    build = llama / "build"
    subprocess.run(["cmake", "--build", str(build), "--target", "llama-bench",
                    "-j", str(min(threads, 4))], check=True)
    bench = build / "bin" / "llama-bench"
    cache = (build / "CMakeCache.txt").read_text()
    if "GGML_CUDA:BOOL=OFF" not in cache:
        raise ValueError("Expected CPU-only CMake build")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = root / "reports" / "cpu-benchmark" / stamp
    out.mkdir(parents=True, exist_ok=False)
    environment = {
        "platform": platform.platform(), "cpu": capture("lscpu"),
        "memory": capture("free", "-b"), "affinity": sorted(os.sched_getaffinity(0)),
        "threads": threads, "llama_cpp_commit": COMMIT, "benchmark_sha256": sha(bench),
        "audit_sha256": sha(args.audit), "audit_file": args.audit.name,
        "prompt_tokens": 512, "generation_tokens": 64, "repetitions": 3,
        "gpu_layers": 0, "batch": 512, "ubatch": 512,
    }
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.is_file():
        environment["cgroup_cpu_max"] = quota.read_text().strip()
    put(out / "environment.json", environment)
    (out / "CMakeCache.txt").write_text(cache, encoding="utf-8")
    rows, statuses = [], {}
    models = root / "models" / "Bilge-9B-base" / REV

    for fmt in FORMATS:
        print(f"\nBenchmark: {fmt}", flush=True)
        try:
            with tempfile.TemporaryDirectory(prefix="cpu-bench-", dir=work) as scratch:
                if fmt == "BF16":
                    path = work / BASE
                    expected = audit["bf16"]["sha256"]
                else:
                    item = audit["artifacts"][fmt]
                    if item["status"] != "PASS":
                        raise ValueError("Artifact audit failed")
                    folder = models / fmt
                    manifest_path = folder / "manifest.json"
                    if sha(manifest_path) != item["manifest_sha256"]:
                        raise ValueError("Manifest changed since audit")
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    name = f"Bilge-9B-base-{fmt}.gguf"
                    expected = manifest["files"][name]["sha256"]
                    path = Path(scratch) / name
                    with (folder / name).open("rb") as src, path.open("wb") as dst:
                        while block := src.read(16 * 1024 * 1024):
                            dst.write(block)
                if sha(path) != expected:
                    raise ValueError("Model SHA-256 mismatch")
                cmd = [str(bench), "-m", str(path), "-p", "512", "-n", "64",
                       "-r", "3", "-t", str(threads), "-ngl", "0", "-b", "512",
                       "-ub", "512", "-o", "json"]
                put(out / f"{fmt}.command.json", cmd)
                with (out / f"{fmt}.stdout.json").open("w") as stdout, (
                    out / f"{fmt}.stderr.log").open("w") as stderr:
                    result = subprocess.run(cmd, stdout=stdout, stderr=stderr, timeout=3600)
                if result.returncode:
                    raise RuntimeError(f"llama-bench exit code {result.returncode}")
                tests = json.loads((out / f"{fmt}.stdout.json").read_text())
                selected = {}
                for test in tests:
                    key = (int(test["n_prompt"]), int(test["n_gen"]))
                    if key in selected:
                        raise ValueError("Duplicate benchmark case")
                    if int(test["n_threads"]) != threads or int(test["n_gpu_layers"]) != 0:
                        raise ValueError("Unexpected benchmark configuration")
                    selected[key] = test
                if set(selected) != {(512, 0), (0, 64)}:
                    raise ValueError("Unexpected benchmark case set")
                row = {"format": fmt, "bytes": path.stat().st_size, "sha256": expected}
                for label, key in (("pp512", (512, 0)), ("tg64", (0, 64))):
                    test = selected[key]
                    speed = float(test["avg_ts"])
                    spread = float(test.get("stddev_ts", test.get("stdev_ts")))
                    if not math.isfinite(speed) or speed <= 0 or not math.isfinite(spread) or spread < 0:
                        raise ValueError("Invalid performance measurement")
                    row[label + "_ts"] = speed
                    row[label + "_stddev"] = spread
                rows.append(row)
                statuses[fmt] = "PASS"
                print(f"{fmt} | PP {row['pp512_ts']:.2f} | TG {row['tg64_ts']:.2f} tok/s", flush=True)
        except Exception as exc:
            statuses[fmt] = f"FAIL: {exc}"
            print(fmt, statuses[fmt], flush=True)
        put(out / "status.json", statuses)
        put(out / "summary.json", rows)
        with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    complete = len(rows) == len(FORMATS)
    print(f"CPU BENCHMARK {'PASS' if complete else 'REVIEW_REQUIRED'}: {len(rows)}/{len(FORMATS)}")
    print("REPORT:", out, flush=True)
    return complete


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    raise SystemExit(0 if run(parser.parse_args()) else 1)
