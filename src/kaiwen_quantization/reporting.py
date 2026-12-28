"""Markdown rendering of report dictionaries."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

_VERDICTS = {
    "passed": "Passed: every gate passed, including at least one task metric.",
    "failed": "Failed: at least one gate failed.",
    "unverified": "Unverified: no task-metric gate was evaluated, so quality is unknown.",
}


def megabytes(value: float) -> str:
    return f"{value / 1e6:.2f} MB"


def number(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def _cell(value: Any) -> str:
    # Model and layer names come from files: keep them from breaking the table or adding HTML.
    text = str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
    return text.replace("<", "&lt;").replace(">", "&gt;")


def table(header: Iterable[str], rows: Iterable[Iterable[Any]]) -> str:
    names = list(header)
    lines = ["| " + " | ".join(names) + " |", "|" + " --- |" * len(names)]
    lines += ["| " + " | ".join(_cell(value) for value in row) + " |" for row in rows]
    return "\n".join(lines)


def comparison_rows(report: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """Baseline and candidate figures shared by the Markdown report and the CLI."""
    size, bench = report["size"], report["benchmark"]
    before, after = bench["baseline"], bench["candidate"]
    rows = [
        ("Size", megabytes(size["baseline_bytes"]), megabytes(size["candidate_bytes"])),
        ("Latency p50 (ms)", number(before["p50_ms"]), number(after["p50_ms"])),
        ("Latency p95 (ms)", number(before["p95_ms"]), number(after["p95_ms"])),
        ("Runs per second", number(before["runs_per_second"]), number(after["runs_per_second"])),
        ("Load time (ms)", number(before["load_ms"]), number(after["load_ms"])),
        ("First run (ms)", number(before["first_run_ms"]), number(after["first_run_ms"])),
        (
            "Load memory, sampled",
            megabytes(before["load_rss_delta_bytes"]),
            megabytes(after["load_rss_delta_bytes"]),
        ),
    ]
    if after["peak_device_bytes"] is not None:
        peaks = (megabytes(before["peak_device_bytes"]), megabytes(after["peak_device_bytes"]))
        rows.append(("Peak device memory", *peaks))
    old, new = report["metrics"]["baseline"] or {}, report["metrics"]["candidate"] or {}
    rows += [(name, number(old.get(name)), number(value)) for name, value in new.items()]
    return rows


def gate_rows(report: Mapping[str, Any]) -> list[tuple[str, str, str, str]]:
    return [
        (gate["name"], number(gate["limit"]), number(gate["observed"]), gate["status"])
        for gate in report["gates"]
    ]


def run_markdown(report: Mapping[str, Any], manifest: Mapping[str, Any]) -> str:
    env, bench = manifest["environment"], report["benchmark"]
    gates = gate_rows(report)
    sections = [
        f"# Quantization report: {_cell(report['model'])}",
        _VERDICTS[report["status"]],
        table(
            ("Item", "Value"),
            [
                ("Method", report["method"]),
                ("Precision", manifest["precision"]),
                ("Support level", manifest["support"]),
                ("Provider", manifest["provider"]),
                ("Quantized weight coverage", f"{report['coverage']:.1%}"),
                (
                    "Selected layers left unconverted",
                    ", ".join(manifest["quantization"].get("not_converted", [])) or "none",
                ),
                ("Size ratio", f"{report['size']['ratio']:.3f}"),
                ("Latency ratio (p50)", f"{bench['p50_ratio']:.3f}"),
                ("Worst output SQNR (dB)", number(report["fidelity"]["worst_sqnr_db"])),
                ("Fidelity inputs", report["fidelity"]["inputs"]),
            ],
        ),
        "## Baseline and candidate",
        table(("Measure", "Baseline", "Candidate"), comparison_rows(report)),
        "## Gates",
        table(("Gate", "Limit", "Observed", "Status"), gates) if gates else "No gates configured.",
        "## Environment",
        table(
            ("Item", "Value"),
            [
                ("Python", env["python"]),
                ("System", f"{env['system']} {env['machine']}"),
                ("Processor", f"{env['cpu']} ({env['logical_cpus']} logical CPUs)"),
                *[("GPU", gpu["name"]) for gpu in env["gpus"]],
                *env["packages"].items(),
            ],
        ),
        "Timings apply to this machine and these inputs only.",
    ]
    return "\n\n".join(sections) + "\n"


def auto_rows(report: Mapping[str, Any]) -> list[tuple[str, ...]]:
    rows: list[tuple[str, ...]] = []
    for entry in report["candidates"]:
        inner = entry.get("report")
        rows.append(
            (
                entry["method"],
                entry["outcome"],
                megabytes(inner["size"]["candidate_bytes"]) if inner else "n/a",
                number(inner["benchmark"]["candidate"]["p50_ms"]) if inner else "n/a",
                entry.get("reason")
                or ", ".join(g["name"] for g in inner["gates"] if g["status"] != "passed"),
            )
        )
    return rows


AUTO_HEADER = ("Method", "Outcome", "Size", "p50 (ms)", "Reason or open gates")


def auto_markdown(report: Mapping[str, Any]) -> str:
    winner = report["winner"]
    verdict = f"Selected `{winner}`." if winner else "No candidate passed every gate."
    sections = [
        f"# Automatic search: {_cell(report['model'])}",
        f"{verdict} Objective: {report['objective']}.",
        table(AUTO_HEADER, auto_rows(report)),
        "Timings apply to this machine and these inputs only.",
    ]
    return "\n\n".join(sections) + "\n"
