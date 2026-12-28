"""The ``kquant`` command. Every command is a thin layer over the Python API."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from . import __version__, capabilities, pipeline
from .adapters import ModelAdapter, adapter_from_config
from .artifacts import jsonable
from .config import FileConfig, RunConfig, SourceConfig, load_config
from .errors import ConfigError, KQuantError
from .inspection import environment
from .reporting import AUTO_HEADER, auto_rows, comparison_rows, gate_rows, megabytes

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_REJECTED = 3  # argparse uses 2 for usage errors


def _print_table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    cells = [list(header), *([str(value) for value in row] for row in rows)]
    widths = [max(len(row[i]) for row in cells) for i in range(len(header))]
    for index, row in enumerate(cells):
        line = "  ".join(v.ljust(w) for v, w in zip(row, widths, strict=True))
        print(line.rstrip())
        if index == 0:
            print("  ".join("-" * width for width in widths))


def _emit(args: argparse.Namespace, value: Any, show: Callable[[], None]) -> None:
    if args.json:
        print(json.dumps(jsonable(value), indent=2, allow_nan=False))
    else:
        show()


def _source(value: str) -> SourceConfig:
    if value.endswith(".onnx"):
        return SourceConfig(path=Path(value))
    if ":" in value and not Path(value).exists():
        return SourceConfig(factory=value)
    raise ConfigError(f"expected a .toml, .onnx or file.py:factory source, got {value!r}")


def _resolve(args: argparse.Namespace) -> tuple[ModelAdapter, RunConfig, Path | None]:
    """Merge a configuration file, when given, with command-line options."""
    if args.source.endswith(".toml"):
        file = load_config(args.source)
        trust = args.trust_code
    else:
        # A factory typed on the command line is an explicit request to run it.
        file = FileConfig(_source(args.source), RunConfig())
        trust = True
    source = file.source
    data: dict[str, Any] = {}
    if getattr(args, "calibration", None):
        data["calibration_data"] = args.calibration
    if getattr(args, "evaluation", None):
        data["evaluation_data"] = args.evaluation
    if data:
        source = dataclasses.replace(source, **data)
    run = file.run
    for name in ("method", "device", "threads"):
        value = getattr(args, name, None)
        if value is not None:
            run = dataclasses.replace(run, **{name: value})
    if getattr(args, "exclude", None):
        run = dataclasses.replace(run, exclude=(*run.exclude, *args.exclude))
    if getattr(args, "iterations", None) is not None:
        run = dataclasses.replace(
            run, benchmark=dataclasses.replace(run.benchmark, iterations=args.iterations)
        )
    output = getattr(args, "output", None) or file.output
    return adapter_from_config(source, trust_code=trust), run, output


def _output(path: Path | None) -> Path:
    if path is None:
        raise ConfigError("choose an output directory with --output or [output] directory")
    return path


def _doctor(args: argparse.Namespace) -> int:
    env = environment()
    checks = [
        capabilities.check(name, device)
        for name, method in capabilities.METHODS.items()
        for device in method.devices
    ]

    def show() -> None:
        print(f"kquant {__version__}, Python {env['python']}, {env['system']} {env['machine']}")
        print(f"{env['cpu']}, {env['logical_cpus']} logical CPUs, {megabytes(env['memory_bytes'])}")
        for gpu in env["gpus"]:
            print(f"GPU: {gpu['name']}, {megabytes(gpu['memory_bytes'])}")
        print(", ".join(f"{k} {v}" for k, v in env["packages"].items()), end="\n\n")
        _print_table(
            ("Method", "Device", "Support", "Available", "Reason"),
            [
                (c.method, c.device, c.support, "yes" if c.available else "no", c.reason)
                for c in checks
            ],
        )

    _emit(args, {"environment": env, "methods": checks}, show)
    return EXIT_OK


def _inspect(args: argparse.Namespace) -> int:
    adapter, _, _ = _resolve(args)
    result = pipeline.inspect(adapter)

    def show() -> None:
        print(f"{result['name']} ({result['framework']}), {megabytes(result['size_bytes'])}\n")
        rows = [
            (kind, name, spec["dtype"], "x".join(str(d) for d in spec["shape"]) or "scalar")
            for kind in ("inputs", "outputs")
            for name, spec in result[kind].items()
        ]
        _print_table(("Kind", "Name", "Type", "Shape"), rows)
        for title in ("parameters", "operators"):
            print()
            _print_table((title.capitalize(), "Count"), list(result[title].items()))
        for method, layers in result["quantizable"].items():
            print(f"\n{method}: {len(layers) if layers != ['*'] else 'whole model'}")
            for layer in layers if layers != ["*"] else []:
                print(f"  {layer}")

    _emit(args, result, show)
    return EXIT_OK


def _plan(args: argparse.Namespace) -> int:
    adapter, run, _ = _resolve(args)
    result = pipeline.plan(adapter, run)

    def show() -> None:
        print(f"{result['method']} on {result['device']} ({result['support']})")
        print(f"Precision: {result['precision']}")
        print(f"Layers: {len(result['targets'])} selected, {len(result['excluded'])} excluded")
        for name in result["targets"]:
            print(f"  + {name}")
        for name in result["excluded"]:
            print(f"  - {name}")
        print(f"Estimated size: {megabytes(result['estimated_bytes'])}")
        print(f"Quality gates: {', '.join(result['quality_gates']) or 'none (unverified)'}")
        print("Nothing was written.")

    _emit(args, result, show)
    return EXIT_OK


def _show_report(report: dict[str, Any]) -> None:
    print(f"{report['model']}: {report['method']} on {report['device']}\n")
    _print_table(("Measure", "Baseline", "Candidate"), comparison_rows(report))
    print(
        f"\nSize ratio {report['size']['ratio']:.3f}, "
        f"p50 latency ratio {report['benchmark']['p50_ratio']:.3f}, "
        f"coverage {report['coverage']:.1%}"
    )
    gates = gate_rows(report)
    if gates:
        print()
        _print_table(("Gate", "Limit", "Observed", "Status"), gates)
    print(f"\nStatus: {report['status']}")
    if report["status"] == "unverified":
        print("No task-metric gate was evaluated, so quality is unknown.")


def _exit_code(status: str, strict: bool) -> int:
    if status == "failed" or (strict and status != "passed"):
        return EXIT_REJECTED
    return EXIT_OK


def _quantize(args: argparse.Namespace) -> int:
    adapter, run, output = _resolve(args)
    result = pipeline.quantize(adapter, run, _output(output))

    def show() -> None:
        _show_report(result.report)
        print(f"Artifact: {result.directory}")

    _emit(args, {"directory": result.directory, **result.report}, show)
    return _exit_code(result.status, args.strict)


def _compare(args: argparse.Namespace) -> int:
    adapter, run, _ = _resolve(args)
    candidate: ModelAdapter | Path = Path(args.candidate)
    if not Path(args.candidate).is_dir():
        candidate = adapter_from_config(_source(args.candidate), trust_code=True)
    report = pipeline.compare(adapter, candidate, run)
    _emit(args, report, lambda: _show_report(report))
    return _exit_code(report["status"], args.strict)


def _benchmark(args: argparse.Namespace) -> int:
    adapter, run, _ = _resolve(args)
    result = pipeline.benchmark_model(adapter, run)

    def show() -> None:
        print(f"{result['model']} on {result['benchmark']['provider']}\n")
        rows = [(k, v) for k, v in result["benchmark"].items() if k != "provider"]
        rows += list((result["metrics"] or {}).items())
        _print_table(
            ("Measure", "Value"),
            [(k, f"{v:.4g}" if isinstance(v, float) else v) for k, v in rows],
        )

    _emit(args, result, show)
    return EXIT_OK


def _auto(args: argparse.Namespace) -> int:
    adapter, run, output = _resolve(args)
    result = pipeline.auto(adapter, run, _output(output))

    def show() -> None:
        _print_table(AUTO_HEADER, auto_rows(result.report))
        print(f"\nWinner: {result.winner or 'none, no candidate passed every gate'}")
        print(f"Report: {result.directory}")

    _emit(args, {"directory": result.directory, **result.report}, show)
    return EXIT_OK if result.winner else EXIT_REJECTED


def _verify(args: argparse.Namespace) -> int:
    adapter = None
    if args.factory:
        adapter = adapter_from_config(SourceConfig(factory=args.factory), trust_code=True)
    result = pipeline.verify(args.artifact, adapter)

    def show() -> None:
        for key, value in result.items():
            print(f"{key}: {value}")

    _emit(args, result, show)
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kquant", description="Quantize, evaluate and gate ONNX and PyTorch models."
    )
    parser.add_argument("--version", action="version", version=f"kquant {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    def add(
        name: str,
        handler: Callable[[argparse.Namespace], int],
        summary: str,
        *,
        source: bool = True,
        output: bool = False,
        measured: bool = False,
        method: bool = False,
        gated: bool = False,
    ) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=summary, description=summary)
        command.set_defaults(handler=handler)
        command.add_argument("--json", action="store_true", help="print machine-readable JSON")
        if source:
            command.add_argument("source", help="config.toml, model.onnx or file.py:factory")
            command.add_argument(
                "--trust-code",
                action="store_true",
                help="allow the configuration file to run the Python code it references",
            )
            command.add_argument("--device", choices=("cpu", "cuda"))
            command.add_argument("--threads", type=int, help="CPU threads per model")
        if method:
            command.add_argument("--method", choices=tuple(capabilities.METHODS))
        if method or name == "auto":
            command.add_argument(
                "--exclude", action="append", metavar="GLOB", help="layer to keep; repeatable"
            )
            command.add_argument("--calibration", type=Path, metavar="NPZ")
        if measured:
            command.add_argument(
                "--evaluation", type=Path, metavar="NPZ", help="labelled classification data"
            )
            command.add_argument("--iterations", type=int, help="timed runs per model")
        if output:
            command.add_argument("--output", type=Path, metavar="DIR", help="new directory")
        if gated:
            command.add_argument(
                "--strict", action="store_true", help="exit with 3 unless quality is verified"
            )
        return command

    add("doctor", _doctor, "Show the environment and which methods work here.", source=False)
    add("inspect", _inspect, "Describe a model and its quantizable layers.")
    add("plan", _plan, "Resolve a run without writing anything.", method=True)
    add(
        "quantize", _quantize, "Quantize, reload, compare and publish an artifact.",
        output=True, measured=True, method=True, gated=True,
    )  # fmt: skip
    add("benchmark", _benchmark, "Measure one model.", measured=True)
    compare = add(
        "compare", _compare, "Compare a baseline with a model or artifact.",
        measured=True, gated=True,
    )  # fmt: skip
    compare.add_argument("candidate", help="artifact directory, model.onnx or file.py:factory")
    add("auto", _auto, "Try several methods and keep the best that passes.",
        output=True, measured=True)  # fmt: skip
    verify = add("verify", _verify, "Check an artifact's files and reload it.", source=False)
    verify.add_argument("artifact", type=Path)
    verify.add_argument("--factory", metavar="FILE.py:NAME", help="adapter for PyTorch artifacts")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        code: int = args.handler(args)
        return code
    except KQuantError as exc:
        print(f"kquant: error: {exc}", file=sys.stderr)
        return EXIT_ERROR
