"""Command-line entry point for model quality evaluations."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import httpx

from .airline import run_airline
from .core import (
    AIRLINE, COUNTS, api_base, digest, fingerprint, lock, now, read_json, resolve, source_fingerprint, write_json,
)
from .data import SOURCES, TEXT_FILES, prepare, validate
from .text import run_text


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return result


def parse():
    parser = argparse.ArgumentParser(prog="intelbench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="fetch and verify pinned benchmark inputs")
    run = commands.add_parser("run", help="evaluate a deployed OpenAI-compatible chat endpoint")
    for command in (prep, run):
        command.add_argument("--suite", nargs="+", choices=list(COUNTS), default=list(COUNTS),
                             help="suite names, defaults to all three")
        command.add_argument("--data-dir", type=Path, default=Path(".intelbench/data"))
    run.add_argument("--base-url", required=True, help="API root including /v1 when needed")
    run.add_argument("--model", required=True, help="served model ID")
    run.add_argument("--model-revision", help="checkpoint revision to record with the run")
    run.add_argument("--simulator-model", help="Airline user model, defaults to --model")
    run.add_argument("--simulator-base-url", help="Airline user API, defaults to --base-url")
    run.add_argument("--simulator-revision", help="Airline user checkpoint revision")
    run.add_argument("--set", metavar="SUITE.KEY=VALUE", action="append", default=[],
                     help="override a suite setting, use JSON null to omit reasoning_effort")
    run.add_argument("--stream", action="store_true", help="stream chat completions for all suites and the Airline simulator")
    run.add_argument("--timeout", type=positive, help="per request timeout in seconds")
    run.add_argument("--limit", type=positive, help="evaluate the first N cases per suite as a smoke run")
    run.add_argument("--output", type=Path, help="run directory, required unless using --plan")
    run.add_argument("--resume", action="store_true", help="continue an existing run with identical settings")
    run.add_argument("--plan", action="store_true", help="print the resolved protocol without sending requests")
    return parser.parse_args()


def make_manifest(args, suites):
    endpoint = api_base(args.base_url)
    model = {"name": args.model, "revision": args.model_revision, "endpoint": endpoint}
    simulator = None
    if AIRLINE in suites:
        simulator_endpoint = api_base(args.simulator_base_url) if args.simulator_base_url else endpoint
        simulator_model = args.simulator_model or args.model
        same_deployment = simulator_endpoint == endpoint and simulator_model == args.model
        simulator = {
            "model": simulator_model,
            "revision": args.simulator_revision or (args.model_revision if same_deployment else None),
            "endpoint": simulator_endpoint,
        }
    protocols = {}
    for suite, settings in resolve(suites, args.set).items():
        inputs = SOURCES[suite]
        if suite in TEXT_FILES:
            inputs = {**inputs, "files": {name: checksum for name, (_, checksum) in TEXT_FILES[suite].items()}}
        protocol = {
            "name": "glm53-flash-quality-v1", "suite": suite, "inputs": inputs, "settings": settings,
            "selection": "full" if args.limit is None else "prefix-smoke",
            "expected": COUNTS[suite] if args.limit is None else min(args.limit, COUNTS[suite]),
        }
        if suite == AIRLINE:
            protocol["simulator"] = {k: simulator[k] for k in ("model", "revision")}
        else:
            protocol["answer_extraction"] = "final-after-inline-thinking-v1"
        protocol["protocol_id"] = fingerprint(protocol)
        protocols[suite] = protocol
    versions = {}
    packages = ["httpx", "PyYAML", "pyarrow"]
    if AIRLINE in suites:
        packages.extend(["litellm", "openai", "pydantic"])
    for name in packages:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            if not args.plan:
                raise ValueError("Airline requires its optional dependencies. Run uv sync --extra airline.") from None
            versions[name] = None
    return {
        "schema_version": 1, "runner_sha256": source_fingerprint(), "python": platform.python_version(),
        "model": model, "simulator": simulator, "suites": suites, "dependency_versions": versions,
        "protocols": protocols, "limit": args.limit, "stream": args.stream,
        "timeouts_seconds": {suite: args.timeout or (1800 if suite == AIRLINE else 14400) for suite in suites},
    }


def run(args, suites):
    manifest = make_manifest(args, suites)
    if args.plan:
        print(json.dumps(manifest, indent=2))
        return
    if args.output is None:
        raise ValueError("--output is required to run an evaluation")
    for suite in suites:
        if validate(args.data_dir, suite) != manifest["protocols"][suite]["inputs"]:
            raise ValueError(f"Input receipt changed for {suite}")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with lock(output / ".run.lock"):
        path = output / "manifest.json"
        if path.is_file():
            receipt = read_json(path)
            if not args.resume or receipt["run"] != manifest:
                raise ValueError("This run directory already has a manifest. Resume with identical settings or choose a new directory.")
        else:
            if args.resume or any(item.name != ".run.lock" for item in output.iterdir()):
                raise ValueError("Use an empty output directory for a new run")
            receipt = {"started_utc": now(), "run": manifest}
            write_json(path, receipt)

        completed = {}
        for suite, protocol in manifest["protocols"].items():
            print(f"Running {suite} ({protocol['expected']} cases, {protocol['selection']})", flush=True)
            timeout = manifest["timeouts_seconds"][suite]
            if suite == AIRLINE:
                score = run_airline(args.data_dir.resolve(), protocol["settings"], manifest["model"]["endpoint"],
                                    args.model, manifest["simulator"], timeout, args.limit, output / suite, stream=args.stream)
            else:
                score = run_text(suite, args.data_dir, protocol["settings"], manifest["model"]["endpoint"],
                                 args.model, timeout, args.limit, output / suite, stream=args.stream)
            if score["evaluated"] != protocol["expected"]:
                raise ValueError(f"Wrong number of scored cases for {suite}")
            summary = {**score, "suite": suite, "selection": protocol["selection"], "protocol_id": protocol["protocol_id"]}
            write_json(output / suite / "summary.json", summary)
            completed[suite] = summary
            for metric, value in summary["metrics"].items():
                print(f"{suite} {metric} {value['score']:.2%} ({value['correct']}/{value['total']})", flush=True)

        write_json(output / "summary.json", {
            "schema_version": 1, "complete": True, "manifest_sha256": digest(path),
            "completed_utc": now(), "suites": completed,
        })
        print(f"Results saved to {output / 'summary.json'}")


def main():
    os.umask(0o077)
    args = parse()
    suites = list(dict.fromkeys(args.suite))
    try:
        if args.command == "prepare":
            for suite in suites:
                print(f"Preparing {suite}", flush=True)
                prepare(args.data_dir, suite)
                print(f"Verified {args.data_dir / suite}", flush=True)
        else:
            run(args, suites)
    except subprocess.CalledProcessError as exc:
        print(f"intelbench: pinned Git checkout failed (exit {exc.returncode})\n{exc.stderr.strip()}", file=sys.stderr)
        return 1
    except (OSError, ValueError, httpx.HTTPError) as exc:
        print(f"intelbench: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("intelbench: interrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
