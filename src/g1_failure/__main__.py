"""Phase 0 command-line entry points."""

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from hashlib import file_digest
from pathlib import Path
from uuid import uuid4

import networkx as nx

from g1_failure.graph.export import export_graph
from g1_failure.preprocessing import t1_0
from g1_failure.reference import calibrate, calibrate_v2, confirm
from g1_failure.validation import validate


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def file_reference(path, directory):
    return {"path": str(path.relative_to(directory)), "sha256": digest(path)}


def write_json(path, record):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def git_commit():
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def smoke(args, command):
    fixture = read_json(args.fixture)
    manifest = read_json(args.manifest)
    profile = read_json(args.profile)
    validate("manifest", manifest)
    if manifest["data_category"] != "SYNTHETIC_FIXTURE":
        raise ValueError("The smoke command accepts only SYNTHETIC_FIXTURE manifests")
    if fixture["data_category"] != "SYNTHETIC_FIXTURE":
        raise ValueError("The smoke command accepts only SYNTHETIC_FIXTURE graphs")
    validate("joint-graph-config", profile)

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{uuid4().hex}"
    directory = args.output_root / "PHASE0" / run_id
    directory.mkdir(parents=True)
    try:
        config_path = directory / "profile.json"
        lock_path = directory / "uv.lock"
        graph_path = directory / "graph.json"
        write_json(config_path, profile)
        shutil.copyfile(args.lockfile, lock_path)
        fixture["profile_sha256"] = digest(config_path)
        write_json(graph_path, fixture)
        nodes_path, edges_path, gexf_path = export_graph(fixture, directory)
        graph = nx.read_gexf(gexf_path)
        for path, expected in (
            (nodes_path, graph.number_of_nodes()),
            (edges_path, graph.number_of_edges()),
        ):
            with path.open(encoding="utf-8", newline="") as handle:
                if len(list(csv.DictReader(handle))) != expected:
                    raise ValueError(f"CSV and GEXF counts differ: {path.name}")
        record = {
            "schema_version": "0.1.0",
            "analysis_id": "PHASE0",
            "run_id": run_id,
            "executed_at": executed_at.isoformat(),
            "git_commit_sha": git_commit(),
            "data_category": "SYNTHETIC_FIXTURE",
            "inputs": [
                {"source": str(path), "version": "0.1.0", "sha256": digest(path)}
                for path in (args.manifest, args.fixture, args.profile)
            ],
            "config": file_reference(config_path, directory),
            "command": [sys.executable, "-m", "g1_failure", *command],
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "dependencies": file_reference(lock_path, directory),
            },
            "results": {"status": "PASS", "summary": "Synthetic graph export and reload"},
            "generated_files": [
                file_reference(path, directory)
                for path in (config_path, lock_path, graph_path, nodes_path, edges_path, gexf_path)
            ],
            "tests": [
                {
                    "name": "graph-export-roundtrip",
                    "status": "PASS",
                    "evidence": f"GEXF and CSV counts agree: {len(graph)} nodes, "
                    f"{graph.number_of_edges()} edges.",
                }
            ],
            "limitations": ["Synthetic fixture only", "Gephi Desktop was not run"],
            "next_stage_ready": False,
        }
        validate("run", record)
        write_json(directory / "run.json", record)
    except Exception:
        # Discard only the fresh directory allocated by this call.
        shutil.rmtree(directory)
        raise
    return directory


def main(argv=None):
    command = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    checker = commands.add_parser("validate", help="Validate one contract JSON document")
    checker.add_argument(
        "contract",
        choices=(
            "manifest",
            "joint-sample",
            "sim-to-real-pair",
            "joint-graph-config",
            "joint-graph",
            "run",
            "frame-channels-config",
            "reference-split",
            "envelope-config",
        ),
    )
    checker.add_argument("path", type=Path)
    fixture = commands.add_parser("smoke", help="Export and reload a synthetic joint graph")
    fixture.add_argument(
        "--fixture", type=Path, default=Path("tests/fixtures/synthetic_graph.json")
    )
    fixture.add_argument(
        "--manifest", type=Path, default=Path("tests/fixtures/synthetic_manifest.json")
    )
    fixture.add_argument("--profile", type=Path, default=Path("configs/joint_graph.draft.json"))
    fixture.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    fixture.add_argument("--output-root", type=Path, default=Path("outputs"))
    channels = commands.add_parser(
        "frame-channels",
        help="T1-0: extract frame channels from the release at $G1_DATA_ROOT",
    )
    channels.add_argument("--config", type=Path, default=Path("configs/t1_0_frame_channels.json"))
    channels.add_argument("--output-root", type=Path, default=Path("outputs"))
    channels.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    envelope = commands.add_parser(
        "envelope-calibrate",
        help="T1-1/T1-2 calibration on the normal reference split (no failure episodes)",
    )
    envelope.add_argument("--config", type=Path, default=Path("configs/t1_1_envelope.json"))
    envelope.add_argument("--output-root", type=Path, default=Path("outputs"))
    envelope.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    freeze = commands.add_parser(
        "envelope-freeze", help="Fix calibrated c into a confirmation config"
    )
    freeze.add_argument("calibration_run", type=Path)
    freeze.add_argument("--config", type=Path, default=Path("configs/t1_1_envelope_v3.json"))
    freeze.add_argument("--out", type=Path, default=Path("configs/t1_1_envelope_v3_frozen.json"))
    merge = commands.add_parser(
        "envelope-freeze-merge", help="Combine a frozen A variant with the selected B variant"
    )
    merge.add_argument("calibration_run", type=Path)
    merge.add_argument(
        "--frozen-a", type=Path, default=Path("configs/t1_1_envelope_v3_frozen.json")
    )
    merge.add_argument("--a-calibration-run", type=Path)
    merge.add_argument("--config", type=Path, default=Path("configs/t1_1_envelope_v4.json"))
    merge.add_argument("--out", type=Path, default=Path("configs/t1_1_envelope_v4_frozen.json"))
    confirm_parser = commands.add_parser(
        "envelope-confirm", help="Apply frozen thresholds to the confirm split"
    )
    confirm_parser.add_argument(
        "--config", type=Path, default=Path("configs/t1_1_envelope_v4_frozen.json")
    )
    confirm_parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    confirm_parser.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    args = parser.parse_args(command)
    if args.operation == "envelope-confirm":
        print(confirm.run(args.config, args.output_root, command, args.lockfile))
        return
    if args.operation == "envelope-freeze-merge":
        selected = calibrate_v2.freeze_merge(
            args.frozen_a, args.calibration_run, args.config, args.out, args.a_calibration_run
        )
        print(f"{args.out}: {selected}")
        return
    if args.operation == "envelope-freeze":
        selected = calibrate_v2.freeze(args.calibration_run, args.config, args.out)
        print(f"{args.out}: {selected}")
        return
    if args.operation == "envelope-calibrate":
        rule = json.loads(args.config.read_text(encoding="utf-8")).get("rule_version", "v1")
        runner = calibrate_v2 if rule in ("v2", "v3", "v4") else calibrate
        print(runner.run(args.config, args.output_root, command, args.lockfile))
        return
    if args.operation == "validate":
        validate(args.contract, read_json(args.path))
        print(f"PASS {args.contract}: {args.path}")
    elif args.operation == "frame-channels":
        data_root = os.environ.get("G1_DATA_ROOT")
        if not data_root:
            parser.error("G1_DATA_ROOT must point to the raw release directory")
        derived_root = os.environ.get("G1_DERIVED_ROOT", t1_0.DEFAULT_DERIVED_ROOT)
        out = t1_0.run(
            args.config, data_root, args.output_root, derived_root, command, args.lockfile
        )
        print(out)
    else:
        print(smoke(args, command))


if __name__ == "__main__":
    main()
