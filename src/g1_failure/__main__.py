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

from g1_failure.application import apply as failure_apply
from g1_failure.application import l1_reference
from g1_failure.causes import run as cause_run
from g1_failure.graph.export import export_graph
from g1_failure.preprocessing import t1_0
from g1_failure.reference import calibrate, calibrate_v2, confirm
from g1_failure.simfail import calibrate as sim_calibrate
from g1_failure.simfail import generate as sim_generate
from g1_failure.simfail import real_failure as penalty_failure
from g1_failure.simfail import real_normal as penalty_normal
from g1_failure.simfail import typemap as penalty_types
from g1_failure.taxonomy import clips, consistency, review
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
            "failure-taxonomy",
            "review-clips-config",
            "signal-consistency",
            "failure-application-config",
            "replay-config",
            "replay-judge-config",
            "reference-split",
            "envelope-config",
            "sim-failure-config",
            "sim-penalty-calibration-config",
            "penalty-normal-recalibration-config",
            "penalty-failure-check-config",
            "failure-penalty-types-config",
            "motion-coordination-config",
            "urdf-coordination-config",
            "motion-coordination-stage2-config",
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
    clip_parser = commands.add_parser(
        "review-clips",
        help="Blind failure-mode review clips from the release at $G1_DATA_ROOT",
    )
    clip_parser.add_argument(
        "--config", type=Path, default=Path("configs/taxonomy/review_clips.json")
    )
    clip_parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    clip_parser.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    sheet = commands.add_parser("review-validate", help="Validate a failure-mode review sheet")
    sheet.add_argument("sheet", type=Path)
    sheet.add_argument("--taxonomy", type=Path, default=Path("configs/taxonomy/failure_mode.json"))
    sheet.add_argument("--clip-map", type=Path, help="admin clip_map.csv for clip IDs and merge")
    sheet.add_argument("--merged-out", type=Path, help="write judged rows with episode/log frames")
    sheet.add_argument("--require-complete", action="store_true")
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
    checker_signals = commands.add_parser(
        "review-consistency", help="List judgement-signal mismatches (list only, no changes)"
    )
    checker_signals.add_argument("--judgements", type=Path, required=True)
    checker_signals.add_argument(
        "--config", type=Path, default=Path("configs/taxonomy/signal_consistency.json")
    )
    checker_signals.add_argument(
        "--envelope-config", type=Path, default=Path("configs/t1_1_envelope_v4_frozen.json")
    )
    checker_signals.add_argument("--output-root", type=Path, default=Path("outputs"))
    checker_signals.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    applier = commands.add_parser(
        "failure-apply", help="Apply frozen normal criteria to judged failure episodes"
    )
    applier.add_argument("--config", type=Path, default=Path("configs/failure_application.json"))
    applier.add_argument("--output-root", type=Path, default=Path("outputs"))
    applier.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    relations = commands.add_parser(
        "failure-relations",
        help="A04 exploratory joint-relation graphs of failure attempts (before profile agreement)",
    )
    relations.add_argument(
        "--config", type=Path, default=Path("configs/a04_failure_relations_exploratory.json")
    )
    relations.add_argument("--output-root", type=Path, default=Path("outputs"))
    relations.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    sim_relations = commands.add_parser(
        "sim-failure-relations",
        help="A04 exploratory joint-relation graphs of synthetic failures (before agreement)",
    )
    sim_relations.add_argument(
        "--config", type=Path, default=Path("configs/a04_sim_failure_relations_exploratory.json")
    )
    sim_relations.add_argument("--output-root", type=Path, default=Path("outputs"))
    sim_relations.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    features = commands.add_parser(
        "graph-features",
        help="A04 exploratory graph-theoretic features (real or simulated; before agreement)",
    )
    features.add_argument("--dataset", choices=["real", "sim"], required=True)
    features.add_argument(
        "--config", type=Path, default=Path("configs/a04_graph_features_exploratory.json")
    )
    features.add_argument("--output-root", type=Path, default=Path("outputs"))
    features.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    windows_sim = commands.add_parser(
        "window-similarity",
        help="A04 exploratory graph of behaviour windows by joint-graph similarity (real or sim)",
    )
    windows_sim.add_argument("--dataset", choices=["real", "sim"], required=True)
    windows_sim.add_argument(
        "--config", type=Path, default=Path("configs/a04_window_similarity_exploratory.json")
    )
    windows_sim.add_argument("--output-root", type=Path, default=Path("outputs"))
    windows_sim.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    type_graphs = commands.add_parser(
        "failure-type-graphs",
        help="A04 exploratory joint-relation graphs by failure type (real or sim)",
    )
    type_graphs.add_argument("--dataset", choices=["real", "sim"], required=True)
    type_graphs.add_argument(
        "--config", type=Path, default=Path("configs/a04_failure_type_graphs_exploratory.json")
    )
    type_graphs.add_argument("--output-root", type=Path, default=Path("outputs"))
    type_graphs.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    success = commands.add_parser(
        "success-graphs",
        help="Success (normal grasp) joint-relation graphs with the A04 methods (team member 2)",
    )
    success.add_argument("--config", type=Path, default=Path("configs/success_graphs.json"))
    success.add_argument("--output-root", type=Path, default=Path("outputs"))
    success.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    motion = commands.add_parser(
        "motion-coordination",
        help="A07 stage 1: joint-velocity coordination graphs and signed triangles (normal 64)",
    )
    motion.add_argument(
        "--config", type=Path, default=Path("configs/a07_motion_coordination_stage1.json")
    )
    motion.add_argument("--output-root", type=Path, default=Path("outputs"))
    motion.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    urdf_coord = commands.add_parser(
        "urdf-coordination",
        help="A07 stage 1b: URDF kinematic structure over the stage-1 coordination graphs",
    )
    urdf_coord.add_argument(
        "--config", type=Path, default=Path("configs/a07_urdf_coordination_stage1b.json")
    )
    urdf_coord.add_argument("--stage1-run", type=Path, required=True)
    urdf_coord.add_argument("--output-root", type=Path, default=Path("outputs"))
    urdf_coord.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    coord2 = commands.add_parser(
        "motion-coordination-stage2",
        help="A07 stage 2: coordination score D of induced failure, regrasp and normal windows",
    )
    coord2.add_argument(
        "--config", type=Path, default=Path("configs/a07_motion_coordination_stage2.json")
    )
    coord2.add_argument("--stage1-run", type=Path, required=True)
    coord2.add_argument("--stage1b-run", type=Path, required=True)
    coord2.add_argument("--output-root", type=Path, default=Path("outputs"))
    coord2.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    success.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="folder holding standardized_joint_series.parquet, frame_channels.parquet and "
        "episodes.jsonl (default: the paths in the config); SHA-256 is checked either way",
    )
    null_checks = commands.add_parser(
        "graph-null-checks",
        help="A04 exploratory null-model and mean |r| checks of the real joint-relation graphs",
    )
    null_checks.add_argument(
        "--config", type=Path, default=Path("configs/a04_graph_null_checks_exploratory.json")
    )
    null_checks.add_argument("--output-root", type=Path, default=Path("outputs"))
    null_checks.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    p1_order = commands.add_parser(
        "p1-order-checks",
        help="A04 exploratory descriptive checks around P1 (natural failure windows, attempt 2)",
    )
    p1_order.add_argument(
        "--config", type=Path, default=Path("configs/a04_p1_order_checks_exploratory.json")
    )
    p1_order.add_argument("--output-root", type=Path, default=Path("outputs"))
    p1_order.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    interaction = commands.add_parser(
        "interaction-checks",
        help="A04 exploratory interaction M1/M2: timing-matched induced failure vs normal success",
    )
    interaction.add_argument(
        "--config", type=Path, default=Path("configs/a04_interaction_exploratory.json")
    )
    interaction.add_argument(
        "--success-run",
        type=Path,
        required=True,
        help="team member 2's success-graphs run folder (format-checked before the run)",
    )
    interaction.add_argument("--output-root", type=Path, default=Path("outputs"))
    interaction.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    l1_builder = commands.add_parser(
        "l1-reference", help="Fix the L1 operator normal reference from normal episodes only"
    )
    l1_builder.add_argument("--config", type=Path, default=Path("configs/failure_application.json"))
    l1_builder.add_argument("--output-root", type=Path, default=Path("outputs"))
    l1_builder.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    causes = commands.add_parser(
        "cause-features", help="Cause-candidate features for judged failure attempts"
    )
    causes.add_argument(
        "--config", type=Path, default=Path("configs/causes/cause_features_v1.json")
    )
    causes.add_argument("--output-root", type=Path, default=Path("outputs"))
    causes.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    replayer = commands.add_parser(
        "review-replay",
        help="Kinematic MuJoCo replay for judging support (needs: uv run --group replay)",
    )
    replayer.add_argument(
        "--config",
        type=Path,
        default=None,
        help="trial: configs/taxonomy/replay.json; judge: configs/taxonomy/replay_judge.json",
    )
    replayer.add_argument("--mode", choices=("trial", "judge"), default="trial")
    replayer.add_argument("--output-root", type=Path, default=Path("outputs"))
    replayer.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    gui_parser = commands.add_parser(
        "review-gui", help="Local judging GUI on 127.0.0.1 (judge folder or replay-trial folder)"
    )
    gui_parser.add_argument("folder", type=Path)
    gui_parser.add_argument("--port", type=int, default=8765)
    gui_parser.add_argument(
        "--gui-config", type=Path, default=Path("configs/taxonomy/review_gui.json")
    )
    sim_gen = commands.add_parser(
        "sim-generate", help="Generate synthetic grasp runs with failure injection (MuJoCo)"
    )
    sim_gen.add_argument("--config", type=Path, default=Path("configs/sim_box_squeeze.json"))
    sim_gen.add_argument("--output-root", type=Path, default=Path("outputs"))
    sim_gen.add_argument("--derived-root", default=sim_generate.DEFAULT_DERIVED_ROOT)
    sim_gen.add_argument("--workers", type=int, default=3)
    sim_gen.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    sim_cal = commands.add_parser(
        "sim-calibrate", help="Calibrate penalty-candidate thresholds on synthetic runs"
    )
    sim_cal.add_argument(
        "--config", type=Path, default=Path("configs/sim_penalty_calibration.json")
    )
    sim_cal.add_argument("--output-root", type=Path, default=Path("outputs"))
    sim_cal.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    pen_norm = commands.add_parser(
        "penalty-normal-recalibrate",
        help="Re-fit observable penalty thresholds on real normal episodes",
    )
    pen_norm.add_argument("--config", type=Path, default=Path("configs/penalty_trash_normal.json"))
    pen_norm.add_argument("--output-root", type=Path, default=Path("outputs"))
    pen_norm.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    pen_fail = commands.add_parser(
        "penalty-failure-check",
        help="Apply normal penalty thresholds to judged real failure attempts",
    )
    pen_fail.add_argument(
        "--config", type=Path, default=Path("configs/penalty_trash_failure_check.json")
    )
    pen_fail.add_argument("--output-root", type=Path, default=Path("outputs"))
    pen_fail.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    type_map = commands.add_parser(
        "penalty-type-map",
        help="Map failure units to failure types and attach penalty-criterion firing",
    )
    type_map.add_argument("--config", type=Path, default=Path("configs/failure_penalty_types.json"))
    type_map.add_argument("--output-root", type=Path, default=Path("outputs"))
    type_map.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    args = parser.parse_args(command)
    if args.operation == "cause-features":
        print(cause_run.run(args.config, args.output_root, command, args.lockfile))
        return
    if args.operation == "penalty-type-map":
        print(penalty_types.run(args.config, args.output_root, command, args.lockfile))
        return
    if args.operation == "penalty-failure-check":
        print(penalty_failure.run(args.config, args.output_root, command, args.lockfile))
        return
    if args.operation == "penalty-normal-recalibrate":
        print(penalty_normal.run(args.config, args.output_root, command, args.lockfile))
        return
    if args.operation == "sim-generate":
        print(
            sim_generate.run(
                args.config,
                args.output_root,
                args.derived_root,
                command,
                args.lockfile,
                args.workers,
            )
        )
        return
    if args.operation == "sim-calibrate":
        print(sim_calibrate.run(args.config, args.output_root, command, args.lockfile))
        return
    if args.operation == "review-gui":
        from g1_failure.taxonomy import gui

        gui.serve(args.folder, args.port, args.gui_config)
        return
    if args.operation == "review-replay":
        if args.mode == "judge":
            from g1_failure.replay import judge as replay_judge

            config = args.config or Path("configs/taxonomy/replay_judge.json")
            out, folder = replay_judge.judge(config, args.output_root, command, args.lockfile)
            print(f"{out}\n{folder}")
            return
        from g1_failure.replay import run as replay_run

        config = args.config or Path("configs/taxonomy/replay.json")
        out, videos = replay_run.trial(config, args.output_root, command, args.lockfile)
        print(f"{out}\n{videos}")
        return
    if args.operation == "l1-reference":
        print(l1_reference.run(args.config, args.output_root, command, args.lockfile))
        return
    if args.operation == "review-consistency":
        print(
            consistency.run(
                args.config,
                args.judgements,
                args.envelope_config,
                args.output_root,
                command,
                args.lockfile,
            )
        )
        return
    if args.operation == "failure-apply":
        print(failure_apply.run(args.config, args.output_root, command, args.lockfile))
        return
    if args.operation == "failure-relations":
        from g1_failure.graph import failure_relations

        print(failure_relations.run(args.config, args.output_root, command, args.lockfile))
        return
    if args.operation == "graph-features":
        from g1_failure.graph import graph_feature_analysis

        print(
            graph_feature_analysis.run(
                args.config, args.dataset, args.output_root, command, args.lockfile
            )
        )
        return
    if args.operation == "motion-coordination-stage2":
        from g1_failure.graph import motion_coordination_stage2

        print(
            motion_coordination_stage2.run(
                args.config,
                args.stage1_run,
                args.stage1b_run,
                args.output_root,
                command,
                args.lockfile,
            )
        )
        return
    if args.operation == "urdf-coordination":
        from g1_failure.graph import urdf_coordination

        print(
            urdf_coordination.run(
                args.config, args.stage1_run, args.output_root, command, args.lockfile
            )
        )
        return
    if args.operation == "motion-coordination":
        from g1_failure.graph import motion_coordination

        print(motion_coordination.run(args.config, args.output_root, command, args.lockfile))
        return
    if args.operation == "success-graphs":
        from g1_failure.graph import success_graphs

        print(
            success_graphs.run(args.config, args.output_root, command, args.lockfile, args.data_dir)
        )
        return
    if args.operation == "graph-null-checks":
        from g1_failure.graph import graph_null_checks

        print(graph_null_checks.run(args.config, args.output_root, command, args.lockfile))
        return
    if args.operation == "p1-order-checks":
        from g1_failure.graph import p1_order_checks

        print(p1_order_checks.run(args.config, args.output_root, command, args.lockfile))
        return
    if args.operation == "interaction-checks":
        from g1_failure.graph import interaction_checks

        try:
            out = interaction_checks.run(
                args.config, args.success_run, args.output_root, command, args.lockfile
            )
        except interaction_checks.InputFormatError as error:
            print(error, file=sys.stderr)
            raise SystemExit(2) from None
        print(out)
        return
    if args.operation == "failure-type-graphs":
        from g1_failure.graph import failure_type_graphs

        print(
            failure_type_graphs.run(
                args.config, args.dataset, args.output_root, command, args.lockfile
            )
        )
        return
    if args.operation == "window-similarity":
        from g1_failure.graph import window_similarity

        print(
            window_similarity.run(
                args.config, args.dataset, args.output_root, command, args.lockfile
            )
        )
        return
    if args.operation == "sim-failure-relations":
        from g1_failure.graph import sim_failure_relations

        print(sim_failure_relations.run(args.config, args.output_root, command, args.lockfile))
        return
    if args.operation == "envelope-confirm":
        print(confirm.run(args.config, args.output_root, command, args.lockfile))
        return
    if args.operation == "envelope-freeze-merge":
        selected = calibrate_v2.freeze_merge(
            args.frozen_a, args.calibration_run, args.config, args.out, args.a_calibration_run
        )
        print(f"{args.out}: {selected}")
        return
    if args.operation == "review-clips":
        data_root = os.environ.get("G1_DATA_ROOT")
        if not data_root:
            parser.error("G1_DATA_ROOT must point to the raw release directory")
        review_root = os.environ.get("G1_REVIEW_ROOT", clips.DEFAULT_REVIEW_ROOT)
        admin_root = os.environ.get("G1_REVIEW_ADMIN_ROOT", clips.DEFAULT_REVIEW_ADMIN_ROOT)
        admin_dir, judge_dir, rerate_dir = clips.run(
            args.config,
            data_root,
            review_root,
            admin_root,
            args.output_root,
            command,
            args.lockfile,
        )
        print(f"admin: {admin_dir}\njudge: {judge_dir}\nrerate: {rerate_dir}")
        return
    if args.operation == "review-validate":
        taxonomy, taxonomy_sha = review.load_taxonomy(args.taxonomy)
        clip_map = review.read_clip_map(args.clip_map) if args.clip_map else None
        columns, rows = review.read_csv(args.sheet)
        errors, summary = review.validate_sheet(
            columns,
            rows,
            taxonomy,
            taxonomy_sha,
            set(clip_map) if clip_map else None,
            args.require_complete,
        )
        for error in errors:
            print(f"ERROR {error}")
        print(json.dumps(summary))
        if errors:
            raise SystemExit(1)
        if args.merged_out:
            if clip_map is None:
                parser.error("--merged-out requires --clip-map")
            merged = review.merge_with_clip_map(rows, clip_map)
            review.write_csv(args.merged_out, review.MERGED_COLUMNS, merged)
        print(f"PASS review sheet: {args.sheet}")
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
