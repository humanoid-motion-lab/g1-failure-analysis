"""T1-0 run: frame channels outside the repository, data-fact checks and run.json inside it."""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from g1_failure.preprocessing import frame_channels as fc
from g1_failure.preprocessing import frame_facts as ff
from g1_failure.validation import validate

DEFAULT_DERIVED_ROOT = "~/.local/share/humanoid-motion-lab/derived"


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def expand(path):
    return Path(os.path.expanduser(path))


def write_json(path, record):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def git(*args):
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def cohort_of(episode, cohorts):
    for name, (first, last) in cohorts.items():
        if first <= episode <= last:
            return name
    return "UNASSIGNED"


def load_windows(spec):
    """Labelled frame windows from prior review tables (read-only); returns (frame, inputs)."""
    if spec is None:
        return pd.DataFrame(columns=["episode_index", "label", "first_frame", "last_frame"]), []
    rows, inputs = [], []
    for name, source in spec.items():
        path = expand(source["path"])
        inputs.append(
            {"source": str(source["path"]), "version": source["version"], "sha256": sha256(path)}
        )
        table = pd.read_csv(path)
        table = table[table["phase"].isin(source["phases"])]
        if "reference_use" in source:
            table = table[table["reference_use"].isin(source["reference_use"])]
        first, last = source["first_column"], source["last_column"]
        for row in table.itertuples(index=False):
            rows.append(
                {
                    "episode_index": int(row.episode_id),
                    "label": f"{name}:{row.phase}",
                    "first_frame": int(getattr(row, first)),
                    "last_frame": int(getattr(row, last)),
                }
            )
    return pd.DataFrame(rows), inputs


def run(config_path, data_root, output_root, derived_root, command, lockfile):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("frame-channels-config", config)
    checks = config["checks"]
    data_root = Path(data_root)

    info = fc.read_info(data_root)
    fc.check_feature_widths(info)
    names = fc.feature_names(info, fc.JOINT_CHANNELS["wbc"])
    names_match = names == fc.feature_names(info, fc.JOINT_CHANNELS["state"])
    urdf = expand(config["urdf"]["path"])
    lower, upper = fc.urdf_limits(urdf, names)

    parts, gaps, quality, lower_body = [], [], [], []
    files = fc.episode_files(data_root)
    for path in files:
        table = pq.read_table(path)
        channels, joints, missing = fc.extract_episode(
            table, lower, upper, checks["urdf_tolerance_rad"]
        )
        episode = int(channels["episode_index"][0])
        gap = np.abs(joints["wbc"] - joints["state"]) > checks["tracking_gap_threshold_rad"]
        gap[missing["wbc"] | missing["state"]] = False
        gaps.append(gap)
        parts.append(channels)
        quality.append(
            {
                "episode_index": episode,
                "frames": len(table),
                "max_quaternion_norm_error": float(
                    np.nanmax(fc.quaternion_norm_error(channels["root_orientation_wxyz"]))
                ),
                "task_index_decreases": fc.task_index_nonmonotonic(channels["task_index"]),
                **{f"missing_{k}": int(v.sum()) for k, v in missing.items()},
            }
        )
        row = ff.lower_body_episode(
            channels["smpl_pose"],
            joints["wbc"],
            channels["stream_mode"],
            checks["operator_lower_body"],
        )
        lower_body.append({"episode_index": episode, **row})

    channels = fc.concatenate(parts)
    gaps = np.concatenate(gaps)
    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{config['run_label']}-{uuid4().hex[:8]}"
    out = Path(output_root) / config["analysis_id"] / run_id
    data_out = expand(derived_root) / config["analysis_id"] / run_id
    out.mkdir(parents=True)
    data_out.mkdir(parents=True)

    parquet = data_out / "frame_channels.parquet"
    pq.write_table(fc.to_table(channels), parquet)

    frames = pd.DataFrame(
        {k: channels[k] for k in ("episode_index", "frame_index", "task_index", "stream_mode")}
    )
    frames["cohort"] = [cohort_of(e, config["cohorts"]) for e in frames["episode_index"]]
    windows, window_inputs = load_windows(config.get("windows"))
    modes = channels["stream_mode"]
    hand_missing = np.isnan(channels["left_hand_command"]).any(axis=1)
    decision = ff.lower_body_decision(lower_body, checks["operator_lower_body"])
    decision["decision_ko"] = ff.DECISION_LABELS[decision["decision"]]

    facts = {
        "a_stream_mode_by_phase.csv": ff.mode_by_phase(frames),
        "a_stream_mode_summary.csv": ff.mode_summary(frames),
        "a_stream_mode_in_windows.csv": ff.mode_in_windows(frames, windows),
        "c_operator_lower_body_by_episode.csv": pd.DataFrame(lower_body),
        "d_urdf_exceedance.csv": ff.per_joint_mode_rate(
            channels["exceeds_urdf"], modes, names, "exceed_fraction"
        ),
        "e_tracking_gap_over_threshold.csv": ff.per_joint_mode_rate(
            gaps, modes, names, "gap_fraction"
        ),
        "episode_quality.csv": pd.DataFrame(quality),
    }
    for name, table in facts.items():
        table.to_csv(out / name, index=False)
    summary = {
        "a_episodes_with_mode": {
            str(m): ff.episodes_with_mode(frames, m) for m in sorted(np.unique(modes).tolist())
        },
        "b_left_hand_command": ff.hand_command_summary(
            channels["left_hand_command"], hand_missing, checks["hand_extreme_tolerance"]
        ),
        "c_operator_lower_body": decision,
        "d_exceeds_urdf_any_fraction": float(channels["exceeds_urdf_any"].mean()),
        "e_tracking_gap_any_fraction": float(gaps.any(axis=1).mean()),
    }
    write_json(out / "facts_summary.json", summary)
    shutil.copyfile(config_path, out / "config.json")

    total = int(len(frames))
    max_quat = max(q["max_quaternion_norm_error"] for q in quality)
    decreases = sum(q["task_index_decreases"] for q in quality)
    missing_total = {
        key: sum(q[key] for q in quality) for key in quality[0] if key.startswith("missing_")
    }
    tests = [
        (
            "row-count",
            total == info["total_frames"] and len(files) == info["total_episodes"],
            f"{total} frames in {len(files)} episodes; info.json declares "
            f"{info['total_frames']} frames in {info['total_episodes']} episodes",
        ),
        ("joint-order", names_match, "observation.state and action.wbc name lists identical"),
        (
            "no-missing-channels",
            not any(missing_total.values()),
            json.dumps(missing_total),
        ),
        (
            "quaternion-norm",
            max_quat <= checks["quaternion_norm_tolerance"],
            f"max | |q| - 1 | = {max_quat:.2e} (tolerance {checks['quaternion_norm_tolerance']})",
        ),
        ("task-index-monotonic", decreases == 0, f"{decreases} decreasing frames"),
    ]
    status = "PASS" if all(ok for _, ok, _ in tests) else "FAIL"

    inputs = [
        {
            "source": f"{name}",
            "version": config["dataset"]["revision"],
            "sha256": sha256(data_root / name),
        }
        for name in ("meta/info.json", "meta/episodes.jsonl")
    ]
    inputs += [
        {
            "source": str(path.relative_to(data_root)),
            "version": config["dataset"]["revision"],
            "sha256": sha256(path),
        }
        for path in files
    ]
    inputs.append(
        {
            "source": config["urdf"]["path"],
            "version": config["urdf"]["version"],
            "sha256": sha256(urdf),
        }
    )
    inputs += window_inputs

    dirty = git("status", "--porcelain")
    limitations = [
        "Data-fact checks only; no failure analysis or causal claim.",
        "Joint angle unit rad is assumed (URDF range check supports it; publisher unconfirmed).",
        "SMPL lower-body joint order is assumed to follow the standard SMPL body order.",
        "Raw release and frame_channels.parquet live outside the repository.",
    ]
    if dirty:
        limitations.append(
            "Working tree had uncommitted changes; git_commit_sha is the base commit."
        )
    generated = [{"path": str(parquet), "sha256": sha256(parquet)}]
    generated += [
        {"path": name, "sha256": sha256(out / name)}
        for name in (*facts, "facts_summary.json", "config.json")
    ]
    record = {
        "schema_version": "0.1.0",
        "analysis_id": config["analysis_id"],
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": git("rev-parse", "--verify", "HEAD"),
        "data_category": config["data_category"],
        "inputs": inputs,
        "config": {"path": str(config_path), "sha256": sha256(config_path)},
        "command": [sys.executable, "-m", "g1_failure", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": sha256(lockfile)},
        },
        "results": {
            "status": status,
            "summary": (
                f"T1-0 frame channels: {total} frames, {len(files)} episodes; "
                f"operator lower-body check {decision['decision']}"
            ),
        },
        "generated_files": generated,
        "tests": [
            {"name": name, "status": "PASS" if ok else "FAIL", "evidence": evidence}
            for name, ok, evidence in tests
        ],
        "limitations": limitations,
        "next_stage_ready": False,
    }
    validate("run", record)
    write_json(out / "run.json", record)
    return out
