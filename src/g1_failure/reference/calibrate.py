"""T1-1/T1-2 calibration run on the 72 normal reference episodes only."""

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

from g1_failure.phase import align as al
from g1_failure.phase import envelope as ev
from g1_failure.reference import data
from g1_failure.reference import split as sp
from g1_failure.tracking import deviation as dv
from g1_failure.validation import validate

HAND_TERMS = ("hand", "close", "edge", "release", "closure")
ALIGNMENT_FILES = {"anchors.csv"}


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def expand(path):
    return Path(os.path.expanduser(path))


def git(*args):
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def smooth(envelope, usable):
    ordered = sorted(usable)
    smoothed = {b: dict(envelope[b]) for b in envelope}
    for key in ("median", "low", "high"):
        stack = np.array([envelope[b][key] for b in ordered])
        for i, b in enumerate(ordered):
            window = stack[max(0, i - 1) : i + 2]
            smoothed[b][key] = np.median(window, axis=0)
    return smoothed


def bin_start_s(b, spec, fps):
    return round(
        b * spec["bin_frames"] / fps - spec["window_s"][0] * (spec["anchor"] == "close_edge"), 3
    )


def prepare(episodes, spec, config, columns, tracking_columns):
    """Per-episode binned position and tracking values for one criterion."""
    fps = config["fps"]
    position, tracking, bins, tbins, anchors = {}, {}, {}, {}, []
    for number, episode in episodes.items():
        alignment = al.align(episode, spec, fps)
        if alignment is None:
            anchors.append(
                {"episode": number, "anchor_frame": None, "n_edges": 0, "post_release_frames": 0}
            )
            continue
        anchors.append(
            {
                "episode": number,
                "anchor_frame": alignment.anchor_frame,
                "n_edges": alignment.n_edges,
                "post_release_frames": int(alignment.post_release.sum()),
            }
        )
        values = episode.position[:, columns]
        gap = (episode.target - episode.position)[:, tracking_columns]
        mode_ok = episode.stream_mode == config["tracking"]["stream_mode"]
        position[number] = values
        tracking[number] = gap
        bins[number] = alignment.bins
        tbins[number] = np.where(mode_ok, alignment.bins, -1)
    return position, tracking, bins, tbins, anchors


def criterion_run(name, spec, episodes, config, layout, out_dir, subset=None, joint_rates=False):
    """Calibrate one criterion on `subset` (default: all loaded reference episodes)."""
    columns, parts, tracking_columns, tracking_parts, separated = layout
    position, tracking, bins, tbins, anchors = prepare(
        episodes, spec, config, columns, tracking_columns
    )
    members = sorted(e for e in position if subset is None or e in subset)
    per_pos = {e: ev.pooled_bins(position[e], bins[e]) for e in members}
    per_trk = {e: ev.pooled_bins(tracking[e], tbins[e]) for e in members}
    full = ev.build(
        per_pos, members, spec["quantiles"], spec["coverage_min"], spec["min_reference"]
    )
    usable = ev.defined_prefix(full)
    if spec["smoothing"] == "moving_median_3":
        full = smooth(full, usable)
    labels = [config["joints"][c] for c in columns] if joint_rates else None
    loo_rows, loo_envelopes = ev.leave_one_out(
        per_pos, position, bins, members, parts, spec, labels
    )
    table = ev.false_alarm_table(loo_rows, parts, spec["k_candidates"])
    alpha = config["calibration"]["alpha"]
    chosen = ev.choose_k(table, parts, alpha)
    stable = ev.stability(full, loo_envelopes, usable, config["calibration"]["stability_threshold"])

    stats = dv.reference_stats(per_trk, members, spec["min_reference"])
    tracking_rows = []
    for held in members:
        others = [e for e in members if e != held]
        loo_stats = dv.reference_stats(per_trk, others, spec["min_reference"])
        z = dv.robust_z(
            tracking[held], tbins[held], loo_stats, usable, config["tracking"]["mad_floor_rad"]
        )
        for part, summary in dv.part_summary(z, tracking_parts).items():
            tracking_rows.append({"episode": held, "part": part, **summary})
    tracking_frame = pd.DataFrame(tracking_rows)
    pct = config["tracking"]["normal_range_percentile"]
    normal_range = (
        tracking_frame.groupby("part")[["median", "p95"]]
        .quantile(pct / 100)
        .rename(columns=lambda c: f"loo_{c}_p{pct:g}")
        .reset_index()
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True)
        body_names = [config["joints"][c] for c in columns]
        coverage = pd.DataFrame(
            [
                {
                    "bin": b,
                    "t_start_s": bin_start_s(b, spec, config["fps"]),
                    "n_episodes": full[b]["n_episodes"],
                    "fraction": full[b]["n_episodes"] / len(members),
                    "defined": b in usable,
                }
                for b in sorted(full)
            ]
        )
        coverage.to_csv(out_dir / "coverage.csv", index=False)
        pd.DataFrame(
            [
                {
                    "bin": b,
                    "t_start_s": bin_start_s(b, spec, config["fps"]),
                    "joint": joint,
                    "median": full[b]["median"][j],
                    "low": full[b]["low"][j],
                    "high": full[b]["high"][j],
                    "n_episodes": full[b]["n_episodes"],
                }
                for b in sorted(usable)
                for j, joint in enumerate(body_names)
            ]
        ).to_csv(out_dir / "envelope.csv", index=False)
        pd.DataFrame(loo_rows).to_csv(out_dir / "loo_runs.csv", index=False)
        pd.DataFrame(table).to_csv(out_dir / "k_candidates.csv", index=False)
        pd.DataFrame({"bin": sorted(usable), "max_relative_change": stable["per_bin_max"]}).to_csv(
            out_dir / "stability.csv", index=False
        )
        tracking_names = [config["joints"][c] for c in tracking_columns]
        pd.DataFrame(
            [
                {
                    "bin": b,
                    "joint": joint,
                    "median_rad": stats[b]["median"][j],
                    "mad_rad": stats[b]["mad"][j],
                    "n_episodes": stats[b]["n_episodes"],
                }
                for b in sorted(usable)
                if b in stats
                for j, joint in enumerate(tracking_names)
            ]
        ).to_csv(out_dir / "tracking_reference.csv", index=False)
        tracking_frame.to_csv(out_dir / "tracking_loo.csv", index=False)
        normal_range.to_csv(out_dir / "tracking_normal_range.csv", index=False)
        separated_rows = []
        for joint in separated:
            j = config["joints"].index(joint)
            for b in sorted(usable):
                rows = [
                    (episodes[e].target - episodes[e].position)[tbins[e] == b, j] for e in members
                ]
                flags = [episodes[e].exceeds_urdf[tbins[e] == b, j] for e in members]
                values, flag = np.concatenate(rows), np.concatenate(flags)
                if not len(values):
                    continue
                median = float(np.median(values))
                separated_rows.append(
                    {
                        "joint": joint,
                        "bin": b,
                        "t_start_s": bin_start_s(b, spec, config["fps"]),
                        "median_rad": median,
                        "mad_rad": float(np.median(np.abs(values - median))),
                        "exceeds_urdf_fraction": float(flag.mean()),
                        "frames": int(len(values)),
                    }
                )
        pd.DataFrame(separated_rows).to_csv(out_dir / "separated_joints.csv", index=False)
        pd.DataFrame(anchors).to_csv(out_dir / "anchors.csv", index=False)

    usable_sorted = sorted(usable)
    horizon = (
        bin_start_s(usable_sorted[-1], spec, config["fps"]) + spec["bin_frames"] / config["fps"]
        if usable_sorted
        else None
    )
    return {
        "criterion": name,
        "episodes": len(members),
        "usable_bins": len(usable),
        "defined_until_s": horizon,
        "k_selected": chosen,
        "per_part_min_k": ev.per_part_min_k(table, parts, alpha),
        "false_alarm_at_k": next((t for t in table if t["k"] == chosen), None),
        "stability": {k: v for k, v in stable.items() if k != "per_bin_max"},
        "tracking_normal_range": normal_range.to_dict(orient="records"),
        "anchors_missing": [a["episode"] for a in anchors if a["anchor_frame"] is None],
        "post_release_episodes": [a["episode"] for a in anchors if a["post_release_frames"] > 0],
        "_envelope": full,
        "_usable": usable,
        "_table": table,
    }


def run(config_path, output_root, command, lockfile):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("envelope-config", config)
    if config["stage"] != "calibration":
        raise ValueError("this command runs the calibration stage only")
    split_path = Path(config["split_path"])
    split = sp.load_split(split_path)
    reference = sp.require_allowed(split["reference"], split, ["reference"])

    joints = config["joints"]
    excluded = set(config["excluded_joints"])
    columns = [i for i, name in enumerate(joints) if name not in excluded]
    body = [joints[i] for i in columns]
    parts = {p: [body.index(n) for n in names] for p, names in config["parts"].items()}
    tracking_columns = [i for i in columns if joints[i] not in config["separated_joints"]]
    tracking_body = [joints[i] for i in tracking_columns]
    tracking_parts = {
        p: [tracking_body.index(n) for n in names if n in tracking_body]
        for p, names in config["parts"].items()
    }
    layout = (columns, parts, tracking_columns, tracking_parts, config["separated_joints"])

    paths = {key: expand(value["path"]) for key, value in config["inputs"].items()}
    meta = data.read_meta(paths["episodes_jsonl"])
    episodes = data.load_episodes(
        paths["a02_parquet"], paths["frame_channels"], meta, reference, joints, config["fps"]
    )
    episodes_read = sorted(episodes)

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{config['run_label']}-{uuid4().hex[:8]}"
    out = Path(output_root) / config["analysis_id"] / run_id
    out.mkdir(parents=True)

    results = {}
    for name, spec in config["criteria"].items():
        results[name] = criterion_run(
            name, spec, episodes, config, layout, out / f"criterion_{name}"
        )

    sensitivity_rows = []
    for name, flag in config["sensitivity"].get("exclude_flag", {}).items():
        excluded_eps = set(sp.flagged(split, flag))
        subset = [e for e in reference if e not in excluded_eps]
        reduced = criterion_run(
            name, config["criteria"][name], episodes, config, layout, None, subset
        )
        full = results[name]
        difference = ev.envelope_difference(
            full["_envelope"], reduced["_envelope"], full["_usable"] & reduced["_usable"]
        )
        for variant, result in (("included", full), ("excluded", reduced)):
            sensitivity_rows.append(
                {
                    "criterion": name,
                    "variant": f"{flag}_{variant}",
                    "episodes": result["episodes"],
                    "k_selected": result["k_selected"],
                    **{f"min_k_{p}": k for p, k in result["per_part_min_k"].items()},
                    **{
                        f"{key}_at_k": value
                        for key, value in (result["false_alarm_at_k"] or {}).items()
                        if key != "k"
                    },
                    "envelope_max_abs_diff_rad": difference["max_abs_rad"]
                    if variant == "excluded"
                    else 0.0,
                    "envelope_max_rel_diff": difference["max_relative_to_band"]
                    if variant == "excluded"
                    else 0.0,
                }
            )
    pd.DataFrame(sensitivity_rows).to_csv(out / "sensitivity_exclude_flag.csv", index=False)

    summary = {
        name: {k: v for k, v in result.items() if not k.startswith("_")}
        for name, result in results.items()
    }
    (out / "calibration_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8"
    )
    (out / "episodes_read.json").write_text(json.dumps(episodes_read) + "\n", encoding="utf-8")
    shutil.copyfile(config_path, out / "config.json")
    shutil.copyfile(split_path, out / "reference_split.json")

    leaked = []
    for path in out.rglob("*.csv"):
        if path.name in ALIGNMENT_FILES:
            continue
        header = path.read_text(encoding="utf-8").splitlines()[0].lower()
        leaked += [f"{path.name}:{t}" for t in HAND_TERMS if t in header]
    forbidden_low, forbidden_high = split["forbidden_range"]
    tests = [
        (
            "loaded-episodes-within-split",
            episodes_read == reference
            and not any(forbidden_low <= e <= forbidden_high for e in episodes_read)
            and not set(episodes_read) & set(split["confirm"]),
            f"read {len(episodes_read)} episodes: {episodes_read}",
        ),
        (
            "no-hand-signal-in-comparison-outputs",
            not leaked,
            ", ".join(leaked)
            or "hand-derived terms appear only in alignment metadata (anchors.csv)",
        ),
    ]
    for name, result in results.items():
        tests.append(
            (
                f"criterion-{name}-k-selected",
                result["k_selected"] is not None,
                f"k={result['k_selected']}, per-part minimum {result['per_part_min_k']}",
            )
        )
        if config["criteria"][name]["anchor"] == "close_edge":
            tests.append(
                (
                    f"criterion-{name}-anchors",
                    not result["anchors_missing"],
                    f"missing anchors {result['anchors_missing']}; "
                    f"post_release inside window {result['post_release_episodes']}",
                )
            )
    status = "PASS" if all(ok for _, ok, _ in tests) else "FAIL"
    inputs = [
        {
            "source": config["inputs"][key]["path"],
            "version": config["inputs"][key]["version"],
            "sha256": sha256(paths[key]),
        }
        for key in ("a02_parquet", "frame_channels", "episodes_jsonl")
    ]
    inputs.append(
        {"source": str(split_path), "version": split["version"], "sha256": sha256(split_path)}
    )
    limitations = [
        "Calibration stage only: k is reported, not fixed; the confirm set was not read.",
        "Reference episodes are not video-reviewed; outlying ones are listed, never excluded.",
        "Hand-close edges are alignment anchors only and are not comparison features.",
        "Criterion A progress alignment and criterion B first-edge rule are deferred"
        " sensitivities.",
    ]
    if git("status", "--porcelain"):
        limitations.append(
            "Working tree had uncommitted changes; git_commit_sha is the base commit."
        )
    generated = [
        {"path": str(p.relative_to(out)), "sha256": sha256(p)}
        for p in sorted(out.rglob("*"))
        if p.is_file()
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
            "summary": "; ".join(
                f"{n}: k={r['k_selected']}, defined to {r['defined_until_s']} s"
                for n, r in results.items()
            ),
        },
        "generated_files": generated,
        "tests": [
            {"name": n, "status": "PASS" if ok else "FAIL", "evidence": e} for n, ok, e in tests
        ],
        "limitations": limitations,
        "next_stage_ready": False,
    }
    validate("run", record)
    (out / "run.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out
