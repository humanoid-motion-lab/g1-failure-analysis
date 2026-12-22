"""Cause-feature run: judged Trash failure attempts vs. a within-episode control and the
normal reference (configs/causes/cause_features_v1.json).

Primary: F1 (finger tracking residual while holding) paired within episode, control greater,
exact sign test on the confirmation clips only (clips not used in the exploratory look).
Everything else is descriptive. Outputs carry clip IDs, never episode numbers.
"""

import csv
import json
import platform
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.causes import features as ft
from g1_failure.reference import calibrate as v1
from g1_failure.reference import data
from g1_failure.reference import split as sp
from g1_failure.validation import validate

TRASH_SOURCE = re.compile(r"^Trash episode_(\d+)")


def pinned(entry, label):
    path = v1.expand(entry["path"])
    digest = v1.sha256(path)
    if digest != entry["sha256"]:
        raise ValueError(f"{label}: sha256 {digest} differs from the pinned value")
    return path


def clip_index(config):
    """clip_id -> {episode, start, frames} for Trash clips only."""
    sources = config["clip_sources"]
    out = {}
    with open(pinned(sources["clip_map_csv"], "clip map"), encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            start = int(row["start_frame"])
            out[row["clip_id"]] = {
                "episode": int(row["episode_index"]),
                "start": start,
                "frames": int(row["end_frame"]) - start,
            }
    for extra in sources["extra"]:
        admin = json.loads(pinned(extra["admin_json"], "extra admin").read_text("utf-8"))
        manifest = json.loads(pinned(extra["manifest_json"], "extra manifest").read_text("utf-8"))
        windows = {m["episode"]: m["log_window"] for m in manifest}
        for clip in admin["clips"]:
            match = TRASH_SOURCE.match(clip["source"])
            if not match:
                continue
            episode = int(match.group(1))
            start, end = windows[episode]
            out[clip["clip_id"]] = {"episode": episode, "start": start, "frames": end - start}
    return out


def read_judgements(config):
    path = pinned(config["judgments"]["sheet"], "judge sheet")
    with open(path, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    bad = {r["taxonomy_sha256"] for r in rows} - {config["judgments"]["taxonomy_sha256"]}
    if bad:
        raise ValueError(f"judge sheet rows carry another taxonomy sha: {sorted(bad)}")
    return rows


def episode_arrays(ep, names, fingers):
    index = {n: i for i, n in enumerate(names)}
    return {
        "position": ep.position,
        "target": ep.target,
        "closed": ep.hand_closed,
        "exceeds": ep.exceeds_urdf,
        "eef_z": ep.extra["eef_state"][:, 2],
        "gravity": ep.extra["projected_gravity"],
        "stream_mode": ep.stream_mode,
        "fingers": [index[n] for n in fingers],
        "wrist_roll": index["left_wrist_roll_joint"],
        "wrist_pitch": index["left_wrist_pitch_joint"],
    }


def to_index(ep, lo, hi):
    first = int(ep.frame[0])
    return max(lo - first, 0), min(hi - first, len(ep.frame))


def compute(config, clips, judged, loaded, names, fps, hold_start_s, hold_length_s=None):
    fingers = config["hand"]["finger_joints"]
    attempts, controls = [], {}
    for clip_id, rows in judged.items():
        info = clips[clip_id]
        ep = loaded[info["episode"]]
        arrays = episode_arrays(ep, names, fingers)
        for row in rows:
            lo, hi = to_index(
                ep,
                info["start"] + int(row["clip_frame_first"]),
                info["start"] + int(row["clip_frame_last"]) + 1,
            )
            f = ft.window_features(arrays, lo, hi, fps, hold_start_s, hold_length_s)
            attempts.append({"clip_id": clip_id, "row": row, "features": f})
        last = max(int(r["clip_frame_last"]) for r in rows)
        lo, hi = to_index(ep, info["start"] + last + 1, info["start"] + info["frames"])
        controls[clip_id] = ft.window_features(arrays, lo, hi, fps, hold_start_s, hold_length_s)
    return attempts, controls


def pairs_for(attempts, controls, clip_ids, key="F1_finger_residual_hold"):
    out = []
    for clip_id in clip_ids:
        values = [
            a["features"][key] for a in attempts if a["clip_id"] == clip_id and key in a["features"]
        ]
        if values and key in controls[clip_id]:
            out.append((clip_id, float(np.median(values)), controls[clip_id][key]))
    return out


def run(config_path, output_root, command, lockfile):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate("cause-features-config", config)
    envelope_path = pinned(config["envelope_config"], "envelope config")
    envelope = json.loads(envelope_path.read_text(encoding="utf-8"))
    split_path = Path(envelope["split_path"])
    split = sp.load_split(split_path)
    fps = envelope["fps"]
    names = envelope["joints"]
    clips = clip_index(config)
    sheet = read_judgements(config)
    judged, skipped = {}, {}
    for row in sheet:
        if row["clip_id"] in clips:
            judged.setdefault(row["clip_id"], []).append(row)
        else:
            skipped[row["clip_id"]] = "not a Trash clip (other dataset)"
    exploratory = set(config["exploratory_clips"])
    sets = {c: ("exploratory" if c in exploratory else "confirmation") for c in judged}
    missing = exploratory - set(judged)
    if missing:
        raise ValueError(f"exploratory clips absent from the judge sheet: {sorted(missing)}")

    excluded = set(config["normal_reference"]["exclude_episodes"])
    reference_all = sp.require_allowed(split["reference"], split, ["reference"])
    reference = [e for e in reference_all if e not in excluded]
    failure_eps = sorted({clips[c]["episode"] for c in judged})
    paths = {k: v1.expand(v["path"]) for k, v in envelope["inputs"].items()}
    meta = data.read_meta(paths["episodes_jsonl"])
    loaded = data.load_episodes(
        paths["a02_parquet"],
        paths["frame_channels"],
        meta,
        sorted(set(failure_eps) | set(reference_all)),
        names,
        fps,
        ("eef_state", "projected_gravity"),
    )

    hold_start = config["hand"]["hold_start_s"]
    fingers = config["hand"]["finger_joints"]

    def normal_features(start_s, length_s=None):
        out = {}
        for e in reference_all:
            ep = loaded[e]
            lo, hi = to_index(ep, ep.pick_start, ep.pick_end)
            arrays = episode_arrays(ep, names, fingers)
            out[e] = ft.window_features(arrays, lo, hi, fps, start_s, length_s)
        return out

    pct = config["normal_reference"]["band_percentiles"]
    normal = normal_features(hold_start)
    bands = {
        name: {k: ft.band([normal[e].get(k) for e in eps], pct) for k in ft.FEATURES}
        for name, eps in (("primary", reference), ("all72", reference_all))
    }
    attempts, controls = compute(config, clips, judged, loaded, names, fps, hold_start)

    confirmation = sorted(c for c in judged if sets[c] == "confirmation")
    exploratory_ids = sorted(c for c in judged if sets[c] == "exploratory")
    primary_pairs = pairs_for(attempts, controls, confirmation)
    primary = ft.sign_test([(f, c) for _, f, c in primary_pairs])
    alpha = config["primary"]["alpha"]
    primary["alpha"] = alpha
    primary["no_pair_clips"] = sorted(set(confirmation) - {c for c, _, _ in primary_pairs})
    primary["decision"] = (
        "BLOCKED" if not primary["n"] else ("PASS" if primary["p"] <= alpha else "FAIL")
    )
    descriptive = {
        "exploratory": ft.sign_test(
            [(f, c) for _, f, c in pairs_for(attempts, controls, exploratory_ids)]
        ),
        "all_trash": ft.sign_test(
            [(f, c) for _, f, c in pairs_for(attempts, controls, sorted(judged))]
        ),
    }

    sens = []
    s_cfg = config["sensitivity"]
    variants = [("hold_start_s", s, None) for s in s_cfg["hold_start_s"]]
    variants += [("hold_length_s", hold_start, n) for n in s_cfg["hold_length_s"]]
    for kind, start_s, length_s in variants:
        a, c = compute(config, clips, judged, loaded, names, fps, start_s, length_s)
        for set_name, ids in (("confirmation", confirmation), ("all_trash", sorted(judged))):
            test = ft.sign_test([(f, k) for _, f, k in pairs_for(a, c, ids)])
            sens.append(
                {
                    "check": kind,
                    "hold_start_s": start_s,
                    "hold_length_s": length_s,
                    "set": set_name,
                    **test,
                }
            )
    if s_cfg["leave_one_out"]:
        for set_name, ids in (("confirmation", confirmation), ("all_trash", sorted(judged))):
            pairs = pairs_for(attempts, controls, ids)
            ps = [
                ft.sign_test([(f, k) for cc, f, k in pairs if cc != drop])["p"]
                for drop, _, _ in pairs
            ]
            ps = [p for p in ps if p is not None]
            sens.append(
                {
                    "check": "leave_one_episode_out",
                    "set": set_name,
                    "n": len(pairs),
                    "p_max": max(ps) if ps else None,
                    "p_min": min(ps) if ps else None,
                }
            )

    def outside(f, band_set, key):
        b = bands[band_set][key]
        if b is None or key not in f:
            return ""
        return "LOW" if f[key] < b["low"] else ("HIGH" if f[key] > b["high"] else "IN")

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{config['run_label']}-{uuid4().hex[:8]}"
    out = Path(output_root) / config["analysis_id"] / run_id
    out.mkdir(parents=True)
    label_cols = ["stage", "manner", "bag_position", "hand_state", "posture", "recovery"]
    with open(out / "attempts.csv", "w", newline="", encoding="utf-8") as handle:
        cols = [
            "clip_id",
            "set",
            "attempt",
            *label_cols,
            "frames",
            "close_edges",
            "open_edges",
            "modes",
            *ft.FEATURES,
            *[f"{k}_vs_primary_band" for k in ft.FEATURES],
            *[f"{k}_vs_all72_band" for k in ft.FEATURES],
        ]
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for a in attempts:
            f = a["features"]
            writer.writerow(
                {
                    "clip_id": a["clip_id"],
                    "set": sets[a["clip_id"]],
                    "attempt": a["row"]["attempt"],
                    **{k: a["row"][k] for k in label_cols},
                    "frames": f["frames"],
                    "close_edges": f["close_edges"],
                    "open_edges": f["open_edges"],
                    "modes": " ".join(map(str, f["modes"])),
                    **{k: f.get(k, "") for k in ft.FEATURES},
                    **{f"{k}_vs_primary_band": outside(f, "primary", k) for k in ft.FEATURES},
                    **{f"{k}_vs_all72_band": outside(f, "all72", k) for k in ft.FEATURES},
                }
            )
    with open(out / "episode_pairs.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["clip_id", "set", "F1_failure_median", "F1_control", "control_greater"])
        for c, f, k in pairs_for(attempts, controls, sorted(judged)):
            writer.writerow([c, sets[c], f, k, k > f])
    with open(out / "controls.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["clip_id", "set", "frames", *ft.FEATURES])
        writer.writeheader()
        for c, f in sorted(controls.items()):
            writer.writerow(
                {
                    "clip_id": c,
                    "set": sets[c],
                    "frames": f["frames"],
                    **{k: f.get(k, "") for k in ft.FEATURES},
                }
            )
    with open(out / "sensitivity.csv", "w", newline="", encoding="utf-8") as handle:
        keys = sorted({k for s in sens for k in s})
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(sens)
    summary = {
        "primary": primary,
        "descriptive_sign_tests": descriptive,
        "normal_bands": bands,
        "normal_reference": {"primary_n": len(reference), "all_n": len(reference_all)},
        "clips": {
            "confirmation": len(confirmation),
            "exploratory": len(exploratory_ids),
            "skipped": skipped,
        },
        "features_compared": len(ft.FEATURES),
        "not_applicable": s_cfg.get("not_applicable", {}),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    inputs = [
        {
            "source": config["envelope_config"]["path"],
            "version": "frozen",
            "sha256": config["envelope_config"]["sha256"],
        },
        {
            "source": "judge sheet (outside repo)",
            "version": "taxonomy-v1",
            "sha256": config["judgments"]["sheet"]["sha256"],
        },
        {
            "source": "clip map (outside repo)",
            "version": "446e80db",
            "sha256": config["clip_sources"]["clip_map_csv"]["sha256"],
        },
        *[
            {
                "source": "extra clip admin/manifest (outside repo)",
                "version": "702c2aa6 extra",
                "sha256": e[k]["sha256"],
            }
            for e in config["clip_sources"]["extra"]
            for k in ("admin_json", "manifest_json")
        ],
        {"source": str(split_path), "version": split["version"], "sha256": v1.sha256(split_path)},
        *[
            {
                "source": envelope["inputs"][k]["path"],
                "version": envelope["inputs"][k]["version"],
                "sha256": v1.sha256(paths[k]),
            }
            for k in ("a02_parquet", "frame_channels", "episodes_jsonl")
        ],
    ]
    limitations = [
        "Features are observations; no torque, contact force or bag position is recorded,"
        " so causes stay undetermined.",
        "F1 was chosen after an exploratory look at the exploratory clips (post-hoc);"
        " only the confirmation clips enter the primary test.",
        "Confirmation clips are team member 2's Trash reference episodes reviewed as failures;"
        " they come from the normal session, unlike the induced-failure episodes.",
        "Failure windows are judged attempts; the normal window is the publisher pick window,"
        " so window-length features are not comparable.",
        "The episode is the unit: attempts are summarised by their median before the paired test.",
    ]
    if v1.git("status", "--porcelain"):
        limitations.append(
            "Working tree had uncommitted changes; git_commit_sha is the base commit."
        )
    tests = [
        ("pinned-inputs-sha", True, "envelope config, judge sheet, clip map, extras match"),
        (
            "confirmation-excludes-exploratory",
            not (set(confirmation) & exploratory),
            f"{len(confirmation)} confirmation, {len(exploratory_ids)} exploratory",
        ),
    ]
    record = {
        "schema_version": "0.1.0",
        "analysis_id": config["analysis_id"],
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": v1.git("rev-parse", "--verify", "HEAD"),
        "data_category": config["data_category"],
        "inputs": inputs,
        "config": {"path": str(config_path), "sha256": v1.sha256(config_path)},
        "command": [sys.executable, "-m", "g1_failure", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": v1.sha256(lockfile)},
        },
        "results": {
            "status": primary["decision"],
            "summary": (
                f"primary F1 sign test (confirmation): {primary['positive']}/{primary['n']} "
                f"control > failure, p={primary['p']}, alpha={alpha}, "
                f"decision {primary['decision']}"
            ),
        },
        "generated_files": [
            {"path": str(p.relative_to(out)), "sha256": v1.sha256(p)}
            for p in sorted(out.rglob("*"))
            if p.is_file()
        ],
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
