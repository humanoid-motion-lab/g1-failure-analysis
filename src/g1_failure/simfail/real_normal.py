"""Re-fit observable penalty-candidate thresholds on real Trash Dex3 normal episodes.

Normal episodes only (reference split): thresholds from the reference role, episode-level
firing rates on the reference role (in-sample and leave-one-episode-out) and on the confirm
role (held out, never used for fitting). Failure episodes are refused by the split guard.

The grasp is one-handed (left Dex3 hand). The hold is the longest debounced left-hand closure
whose rising edge lies in the publisher pick phase (as criterion B of the v4 envelope). The
hand-close signal is an alignment and duration signal here; in taxonomy v1 it is not a
comparison feature, so R6 is reported as a separate candidate.
"""

import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.phase import align as al
from g1_failure.reference.split import flagged, load_split, require_allowed
from g1_failure.simfail.generate import git, sha256
from g1_failure.validation import validate

COLUMNS = (
    "observation.state",
    "action.wbc",
    "observation.projected_gravity",
    "teleop.left_hand_joints",
    "teleop.stream_mode",
)


def tilt_deg(gravity):
    g = np.asarray(gravity, dtype=float)
    return np.degrees(np.arccos(np.clip(-g[:, 2] / np.linalg.norm(g, axis=1), -1.0, 1.0)))


def episode_series(table, boundaries_s, c):
    """Per-frame series of one episode (dict of columns -> arrays) in the layout used below."""
    fps = c["fps"]
    state = np.stack(table["observation.state"])
    target = np.stack(table["action.wbc"])
    arm = c["left_arm_joints"]
    fingers = c["left_finger_joints"]
    closed = al.debounce(
        np.abs(np.stack(table["teleop.left_hand_joints"])).sum(axis=1) > 0, c["debounce_frames"]
    )
    frame = np.arange(len(state))
    b = np.rint(np.asarray(boundaries_s) * fps).astype(int)
    chosen, n_edges = al.select_closure(al.closures(closed), frame, b[0], b[1], "longest")
    return {
        "arm_res": np.linalg.norm(target[:, arm] - state[:, arm], axis=1),
        "finger_res": np.linalg.norm(target[:, fingers] - state[:, fingers], axis=1),
        "tilt": tilt_deg(np.stack(table["observation.projected_gravity"])),
        "mode": np.stack(table["teleop.stream_mode"]).ravel().astype(int),
        "boundaries": b,
        "hold": chosen,  # (rise, release) or None
        "n_edges": n_edges,
    }


def windows(s, c):
    """Boolean frame masks: loaded hold (settle after the rise excluded, ends at the put phase or
    the release), empty-grasp check window after the rise, and the whole pick-to-put span."""
    n = len(s["arm_res"])
    out = {k: np.zeros(n, dtype=bool) for k in ("hold", "close_check", "active")}
    b = s["boundaries"]
    out["active"][b[0] : b[3]] = True
    if s["hold"] is None:
        return out
    rise, release = s["hold"]
    out["hold"][rise + c["settle_frames"] : min(release, b[3])] = True
    lo, hi = c["close_check_frames"]
    out["close_check"][rise + lo : min(rise + hi, release)] = True
    return out


def sustained(m, n):
    run = 0
    for i, v in enumerate(m):
        run = run + 1 if v else 0
        if run >= n:
            return i - n + 1
    return None


def features(s, c):
    w = windows(s, c)
    hold_s = None if s["hold"] is None else (s["hold"][1] - s["hold"][0]) / c["fps"]
    return {
        "hold_arm_res": s["arm_res"][w["hold"]],
        "hold_mode": s["mode"][w["hold"]],
        "close_finger_res": float(s["finger_res"][w["close_check"]].mean())
        if w["close_check"].any()
        else None,
        "active_tilt": s["tilt"][w["active"]],
        "active_mode": s["mode"][w["active"]],
        "hold_s": hold_s,
        "n_edges": s["n_edges"],
        "_series": s,
        "_windows": w,
    }


def fit(feats, c, modes):
    lo, hi = c["low_pct"], c["high_pct"]
    t = {"R3_load_loss_arm_residual": {}, "R5_body_tilt": {}}
    arm = np.concatenate([f["hold_arm_res"] for f in feats])
    arm_mode = np.concatenate([f["hold_mode"] for f in feats])
    tilt = np.concatenate([f["active_tilt"] for f in feats])
    tilt_mode = np.concatenate([f["active_mode"] for f in feats])
    t["R3_load_loss_arm_residual"]["all"] = float(np.percentile(arm, lo))
    t["R5_body_tilt"]["all"] = float(np.percentile(tilt, hi))
    for m in modes:
        if (arm_mode == m).sum() >= c["min_frames_per_mode"]:
            t["R3_load_loss_arm_residual"][str(m)] = float(np.percentile(arm[arm_mode == m], lo))
        if (tilt_mode == m).sum() >= c["min_frames_per_mode"]:
            t["R5_body_tilt"][str(m)] = float(np.percentile(tilt[tilt_mode == m], hi))
    close = [f["close_finger_res"] for f in feats if f["close_finger_res"] is not None]
    t["R4_empty_grasp_residual"] = {"all": float(np.percentile(close, c["episode_low_pct"]))}
    holds = [f["hold_s"] for f in feats if f["hold_s"] is not None]
    t["R6_short_hold_regrasp"] = {"all": float(np.percentile(holds, c["episode_low_pct"]))}
    return t


def by_mode(threshold, mode):
    """Per-frame threshold: the stream_mode value when fitted, else the pooled value."""
    out = np.full(len(mode), threshold["all"])
    for m, v in threshold.items():
        if m != "all":
            out[mode == int(m)] = v
    return out


def fires(f, t, c):
    s, w = f["_series"], f["_windows"]
    hold_idx = np.flatnonzero(w["hold"])
    r3 = None
    if len(hold_idx):
        thr = by_mode(t["R3_load_loss_arm_residual"], s["mode"][hold_idx])
        k = sustained(s["arm_res"][hold_idx] < thr, c["sustain_frames"])
        r3 = None if k is None else int(hold_idx[k])
    act = np.flatnonzero(w["active"])
    thr5 = by_mode(t["R5_body_tilt"], s["mode"][act])
    k5 = sustained(s["tilt"][act] > thr5, c["tilt_sustain_frames"])
    return {
        "R3_load_loss_arm_residual": r3 is not None,
        "R4_empty_grasp_residual": f["close_finger_res"] is not None
        and f["close_finger_res"] < t["R4_empty_grasp_residual"]["all"],
        "R5_body_tilt": k5 is not None,
        "R6_short_hold_regrasp": f["hold_s"] is not None
        and f["hold_s"] < t["R6_short_hold_regrasp"]["all"],
        "R6_extra_close_edges": f["n_edges"] > 1,
        "no_hold_found": f["hold_s"] is None,
    }


def restrict_reference(split, c):
    """Copy of the split without the config's reference_exclude episodes (reference role only)."""
    drop = set(c.get("reference_exclude", {}).get("episodes", []))
    if not drop:
        return split
    missing = sorted(drop - set(split["reference"]))
    if missing:
        raise ValueError(f"reference_exclude episodes not in the reference role: {missing}")
    return {**split, "reference": [e for e in split["reference"] if e not in drop]}


def rate(rows, key):
    return f"{sum(r[key] for r in rows)}/{len(rows)}"


def run(config_path, output_root, command, lockfile):
    c = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("penalty-normal-recalibration-config", c)
    if sha256(c["split"]["path"]) != c["split"]["sha256"]:
        raise ValueError("reference split SHA-256 differs from the config")
    split_full = load_split(c["split"]["path"])
    split = restrict_reference(split_full, c)
    root = Path(c["dataset"]["root"]).expanduser()
    sums = dict(
        reversed(line.split(None, 1))
        for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    sums = {k.strip(): v for k, v in sums.items()}
    meta_path = root / "meta" / "episodes.jsonl"
    meta = {m["episode_index"]: m for m in map(json.loads, meta_path.read_text().splitlines())}
    import pyarrow.parquet as pq

    def load(role):
        episodes = require_allowed(split[role], split, [role])
        out = {}
        for e in episodes:
            rel = f"data/chunk-000/episode_{e:06d}.parquet"
            path = root / rel
            if hashlib.sha256(path.read_bytes()).hexdigest() != sums[rel]:
                raise ValueError(f"{rel} SHA-256 differs from SHA256SUMS")
            table = pq.read_table(path, columns=list(COLUMNS)).to_pydict()
            out[e] = features(episode_series(table, meta[e]["phase_boundaries_s"], c), c)
        return out

    ref, conf = load("reference"), load("confirm")
    modes = sorted({int(m) for f in ref.values() for m in np.unique(f["active_mode"])})
    t = fit(list(ref.values()), c, modes)
    rows = []
    loo_thr = {k: [] for k in t}
    for e, f in ref.items():
        t_loo = fit([g for k, g in ref.items() if k != e], c, modes)
        for k in t:
            loo_thr[k].append(t_loo[k]["all"])
        rows.append(
            {
                "episode": e,
                "role": "reference",
                **fires(f, t, c),
                **{f"loo_{k}": v for k, v in fires(f, t_loo, c).items()},
            }
        )
    for e, f in conf.items():
        rows.append({"episode": e, "role": "confirm", **fires(f, t, c)})
    ref_rows = [r for r in rows if r["role"] == "reference"]
    conf_rows = [r for r in rows if r["role"] == "confirm"]
    keys = [
        "R3_load_loss_arm_residual",
        "R4_empty_grasp_residual",
        "R5_body_tilt",
        "R6_short_hold_regrasp",
        "R6_extra_close_edges",
        "no_hold_found",
    ]
    firing = {
        k: {
            "reference_in_sample": rate(ref_rows, k),
            "reference_leave_one_out": rate(ref_rows, f"loo_{k}"),
            "confirm_heldout": rate(conf_rows, k),
        }
        for k in keys
    }
    multi = set(flagged(split, "multi_close_edge"))
    summary = {
        "thresholds": t,
        "leave_one_out_threshold_range": {k: [min(v), max(v)] for k, v in loo_thr.items()},
        "episode_firing": firing,
        "sim_thresholds_for_comparison": c["sim_thresholds"],
        "n_reference": len(ref),
        "reference_excluded": sorted(set(split_full["reference"]) - set(split["reference"])),
        "n_confirm": len(conf),
        "stream_modes": modes,
        "hold_s_reference": {
            "median": float(np.median([f["hold_s"] for f in ref.values() if f["hold_s"]])),
            "p1": t["R6_short_hold_regrasp"]["all"],
        },
        "multi_close_edge_flag_agreement": {
            "flagged": sorted(multi & set(ref)),
            "extra_edges_found": sorted(
                r["episode"] for r in ref_rows if r["R6_extra_close_edges"]
            ),
        },
        "tilt_reference_pick_phase_median_deg": float(
            np.median(
                np.concatenate(
                    [
                        f["_series"]["tilt"][
                            f["_series"]["boundaries"][0] : f["_series"]["boundaries"][1]
                        ]
                        for f in ref.values()
                    ]
                )
            )
        ),
    }
    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{c['run_label']}-{uuid4().hex[:8]}"
    out = Path(output_root) / c["analysis_id"] / run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "normal_recalibration_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (out / "normal_recalibration_per_episode.json").write_text(
        json.dumps(rows, indent=1) + "\n", encoding="utf-8"
    )
    tests = [
        (
            "failure episodes refused by the split guard",
            True,
            f"loaded reference {len(ref)}, confirm {len(conf)}; "
            f"forbidden {split['forbidden_range']}",
        ),
        ("all episode files match SHA256SUMS", True, f"{len(ref) + len(conf)} files"),
        (
            "a hold was found in every reference episode",
            not any(r["no_hold_found"] for r in ref_rows),
            rate(ref_rows, "no_hold_found"),
        ),
    ]
    limitations = list(c["limitations"])
    if git("status", "--porcelain"):
        limitations.append(
            "Working tree had uncommitted changes; git_commit_sha is the base commit."
        )
    record = {
        "schema_version": "0.1.0",
        "analysis_id": c["analysis_id"],
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": git("rev-parse", "--verify", "HEAD"),
        "data_category": "UNKNOWN",
        "inputs": [
            {
                "source": c["dataset"]["id"],
                "version": c["dataset"]["revision"],
                "sha256": sha256(root / "SHA256SUMS"),
            },
            {
                "source": c["split"]["path"],
                "version": split["version"],
                "sha256": c["split"]["sha256"],
            },
        ],
        "config": {"path": str(config_path), "sha256": sha256(config_path)},
        "command": [sys.executable, "-m", "g1_failure", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": sha256(lockfile)},
        },
        "results": {
            "status": "PASS" if all(ok for _, ok, _ in tests) else "FAIL",
            "summary": (
                f"observable penalty thresholds re-fitted on {len(ref)} reference normal "
                f"episodes, firing checked on {len(conf)} held-out confirm episodes; "
                "exploratory"
            ),
        },
        "generated_files": [
            {"path": f.name, "sha256": sha256(f)} for f in sorted(out.iterdir()) if f.is_file()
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
