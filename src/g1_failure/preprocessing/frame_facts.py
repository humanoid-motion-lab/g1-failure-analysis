"""T1-0 data-fact checks. These describe the release; they are not failure analyses."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DECISION_LABELS = {"MATCH": "일치", "MISMATCH": "불일치", "UNDETERMINED": "판단 불가"}


def mode_by_phase(frames):
    """Frame counts per episode, cohort, publisher task index and stream mode."""
    keys = ["episode_index", "cohort", "task_index", "stream_mode"]
    return frames.groupby(keys).size().rename("frames").reset_index()


def mode_summary(frames):
    """Cohort-level fractions of stream modes within each publisher task index."""
    counts = frames.groupby(["cohort", "task_index", "stream_mode"]).size().rename("frames")
    table = counts.reset_index()
    total = table.groupby(["cohort", "task_index"])["frames"].transform("sum")
    table["fraction"] = table["frames"] / total
    return table


def episodes_with_mode(frames, mode):
    hits = frames.loc[frames["stream_mode"] == mode, "episode_index"].unique()
    return sorted(int(e) for e in hits)


def mode_in_windows(frames, windows):
    """Stream-mode frame counts inside labelled frame windows (inclusive bounds)."""
    rows = []
    for window in windows.itertuples(index=False):
        episode = frames[frames["episode_index"] == window.episode_index]
        inside = episode[
            (episode["frame_index"] >= window.first_frame)
            & (episode["frame_index"] <= window.last_frame)
        ]
        for mode, count in inside["stream_mode"].value_counts().sort_index().items():
            rows.append(
                {
                    "episode_index": window.episode_index,
                    "label": window.label,
                    "first_frame": window.first_frame,
                    "last_frame": window.last_frame,
                    "stream_mode": int(mode),
                    "frames": int(count),
                }
            )
    return pd.DataFrame(
        rows,
        columns=["episode_index", "label", "first_frame", "last_frame", "stream_mode", "frames"],
    )


def hand_command_summary(command, missing, extreme_tolerance=1e-3, top=5):
    """Is the hand command binary (two vectors) or continuous? Counts only, no inference."""
    values = command[~missing]
    rounded = np.round(values, 6)
    vectors, counts = np.unique(rounded, axis=0, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    low, high = values.min(axis=0), values.max(axis=0)
    at_extreme = (np.abs(values - low) <= extreme_tolerance) | (
        np.abs(values - high) <= extreme_tolerance
    )
    return {
        "frames": int(len(values)),
        "missing_frames": int(missing.sum()),
        "unique_vectors": int(len(vectors)),
        "top_two_vector_fraction": float(counts[order[:2]].sum() / len(values)),
        "all_joints_at_extreme_fraction": float(at_extreme.all(axis=1).mean()),
        "per_joint_unique_values": [int(len(np.unique(rounded[:, j]))) for j in range(7)],
        "per_joint_min": low.tolist(),
        "per_joint_max": high.tolist(),
        "top_vectors": [
            {"vector": vectors[i].tolist(), "frames": int(counts[i])} for i in order[:top]
        ],
    }


def mode_runs(mode, target, min_frames):
    """Contiguous [start, end) runs where mode == target and length >= min_frames."""
    hit = np.concatenate([[False], mode == target, [False]])
    edges = np.flatnonzero(np.diff(hit.astype(int)))
    return [(s, e) for s, e in zip(edges[::2], edges[1::2], strict=True) if e - s >= min_frames]


def block_activity(values, block):
    """Sum of frame-to-frame Euclidean change in non-overlapping blocks of `block` frames."""
    step = np.linalg.norm(np.diff(values, axis=0), axis=1)
    usable = len(step) // block * block
    return step[:usable].reshape(-1, block).sum(axis=1)


def lower_body_episode(smpl_pose, wbc, mode, rule):
    """Co-variation of operator SMPL lower-body pose and controller leg targets."""
    columns = np.concatenate([np.arange(3 * j, 3 * j + 3) for j in rule["smpl_pose_joints"]])
    leg = slice(*rule["wbc_leg_slice"])
    smpl_parts, wbc_parts = [], []
    for start, end in mode_runs(mode, rule["stream_mode"], rule["min_run_frames"]):
        smpl_parts.append(block_activity(smpl_pose[start:end, columns], rule["block_frames"]))
        wbc_parts.append(block_activity(wbc[start:end, leg], rule["block_frames"]))
    if not smpl_parts:
        return {"status": "NO_MODE_RUN", "blocks": 0}
    smpl, legs = np.concatenate(smpl_parts), np.concatenate(wbc_parts)
    keep = np.isfinite(smpl) & np.isfinite(legs)
    smpl, legs = smpl[keep], legs[keep]
    result = {
        "blocks": int(len(smpl)),
        "smpl_median_activity": float(np.median(smpl)) if len(smpl) else None,
        "wbc_leg_median_activity": float(np.median(legs)) if len(legs) else None,
    }
    if len(smpl) < rule["min_blocks"]:
        return result | {"status": "TOO_FEW_BLOCKS"}
    if result["smpl_median_activity"] < rule["min_median_activity"]:
        return result | {"status": "SMPL_INACTIVE"}
    rho = spearmanr(smpl, legs).statistic
    control = spearmanr(np.roll(smpl, len(smpl) // 2), legs).statistic
    if not np.isfinite(rho):
        return result | {"status": "CONSTANT_SIGNAL"}
    return result | {
        "status": "EVALUATED",
        "rho": float(rho),
        "shifted_control_rho": float(control),
    }


def lower_body_decision(rows, rule):
    """Apply the pre-registered rule; returns MATCH / MISMATCH / UNDETERMINED with reasons."""
    evaluated = [r for r in rows if r["status"] == "EVALUATED"]
    summary = {
        "episodes": len(rows),
        "evaluated": len(evaluated),
        "rule": {k: rule[k] for k in ("match_rho", "mismatch_rho", "episode_fraction")},
    }
    if not rows or len(evaluated) / len(rows) < rule["min_evaluated_fraction"]:
        return summary | {"decision": "UNDETERMINED", "reason": "too few evaluable episodes"}
    rho = np.array([r["rho"] for r in evaluated])
    summary |= {
        "median_rho": float(np.median(rho)),
        "fraction_at_or_above_match": float((rho >= rule["match_rho"]).mean()),
        "fraction_below_mismatch": float((rho < rule["mismatch_rho"]).mean()),
        "median_shifted_control_rho": _finite(
            np.nanmedian([r["shifted_control_rho"] for r in evaluated])
        ),
    }
    if summary["fraction_at_or_above_match"] >= rule["episode_fraction"]:
        decision, reason = "MATCH", "co-variation threshold met"
    elif summary["fraction_below_mismatch"] >= rule["episode_fraction"]:
        decision, reason = "MISMATCH", "no co-variation threshold met"
    else:
        decision, reason = "UNDETERMINED", "neither threshold met"
    return summary | {"decision": decision, "reason": reason}


def _finite(value):
    return float(value) if np.isfinite(value) else None


def per_joint_mode_rate(mask, modes, names, column):
    """Fraction of frames with mask True, per joint and stream mode (plus all modes)."""
    rows = []
    for mode in [None, *sorted(np.unique(modes).tolist())]:
        selected = mask if mode is None else mask[modes == mode]
        if not len(selected):
            continue
        rate = selected.mean(axis=0)
        for name, value, hits in zip(names, rate, selected.sum(axis=0), strict=True):
            rows.append(
                {
                    "joint": name,
                    "stream_mode": "ALL" if mode is None else int(mode),
                    "frames": int(len(selected)),
                    "hit_frames": int(hits),
                    column: float(value),
                }
            )
    return pd.DataFrame(rows)
