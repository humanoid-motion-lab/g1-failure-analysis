"""Calibrate penalty-candidate thresholds on synthetic runs against privileged ground truth.

Thresholds come from one half of the SUCCESS runs (sorted by run_id, alternating); false positives
are counted on the other half; the swapped split is reported as a sensitivity result."""

import csv
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.simfail.generate import git, sha256
from g1_failure.validation import validate

DT = 0.02
GRASP = ("lift", "hold")


def series(arr):
    ph = arr["phase"]
    rl = np.linalg.norm(arr["arm_target"][:, :7] - arr["arm_q"][:, :7], axis=1)
    rr = np.linalg.norm(arr["arm_target"][:, 7:] - arr["arm_q"][:, 7:], axis=1)
    palm_z = (arr["palm_L"][:, 2] + arr["palm_R"][:, 2]) / 2
    return {
        "ph": ph,
        "rL": rl,
        "rR": rr,
        "tilt": arr["tilt"],
        "fL": arr["f_L"],
        "fR": arr["f_R"],
        "rel_z": arr["box_pos"][:, 2] - palm_z,
    }


def mask(s, phases):
    return np.isin(s["ph"], phases)


def sustained(m, n):
    run = 0
    for i, v in enumerate(m):
        run = run + 1 if v else 0
        if run >= n:
            return i - n + 1
    return None


def squeeze_end_residual(s, steps):
    w = mask(s, ["squeeze"])
    return min(s["rL"][w][-steps:].mean(), s["rR"][w][-steps:].mean())


def slip(s):
    """object height relative to the palms, change since the start of the lift."""
    return s["rel_z"] - s["rel_z"][mask(s, ["lift"])][0]


def thresholds(succ, c):
    pool = lambda fn: np.concatenate([np.atleast_1d(fn(s)) for s in succ])  # noqa: E731
    g = lambda s: mask(s, GRASP)  # noqa: E731
    return {
        "empty_grasp_residual": float(
            np.percentile(
                pool(lambda s: squeeze_end_residual(s, c["squeeze_end_steps"])), c["low_pct"]
            )
        ),
        "min_arm_residual": float(
            np.percentile(pool(lambda s: np.minimum(s["rL"], s["rR"])[g(s)]), c["low_pct"])
        ),
        "arm_residual_asymmetry": float(
            np.percentile(pool(lambda s: np.abs(s["rL"] - s["rR"])[g(s)]), c["high_pct"])
        ),
        "body_tilt_deg": float(
            np.percentile(pool(lambda s: s["tilt"][mask(s, ("squeeze", *GRASP))]), c["high_pct"])
        ),
        "contact_force_n": float(
            np.percentile(pool(lambda s: np.minimum(s["fL"], s["fR"])[g(s)]), c["low_pct"])
        )
        * c["contact_force_factor"],
        "slip_data_p1_m": float(np.percentile(pool(lambda s: slip(s)[g(s)]), c["low_pct"])),
        "slip_m": -c["slip_fixed_m"],
    }


def detect(s, t, c):
    g = mask(s, GRASP)
    idx = np.where(g)[0]
    n = c["sustain_steps"]

    def first(m, offset=True):
        k = sustained(m, n)
        return None if k is None else int(idx[k] if offset else k)

    sq = np.where(mask(s, ["squeeze"]))[0]
    return {
        "R1_object_slip_in_hand": first(slip(s)[g] < t["slip_m"]),
        "R2_hand_contact_loss": first(np.minimum(s["fL"], s["fR"])[g] < t["contact_force_n"]),
        "R3_load_loss_arm_residual": first(np.minimum(s["rL"], s["rR"])[g] < t["min_arm_residual"]),
        "R4_empty_grasp_residual": int(sq[-1])
        if squeeze_end_residual(s, c["squeeze_end_steps"]) < t["empty_grasp_residual"]
        else None,
        "R5_body_tilt": (lambda k: None if k is None else int(k))(
            sustained(s["tilt"] > t["body_tilt_deg"], c["tilt_sustain_steps"])
        ),
        "X1_arm_residual_asymmetry": first(
            np.abs(s["rL"] - s["rR"])[g] > t["arm_residual_asymmetry"]
        ),
    }


def evaluate(rows, S, train, held, c):
    t = thresholds([S[r["run_id"]] for r in train], c)
    held_ids = {r["run_id"] for r in held}
    per_run = []
    for r in rows:
        if r["label"] == "SUCCESS" and r["run_id"] not in held_ids:
            continue
        d = detect(S[r["run_id"]], t, c)
        t_gt = min(r["events"].values()) if r["events"] else None
        per_run.append(
            {"run_id": r["run_id"], "family": r["family"], "label": r["label"], "t_gt": t_gt, **d}
        )
    labels = sorted({x["label"] for x in per_run})
    det = {}
    for k in [k for k in per_run[0] if k[:2] in ("R1", "R2", "R3", "R4", "R5", "X1")]:
        det[k] = {}
        for lab in labels:
            grp = [x for x in per_run if x["label"] == lab]
            hit = [x for x in grp if x[k] is not None]
            lat = [(x[k] - x["t_gt"]) * DT for x in hit if x["t_gt"] is not None]
            det[k][lab] = {
                "n": len(grp),
                "fired": len(hit),
                "median_latency_s": round(float(np.median(lat)), 2) if lat else None,
            }
    return t, det, per_run


def fmt(det_k, exclude=("SUCCESS",)):
    return "; ".join(
        f"{lab} {v['fired']}/{v['n']}"
        for lab, v in det_k.items()
        if lab not in exclude and v["fired"]
    )


def run(config_path, output_root, command, lockfile):
    c = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("sim-penalty-calibration-config", c)
    gen = Path(c["generation_run"]["path"])
    manifest = gen / "manifest.jsonl"
    if sha256(manifest) != c["generation_run"]["manifest_sha256"]:
        raise ValueError("generation manifest SHA-256 differs from the config")
    data = Path(c["generation_run"]["derived_dir"]).expanduser()
    rows = [json.loads(x) for x in manifest.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if "label" in r]
    S = {}
    for r in rows:
        f = data / r["file"]
        if sha256(f) != r["sha256"]:
            raise ValueError(f"{r['file']} SHA-256 differs from the manifest")
        with np.load(f) as arr:
            S[r["run_id"]] = series({k: arr[k] for k in arr.files})
    succ = sorted([r for r in rows if r["label"] == "SUCCESS"], key=lambda r: r["run_id"])
    a, b = succ[0::2], succ[1::2]
    t, det, per_run = evaluate(rows, S, a, b, c)
    t2, det2, _ = evaluate(rows, S, b, a, c)
    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{c['run_label']}-{uuid4().hex[:8]}"
    out = Path(output_root) / c["analysis_id"] / run_id
    out.mkdir(parents=True, exist_ok=False)
    summary = {
        "thresholds": t,
        "thresholds_swapped_split": t2,
        "detection": det,
        "detection_swapped_split": det2,
        "n_runs": len(rows),
        "n_success_train": len(a),
        "n_success_heldout": len(b),
    }
    (out / "calibration_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (out / "calibration_per_run.json").write_text(
        json.dumps(per_run, indent=1) + "\n", encoding="utf-8"
    )
    thr_key = {
        "R1_object_slip_in_hand": "slip_m",
        "R2_hand_contact_loss": "contact_force_n",
        "R3_load_loss_arm_residual": "min_arm_residual",
        "R4_empty_grasp_residual": "empty_grasp_residual",
        "R5_body_tilt": "body_tilt_deg",
    }
    cols = [
        "candidate_id",
        "signal",
        "observable_on_real_robot",
        "threshold",
        "threshold_swapped_split",
        "threshold_source",
        "sim_detection_by_ground_truth",
        "sim_false_positive_heldout_success",
        "sim_false_positive_swapped_split",
        "real_data_evidence",
        "proposed_penalty_form",
        "limitations",
        "follow_up",
    ]
    with (out / "reward_candidates.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for cand in c["candidates"]:
            k = cand["candidate_id"]
            row = {x: cand.get(x, "") for x in cols}
            if k in det:
                row["threshold"] = round(t[thr_key[k]], 4)
                row["threshold_swapped_split"] = round(t2[thr_key[k]], 4)
                row["sim_detection_by_ground_truth"] = fmt(det[k])
                s1, s2 = det[k].get("SUCCESS", {}), det2[k].get("SUCCESS", {})
                row["sim_false_positive_heldout_success"] = f"{s1.get('fired')}/{s1.get('n')}"
                row["sim_false_positive_swapped_split"] = f"{s2.get('fired')}/{s2.get('n')}"
            else:
                row["sim_detection_by_ground_truth"] = "not testable in this simulation"
            w.writerow(row)
    fp = det["R2_hand_contact_loss"].get("SUCCESS", {})
    tests = [
        (
            "thresholds from held-in successes only",
            len(a) > 0 and len(b) > 0,
            f"train {len(a)}, held-out {len(b)}",
        ),
        ("all run files match manifest SHA-256", True, f"{len(rows)} files"),
        (
            "privileged contact-loss candidate has no held-out false positives",
            fp.get("fired", 1) == 0,
            f"{fp.get('fired')}/{fp.get('n')}",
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
        "data_category": "SIM_FAILURE",
        "inputs": [{"source": str(manifest), "version": gen.name, "sha256": sha256(manifest)}],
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
                f"{len(c['candidates'])} penalty candidates calibrated on {len(rows)} "
                "synthetic runs; exploratory"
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
