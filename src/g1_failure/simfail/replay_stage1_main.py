# ruff: noqa: E501
"""Real action replay, stage 1 (config v2): main phase, fall track.

Usage: python -m g1_failure.simfail.replay_stage1 --phase main [--workers 3]

Rules fixed before the main run (user decision 2026-12-30, after the pilot, before any main run):
- inputs: the pilot run folder PILOT_RUN, pinned by the SHA-256 of its run.json; thresholds,
  references and main ranges are read from it and their SHA-256 checked against its run.json;
- modifications: only those with a main range in the pilot (range = the first two adjacent grid
  points whose pilot failure shares bracket 0.5; 'steep' when an end lies outside 0.3-0.7);
  modifications without one are left out and listed;
- magnitude of modified run k of source e: uniform in the main range,
  rng = default_rng([20261231, e, k, modification code, 1000]); 30 sources x 4 draws;
- the complete-failure track stopped at the pilot (twins GRASPED 0/40 < 32) and is not run.

Per signal (S1-S4) and family the analysis follows the config: alarm = 5 frames above the
pilot threshold inside the alarm window; detection = fallen modified run with an alarm at
lead >= 0.2 s; false alarm = same-seed twin evaluated over the window of its modified run;
primary = per-source detection share minus false-alarm share, sign-flip test over sources
with at least one fallen run (10000 permutations, seed 20261231), Holm within the config's
families over the comparisons that ran, size criterion 0.3; boundary-sampling check.
"""

import csv
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.reference.split import load_split, require_allowed
from g1_failure.simfail import controller as ctl
from g1_failure.simfail import replay_stage0 as s0
from g1_failure.simfail import replay_stage0b as rb
from g1_failure.simfail import replay_stage1 as s1
from g1_failure.simfail.generate import git, sha256
from g1_failure.validation import validate

PILOT_RUN = "outputs/A06/20261230T072747Z-real-action-replay-stage1-pilot-e8d7cb9f"
PILOT_RUN_JSON_SHA256 = "a11a0c830047f7ccdbe2d93e0ddb3a999a3672c3f3ae8013c3e9c572aa5bbd6c"
MAGNITUDE_KEY = 1000
PERMUTATIONS, ALPHA = 10000, 0.05
OPERATOR_FAMILY = ("F1_arm_swing", "F2_waist_pitch_command", "F3_leg_target_offset")
CONTROL_MODS = ("E1_push", "E2_low_foot_friction")
SELF_DETECTION = {
    (
        "S4_D",
        "F1_arm_swing",
    ): "modification itself detected (the D related pairs include arm pairs); not interpreted"
}
VERDICT_YES = "signal warns before the fall"
VERDICT_NO = "no warning confirmed"


# ---- pure helpers (tested on synthetic input) -------------------------------------------------
def magnitude(rng_range, episode, k, mod):
    lo, hi = sorted(rng_range)
    rng = np.random.default_rng([s1.SEED, int(episode), int(k), s1.MOD_CODE[mod], MAGNITUDE_KEY])
    return float(rng.uniform(lo, hi))


def kept_modifications(main_ranges, mods):
    kept = [m for m in mods if "range" in main_ranges.get(m, {})]
    dropped = [m for m in mods if m not in kept]
    return kept, dropped


def sign_flip_p(diffs, n_perm=PERMUTATIONS, seed=s1.SEED):
    """Two-sided sign-flip p of the mean: (1 + #|perm mean| >= |obs|) / (1 + n_perm)."""
    d = np.asarray(diffs, float)
    if len(d) == 0:
        return float("nan")
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    perm = np.abs((signs * d).mean(axis=1))
    return float((1 + np.sum(perm >= obs - 1e-12)) / (1 + n_perm))


def holm(pvals):
    """Holm-adjusted p values (same order as given); NaN stays NaN and is not counted."""
    p = np.asarray(pvals, float)
    ok = np.flatnonzero(np.isfinite(p))
    adj = np.full(len(p), np.nan)
    order = ok[np.argsort(p[ok])]
    m, run = len(order), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        adj[j] = run
    return adj


def evaluate_run(sig, threshold, onset, dur, fall, n, fps, min_lead):
    """Alarm and lead of one modified run (window onset..fall or onset+dur+2 s)."""
    post = int(round(s1.POST_WINDOW_S * fps))
    start, stop = s1.alarm_window(onset, dur, fall, n, post)
    a = s1.alarm_frame(sig, threshold, start, stop)
    return {
        "alarm": a,
        "lead_s": s1.lead_s(fall, a, fps),
        "detected": s1.detected(fall, a, fps, min_lead),
        "window": (start, stop),
    }


def twin_false_alarm(sig, threshold, window, twin_fall):
    """Twin evaluated over its paired modified run's window, cut at the twin's own fall."""
    start, stop = window
    if twin_fall is not None:
        stop = min(stop, twin_fall)
    return s1.alarm_frame(sig, threshold, start, stop) is not None


def per_source_difference(rows, mods):
    """rows: dicts with source, mod, fell, detected, twin_alarm. Per source with at least one
    fallen run among `mods`: detection share over its fallen runs minus false-alarm share over
    the twin windows paired with all its runs of `mods`."""
    out = {}
    for e in sorted({r["source"] for r in rows}):
        rs = [r for r in rows if r["source"] == e and r["mod"] in mods]
        fallen = [r for r in rs if r["fell"]]
        if not fallen or not rs:
            continue
        out[e] = float(
            np.mean([r["detected"] for r in fallen]) - np.mean([r["twin_alarm"] for r in rs])
        )
    return out


def boundary_check(fall_share, twin_share, lo=0.3, hi=0.7, twin_max=0.1):
    return bool(lo <= fall_share <= hi and twin_share <= twin_max)


def verdict(p_holm, size, criterion):
    return (
        VERDICT_YES
        if (np.isfinite(p_holm) and p_holm < ALPHA and size >= criterion)
        else VERDICT_NO
    )


# ---- worker ----------------------------------------------------------------------------------
_W = {}


def _init(setup):
    _W.clear()
    _W.update(setup)
    _W["sim"] = s1.FallSim(
        setup["scene"], setup["palm"], setup["gc"], setup["policy_dir"], setup["profile"]
    )


def _signals(r, ref, fps):
    pairs = [(ctl.BODY.index(a), ctl.BODY.index(b)) for a, b in s1.RELATED_PICK_PAIRS]
    tr = {
        "pelvis_z": r["pelvis_z"],
        "tilt": r["tilt"],
        "abs_err": np.abs(r["lower_target"] - r["lower_q"]),
        "z": s1.window_pair_z(np.gradient(r["q"], 1.0 / fps, axis=0), pairs),
    }
    return {k: v.astype(np.float32) for k, v in s1.fall_signals(tr, ref).items()}


def _job(job):
    mod, value, e, k = job
    src = _W["episodes"][e]
    fps, lag = _W["fps"], _W["lag"]
    init, offset = s1.twin_noise(e, k)
    m = None if mod == "twin" else mod
    rng = None if m is None else s1.mod_rng(e, k, m)
    t0 = time.perf_counter()
    r = s1.fall_replay(
        _W["sim"],
        src["state"],
        src["b0"],
        src["b1"],
        lag,
        fps,
        _W["settle_s"],
        init,
        offset,
        m,
        value,
        rng,
    )
    ff = rb.fall_frame(
        r["bad"],
        r["pelvis_z"],
        _W["fall_rule"]["min_pelvis_z_m"],
        _W["fall_rule"]["sustain_frames"],
    )
    return job, {
        "fell": ff is not None,
        "fall_frame": ff,
        "onset": r["onset"],
        "dur": r["dur"],
        "n": r["n"],
        "signals": _signals(r, _W["ref"], fps),
        "seconds": round(time.perf_counter() - t0, 2),
    }


# ---- analysis --------------------------------------------------------------------------------
def analyse_main(results, thresholds, kept, c, fps):
    """Per-run evaluation, per-signal metrics, family tests, boundary checks."""
    min_lead = c["analysis"]["fall_track"]["min_lead"]["value"]
    lead_desc = c["analysis"]["fall_track"]["min_lead"]["descriptive_only"]["lead_s"]
    criterion = c["analysis"]["fall_track"]["size_criterion"]["value"]
    twins = {(e, k): res for (mod, _, e, k), res in results if mod == "twin"}
    run_rows, eval_rows = [], []
    for (mod, value, e, k), res in results:
        run_rows.append(
            {
                "mod": mod,
                "value": value,
                "source": e,
                "k": k,
                "fell": res["fell"],
                "fall_frame": res["fall_frame"],
                "onset": res["onset"],
                "dur": res["dur"],
                "n": res["n"],
                "seconds": res["seconds"],
            }
        )
        if mod == "twin":
            continue
        tw = twins[(e, k)]
        for s in s1.SIGNALS:
            thr = thresholds[s]["threshold"]
            ev = evaluate_run(
                res["signals"][s],
                thr,
                res["onset"],
                res["dur"],
                res["fall_frame"],
                res["n"],
                fps,
                min_lead,
            )
            fa = twin_false_alarm(tw["signals"][s], thr, ev["window"], tw["fall_frame"])
            eval_rows.append(
                {
                    "signal": s,
                    "mod": mod,
                    "value": value,
                    "source": e,
                    "k": k,
                    "fell": res["fell"],
                    "alarm": ev["alarm"],
                    "lead_s": ev["lead_s"],
                    "detected": ev["detected"],
                    "detected_lead_desc": s1.detected(
                        res["fall_frame"], ev["alarm"], fps, lead_desc
                    ),
                    "twin_alarm": fa,
                }
            )
    metrics = []
    for s in s1.SIGNALS:
        for mod in kept:
            rs = [r for r in eval_rows if r["signal"] == s and r["mod"] == mod]
            fallen = [r for r in rs if r["fell"]]
            leads = [r["lead_s"] for r in fallen if r["lead_s"] is not None]
            metrics.append(
                {
                    "signal": s,
                    "mod": mod,
                    "n_runs": len(rs),
                    "n_fallen": len(fallen),
                    "detection_share": float(np.mean([r["detected"] for r in fallen]))
                    if fallen
                    else None,
                    "detection_share_lead_0_5s_descriptive": float(
                        np.mean([r["detected_lead_desc"] for r in fallen])
                    )
                    if fallen
                    else None,
                    "no_alarm_share_fallen": float(np.mean([r["alarm"] is None for r in fallen]))
                    if fallen
                    else None,
                    "lead_median_s": float(np.median(leads)) if leads else None,
                    "lead_q1_s": float(np.percentile(leads, 25)) if leads else None,
                    "lead_q3_s": float(np.percentile(leads, 75)) if leads else None,
                    "false_alarm_share": float(np.mean([r["twin_alarm"] for r in rs]))
                    if rs
                    else None,
                    "note": SELF_DETECTION.get((s, mod), ""),
                }
            )
    # boundary checks
    twin_fell = float(np.mean([t["fell"] for t in twins.values()]))
    boundary = {}
    for mod in kept:
        fr = [res["fell"] for (m, _, _, _), res in results if m == mod]
        share = float(np.mean(fr))
        boundary[mod] = {
            "fall_share": share,
            "twin_fall_share": twin_fell,
            "on_boundary": boundary_check(share, twin_fell),
        }
    # family tests
    families = {
        "primary": [m for m in OPERATOR_FAMILY if m in kept],
        "controls": [m for m in CONTROL_MODS if m in kept],
    }
    tests = []
    for fam, mods in families.items():
        if fam == "primary":
            groups = [("pooled:" + "+".join(mods), mods)] if mods else []
        else:
            groups = [(m, [m]) for m in mods]
        fam_rows = []
        for label, ms in groups:
            on_b = all(boundary[m]["on_boundary"] for m in ms)
            for s in s1.SIGNALS:
                rs = [r for r in eval_rows if r["signal"] == s and r["mod"] in ms]
                diffs = per_source_difference(rs, ms)
                d = list(diffs.values())
                size = float(np.mean(d)) if d else float("nan")
                p = sign_flip_p(d) if on_b else float("nan")
                fam_rows.append(
                    {
                        "family": fam,
                        "comparison": f"{s} x {label}",
                        "signal": s,
                        "mods": "+".join(ms),
                        "n_sources": len(d),
                        "mean_difference": size,
                        "p": p,
                        "on_boundary": on_b,
                        "note": "; ".join(
                            SELF_DETECTION[(s, m)] for m in ms if (s, m) in SELF_DETECTION
                        ),
                    }
                )
        adj = holm([r["p"] for r in fam_rows])
        for r, a in zip(fam_rows, adj, strict=True):
            r["p_holm"] = a
            r["holm_m"] = int(np.isfinite([x["p"] for x in fam_rows]).sum())
            r["verdict"] = (
                verdict(a, r["mean_difference"], criterion)
                if r["on_boundary"]
                else "off-boundary: descriptive only"
            )
        tests += fam_rows
    return {
        "runs": run_rows,
        "evaluations": eval_rows,
        "metrics": metrics,
        "boundary": boundary,
        "tests": tests,
        "twin_fall_share": twin_fell,
    }


# ---- run -------------------------------------------------------------------------------------
def _load_pilot():
    pr = Path(PILOT_RUN)
    if sha256(pr / "run.json") != PILOT_RUN_JSON_SHA256:
        raise ValueError("pilot run.json SHA-256 differs from the pinned value")
    rec = json.loads((pr / "run.json").read_text(encoding="utf-8"))
    if rec["results"]["status"] != "PASS" or rec["config"]["sha256"] != s1.EXPECTED_CONFIG_SHA256:
        raise ValueError("pilot run is not a PASS run of the frozen v2 config")
    for f in rec["generated_files"]:
        if sha256(pr / f["path"]) != f["sha256"]:
            raise ValueError(f"pilot file {f['path']} SHA-256 differs from its run.json")
    summary = json.loads((pr / "summary.json").read_text(encoding="utf-8"))
    thresholds = json.loads((pr / "thresholds.json").read_text(encoding="utf-8"))
    ref = dict(np.load(pr / "references.npz"))
    return rec, summary, thresholds, ref


def run_main(config_path, output_root, command, lockfile, workers=1):
    cfg_sha = s1.check_config_sha(config_path)
    c = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("real-action-replay-stage1-config", c)
    prof = c["controller_profile"]["value"]
    c0 = s1._pinned(c, "stage0")
    cb = s1._pinned(c, "stage0b_deploy")
    for path_sha in (c0["model"], cb["scene"], c0["split"]):
        if sha256(path_sha["path"]) != path_sha["sha256"]:
            raise ValueError(f"{path_sha['path']} SHA-256 differs")
    yml = cb["controller_profile"]["source_yaml"]
    if sha256(yml["path"]) != yml["sha256"]:
        raise ValueError("controller profile yaml SHA-256 differs")
    ctl.check_profile_yaml(prof, Path(yml["path"]).expanduser().read_text(encoding="utf-8"))
    pdir = Path(cb["balance_policy_dir"]).expanduser()
    for k, h in cb["balance_policy_sha256"].items():
        if sha256(pdir / f"GR00T-WholeBodyControl-{k}.onnx") != h:
            raise ValueError(f"{k} policy SHA-256 differs")
    pilot_rec, pilot_sum, thresholds, ref = _load_pilot()
    split = load_split(c0["split"]["path"])
    ex = c0["sources"]["exclude_flags"]
    pilot = c["sources"]["pilot"]["value"]["episodes"]
    main_cfg = c["sources"]["main"]["value"]
    pool = [e for e in split["reference"] if int(e) not in set(pilot)]
    sources = s0.select_sources(pool, split["flags"], ex, main_cfg["n"], main_cfg["seed"])
    if sources != main_cfg["episodes"]:
        raise ValueError("main sources differ from the frozen list")
    sources = require_allowed(sources, split, [c0["sources"]["role"]])
    kept, dropped = kept_modifications(pilot_sum["main_ranges"], s1.FALL_MODS)

    root = Path(c0["dataset"]["root"]).expanduser()
    sums = {}
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, rel = line.split(None, 1)
            sums[rel.strip()] = h
    names = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))["features"][
        "observation.state"
    ]["names"]
    meta = {
        m["episode_index"]: m
        for m in map(json.loads, (root / "meta" / "episodes.jsonl").read_text().splitlines())
    }
    idx = s0.name_index(names, ctl.BODY + ctl.hand("left") + ctl.hand("right"))
    episodes = {e: s1._source_data(root, sums, meta, idx, c0, e) for e in sources}
    draws = c["pilot_calibration"]["main_draws_per_source"]["value"]
    jobs = [("twin", None, e, k) for e in sources for k in range(draws)]
    jobs += [
        (m, magnitude(pilot_sum["main_ranges"][m]["range"], e, k, m), e, k)
        for m in kept
        for e in sources
        for k in range(draws)
    ]
    setup = {
        "scene": cb["scene"]["path"],
        "palm": c0["palm_point"],
        "gc": c0["controller"]["gravity_compensation"],
        "policy_dir": str(pdir),
        "profile": prof,
        "episodes": episodes,
        "fps": c0["fps"],
        "lag": c0["lag_frames"],
        "settle_s": cb["settle_s"],
        "fall_rule": cb["fall"],
        "ref": ref,
    }
    t0 = time.perf_counter()
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers, initializer=_init, initargs=(setup,)) as ex_:
            results = list(ex_.map(_job, jobs, chunksize=4))
    else:
        _init(setup)
        results = [_job(j) for j in jobs]
    wall = time.perf_counter() - t0
    a = analyse_main(results, thresholds, kept, c, c0["fps"])

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{c['run_label']}-main-{uuid4().hex[:8]}"
    out = Path(output_root) / c["analysis_id"] / run_id
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (
        ("runs.csv", a["runs"]),
        ("evaluations.csv", a["evaluations"]),
        ("metrics.csv", a["metrics"]),
        ("tests.csv", a["tests"]),
    ):
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    np.savez_compressed(
        out / "signals.npz",
        **{
            f"{m}|{e}|{k}|{s}": res["signals"][s]
            for (m, _, e, k), res in results
            for s in s1.SIGNALS
        },
    )
    summary = {
        "controller_profile": ctl.profile_record(prof),
        "pilot_run": Path(PILOT_RUN).name,
        "pilot_run_json_sha256": PILOT_RUN_JSON_SHA256,
        "kept_modifications": {m: pilot_sum["main_ranges"][m] for m in kept},
        "dropped_modifications": dropped,
        "complete_failure_track": "not run: stopped at the pilot (twins GRASPED 0/40, below 32); the left wrist-yaw (palm) link hits the handle 0.6-1.6 s before the close frame (exploratory diagnosis, 5 sources)",
        "boundary": a["boundary"],
        "twin_fall_share": a["twin_fall_share"],
        "thresholds": {s: thresholds[s]["threshold"] for s in s1.SIGNALS},
        "wall_seconds": round(wall, 1),
        "workers": workers,
    }
    summary = s1._finite(summary)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    n_exp = len(jobs)
    tests = [
        (
            "config is the frozen v2 (SHA-256 checked before the run)",
            cfg_sha == s1.EXPECTED_CONFIG_SHA256,
            cfg_sha[:12],
        ),
        (
            "pilot run pinned by run.json SHA-256 and its files checked",
            True,
            PILOT_RUN_JSON_SHA256[:12],
        ),
        (
            "main sources equal the frozen list (30, disjoint from the pilot)",
            len(sources) == 30 and not set(sources) & set(pilot),
            f"{len(sources)} sources",
        ),
        ("every planned main job ran", len(results) == n_exp, f"{len(results)}/{n_exp}"),
    ]
    limitations = list(c["limitations"]) + [
        f"Modifications without a pilot main range are left out: {', '.join(dropped)}.",
        "Complete-failure track not run (stopped at the pilot gate: twins GRASPED 0/40).",
        "Holm is applied within the config's families over the comparisons that ran; the comparisons of left-out modifications and of the complete-failure track did not run.",
        "Both kept ranges are steep (a bracket end outside 0.3-0.7); the boundary-sampling check decides whether a modification's tests are interpreted.",
        "Simulated robot only (MuJoCo, GR00T Balance policy, deploy profile); not a real-robot result and not a cause.",
    ]
    if git("status", "--porcelain"):
        limitations.append(
            "Working tree had uncommitted changes; git_commit_sha is the base commit."
        )
    prov = s1.provenance(cfg_sha, git("rev-parse", "--verify", "HEAD"), prof)
    n_yes = sum(t["verdict"] == VERDICT_YES for t in a["tests"])
    record = {
        "schema_version": "0.1.0",
        "analysis_id": c["analysis_id"],
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": prov["git_commit_sha"],
        "data_category": c["data_category"],
        "inputs": [
            {
                "source": c0["dataset"]["id"],
                "version": c0["dataset"]["revision"],
                "sha256": sha256(root / "SHA256SUMS"),
            },
            {
                "source": c0["split"]["path"],
                "version": split["version"],
                "sha256": c0["split"]["sha256"],
            },
            {
                "source": cb["scene"]["source"],
                "version": cb["scene"]["version"],
                "sha256": cb["scene"]["sha256"],
            },
            {
                "source": "GR00T-WholeBodyControl Balance ONNX",
                "version": "1e1ec4f",
                "sha256": cb["balance_policy_sha256"]["Balance"],
            },
            {
                "source": PILOT_RUN,
                "version": "stage-1 pilot run.json",
                "sha256": PILOT_RUN_JSON_SHA256,
            },
            {
                "source": "controller profile {name}: ang_vel_scale {ang_vel_scale}, cmd_scale {cmd_scale}, knee_kp {knee_kp}".format(
                    **prov["controller_profile"]
                ),
                "version": prof,
                "sha256": yml["sha256"],
            },
        ],
        "config": {"path": str(config_path), "sha256": cfg_sha},
        "command": [sys.executable, "-m", "g1_failure.simfail.replay_stage1", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": sha256(lockfile)},
        },
        "results": {
            "status": "PASS" if all(ok for _, ok, _ in tests) else "FAIL",
            "summary": f"stage-1 main (fall track), config v2 {cfg_sha[:12]}, profile {prof}, pilot {Path(PILOT_RUN).name}; modifications {', '.join(kept)}; {n_yes}/{len(a['tests'])} comparisons '{VERDICT_YES}'",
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
