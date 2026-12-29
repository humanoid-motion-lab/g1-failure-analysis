"""Apply the Trash-normal penalty thresholds (R3 load loss, R4 empty grasp) to judged
induced-failure attempts.

Failure episodes are read only through the judgement gate. Thresholds are not re-fitted: they
come from the normal re-fit run (file and SHA-256 fixed in the config). Normal firing is
length-matched: for every failure attempt the expected normal rate is the share of normal holds
that fire within the same number of frames. Episodes are the unit of inference; attempts are
listed by clip ID only (no episode index), so the clip-to-episode mapping stays out of outputs.
"""

import csv
import hashlib
import json
import platform
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.application import gate
from g1_failure.phase import align as al
from g1_failure.reference.split import load_split, require_allowed
from g1_failure.simfail import real_normal as rn
from g1_failure.simfail.generate import git, sha256
from g1_failure.validation import validate


def read_episode(root, sums, e):
    rel = f"data/chunk-000/episode_{e:06d}.parquet"
    path = root / rel
    if hashlib.sha256(path.read_bytes()).hexdigest() != sums[rel]:
        raise ValueError(f"{rel} SHA-256 differs from SHA256SUMS")
    import pyarrow.parquet as pq

    return pq.read_table(path, columns=list(rn.COLUMNS)).to_pydict()


def raw_series(table, nc):
    state = np.stack(table["observation.state"])
    target = np.stack(table["action.wbc"])
    arm, fingers = nc["left_arm_joints"], nc["left_finger_joints"]
    closed = al.debounce(
        np.abs(np.stack(table["teleop.left_hand_joints"])).sum(axis=1) > 0, nc["debounce_frames"]
    )
    return {
        "arm_res": np.linalg.norm(target[:, arm] - state[:, arm], axis=1),
        "finger_res": np.linalg.norm(target[:, fingers] - state[:, fingers], axis=1),
        "mode": np.stack(table["teleop.stream_mode"]).ravel().astype(int),
        "closures": al.closures(closed),
    }


def r3_first(arm_res, mode, idx, thr, sustain):
    if len(idx) < sustain:
        return None
    k = rn.sustained(arm_res[idx] < rn.by_mode(thr, mode[idx]), sustain)
    return None if k is None else int(idx[k])


def r7_fires(finger_res, idx, thr, sustain):
    """R7 slip-in-hand: fingers close past the normal empty-grasp level while holding."""
    if len(idx) < sustain:
        return None
    return rn.sustained(finger_res[idx] < thr, sustain) is not None


def attempt_eval(s, first, last, nc, t, settle, thr3, rule="rise_inside", thr7=None):
    """R3/R4/R7 for one judged attempt; None marks 'not evaluable'.

    rule "rise_inside": the first closure whose rising edge lies in the attempt window.
    rule "active_or_rise": if there is none, the closure already active at the window start
    (carried in from before the window); R4 is not evaluated for a carried closure because its
    check window lies before the attempt.
    """
    inside = [(r, rel) for r, rel in s["closures"] if first <= r <= last]
    carried = False
    if not inside and rule == "active_or_rise":
        inside = [(r, rel) for r, rel in s["closures"] if r < first < rel]
        carried = bool(inside)
    if not inside:
        return {
            "closure": False,
            "carried": False,
            "R3": None,
            "R4": None,
            "R7": None,
            "r3_frames": 0,
        }
    rise, release = inside[0]
    lo, hi = nc["close_check_frames"]
    r4 = None
    if not carried:
        w4 = np.arange(rise + lo, min(rise + hi, release, last + 1))
        if len(w4) >= 5:
            r4 = bool(s["finger_res"][w4].mean() < t["R4_empty_grasp_residual"]["all"])
    w3 = np.arange(max(first, rise + settle) if carried else rise + settle, min(release, last + 1))
    r3 = None
    if len(w3) >= nc["sustain_frames"]:
        r3 = r3_first(s["arm_res"], s["mode"], w3, thr3, nc["sustain_frames"]) is not None
    if thr7 is None:
        thr7 = t["R4_empty_grasp_residual"]["all"]
    r7 = r7_fires(s["finger_res"], w3, thr7, nc["sustain_frames"])
    return {
        "closure": True,
        "carried": carried,
        "R3": r3,
        "R4": r4,
        "R7": r7,
        "r3_frames": int(len(w3)),
    }


def normal_holds(root, sums, split, meta, nc, settle):
    """(arm_res, mode, hold frame indices, R4 mean, finger_res) for every normal episode."""
    episodes = require_allowed(
        split["reference"] + split["confirm"], split, ["reference", "confirm"]
    )
    reference = set(split["reference"])
    out = []
    for e in episodes:
        s = rn.episode_series(read_episode(root, sums, e), meta[e]["phase_boundaries_s"], nc)
        rise, release = s["hold"]
        idx = np.arange(rise + settle, min(release, s["boundaries"][3]))
        lo, hi = nc["close_check_frames"]
        r4 = float(s["finger_res"][rise + lo : min(rise + hi, release)].mean())
        role = "reference" if e in reference else "confirm"
        out.append((s["arm_res"], s["mode"], idx, r4, s["finger_res"], role))
    return out


def normal_rate_r3(holds, n_frames, thr3, sustain):
    hits = [r3_first(h[0], h[1], h[2][:n_frames], thr3, sustain) is not None for h in holds]
    return float(np.mean(hits))


def normal_rate_r7(holds, n_frames, thr, sustain):
    return float(np.mean([bool(r7_fires(h[4], h[2][:n_frames], thr, sustain)) for h in holds]))


def hold_floor(finger_res, idx, sustain):
    """Lowest level the finger residual stays below for `sustain` frames inside the hold:
    R7 fires on this hold exactly when its threshold is above this value."""
    x = finger_res[idx]
    if len(x) < sustain:
        return None
    return float(np.lib.stride_tricks.sliding_window_view(x, sustain).max(axis=1).min())


def r7_threshold(holds, sustain, pct):
    """Episode-level percentile of hold floors over the reference role only."""
    floors = [hold_floor(h[4], h[2], sustain) for h in holds if h[5] == "reference"]
    return float(np.percentile([f for f in floors if f is not None], pct))


def in_group(row, entries):
    return row["manner"] in entries or f"{row['stage']}/{row['manner']}" in entries


def poisson_binomial_tail(p, observed, n_sim, seed):
    """P(sum of independent Bernoulli(p_i) >= observed) by simulation."""
    if not p:
        return None
    rng = np.random.default_rng(seed)
    sims = (rng.random((n_sim, len(p))) < np.asarray(p)).sum(axis=1)
    return float((sims >= observed).mean())


def summarise(rows, holds, nc, t, thr3, c, settle, groups, candidates=("R3", "R4"), thr7=None):
    """Per group: attempts fired / evaluable vs length-matched normal, and episode level."""
    out = {}
    for g, manners in groups.items():
        for cand in candidates:
            sel = [r for r in rows if in_group(r, manners) and r[cand] is not None]
            if cand == "R3":
                p = [normal_rate_r3(holds, r["r3_frames"], thr3, nc["sustain_frames"]) for r in sel]
            elif cand == "R7":
                if thr7 is None:
                    thr7 = t["R4_empty_grasp_residual"]["all"]
                p = [normal_rate_r7(holds, r["r3_frames"], thr7, nc["sustain_frames"]) for r in sel]
            else:
                base = float(np.mean([h[3] < t["R4_empty_grasp_residual"]["all"] for h in holds]))
                p = [base] * len(sel)
            fired = sum(r[cand] for r in sel)
            by_ep = defaultdict(list)
            for r, pi in zip(sel, p, strict=True):
                by_ep[r["_episode"]].append((r[cand], pi))
            ep_fired = sum(any(f for f, _ in v) for v in by_ep.values())
            ep_p = [1 - np.prod([1 - pi for _, pi in v]) for v in by_ep.values()]
            loo = [
                (
                    sum(any(f for f, _ in v) for k, v in by_ep.items() if k != drop)
                    / max(1, len(by_ep) - 1)
                )
                for drop in by_ep
            ]
            out[f"{g}:{cand}"] = {
                "manners": manners,
                "attempts_fired": f"{fired}/{len(sel)}",
                "attempts_expected_normal": round(float(sum(p)), 2),
                "episodes_fired": f"{ep_fired}/{len(by_ep)}",
                "episodes_expected_normal": round(float(sum(ep_p)), 2),
                "episode_tail_p": poisson_binomial_tail(ep_p, ep_fired, c["n_sim"], c["seed"]),
                "episode_fraction_leave_one_out": [round(min(loo), 3), round(max(loo), 3)]
                if loo
                else None,
            }
    return out


def holm(p):
    order = np.argsort(p)
    adj, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def run(config_path, output_root, command, lockfile):
    c = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("penalty-failure-check-config", c)
    for key in ("normal_config", "normal_summary", "split"):
        if sha256(c[key]["path"]) != c[key]["sha256"]:
            raise ValueError(f"{key} SHA-256 differs from the config")
    nc = json.loads(Path(c["normal_config"]["path"]).read_text(encoding="utf-8"))
    t = json.loads(Path(c["normal_summary"]["path"]).read_text(encoding="utf-8"))["thresholds"]
    rows_j, episodes, _ = gate.load_judgements(
        c["judgements"]["path"],
        c["taxonomy"]["path"],
        c["taxonomy"]["sha256"],
        c["failure_range"],
        False,
    )
    if sha256(c["judgements"]["path"]) != c["judgements"]["sha256"]:
        raise ValueError("judgement file SHA-256 differs from the config")
    split = rn.restrict_reference(load_split(c["split"]["path"]), nc)
    root = Path(nc["dataset"]["root"]).expanduser()
    sums = {}
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, p = line.split(None, 1)
            sums[p.strip()] = h
    meta_path = root / "meta" / "episodes.jsonl"
    meta = {m["episode_index"]: m for m in map(json.loads, meta_path.read_text().splitlines())}
    series = {e: raw_series(read_episode(root, sums, e), nc) for e in episodes}
    groups = c["manner_groups"]
    variants = {
        "main": (nc["settle_frames"], t["R3_load_loss_arm_residual"]),
        **{f"settle_{s}": (s, t["R3_load_loss_arm_residual"]) for s in c["settle_alternatives"]},
        "pooled_threshold": (nc["settle_frames"], {"all": t["R3_load_loss_arm_residual"]["all"]}),
    }
    results, main_rows, r7_info = {}, None, {}
    r7_spec = c.get("r7_threshold")
    for name, (settle, thr3) in variants.items():
        holds = normal_holds(root, sums, split, meta, nc, settle)
        thr7 = None
        if r7_spec:
            thr7 = r7_threshold(holds, nc["sustain_frames"], r7_spec["episode_pct"])
            floors = {
                role: [hold_floor(h[4], h[2], nc["sustain_frames"]) for h in holds if h[5] == role]
                for role in ("reference", "confirm")
            }
            r7_info[name] = {
                "threshold": thr7,
                "normal_full_hold_firing": {
                    role: f"{sum(f is not None and f < thr7 for f in v)}/{len(v)}"
                    for role, v in floors.items()
                },
            }
        rows = []
        for r in sorted(rows_j, key=lambda r: (r["clip_id"], r["attempt"])):
            ev = attempt_eval(
                series[r["episode_index"]],
                r["log_frame_first"],
                r["log_frame_last"],
                nc,
                t,
                settle,
                thr3,
                c.get("window_rule", "rise_inside"),
                thr7,
            )
            rows.append(
                {
                    "clip_id": r["clip_id"],
                    "attempt": r["attempt"],
                    "stage": r["stage"],
                    "manner": r["manner"],
                    "hand_state": r["hand_state"],
                    **ev,
                    "_episode": r["episode_index"],
                }
            )
        results[name] = summarise(
            rows,
            holds,
            nc,
            t,
            thr3,
            c,
            settle,
            groups,
            tuple(c.get("candidates", ("R3", "R4"))),
            thr7,
        )
        if name == "main":
            main_rows = rows
    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{c['run_label']}-{uuid4().hex[:8]}"
    out = Path(output_root) / c["analysis_id"] / run_id
    out.mkdir(parents=True, exist_ok=False)
    cols = [
        "clip_id",
        "attempt",
        "stage",
        "manner",
        "hand_state",
        "closure",
        "carried",
        "R3",
        "R4",
        "R7",
        "r3_frames",
    ]
    with (out / "attempt_firing.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(main_rows)
    summary = {
        "reference_excluded": sorted(nc.get("reference_exclude", {}).get("episodes", [])),
        "n_attempts": len(main_rows),
        "n_episodes": len(episodes),
        "attempts_without_closure": sum(not r["closure"] for r in main_rows),
        "attempts_with_carried_closure": sum(r["carried"] for r in main_rows),
        "window_rule": c.get("window_rule", "rise_inside"),
        "r7_threshold_from_normal_holds": r7_info or None,
        "by_manner": {
            m: {
                "n": sum(r["manner"] == m for r in main_rows),
                "closure": sum(r["manner"] == m and r["closure"] for r in main_rows),
            }
            for m in sorted({r["manner"] for r in main_rows})
        },
        "results": results,
        "thresholds_used": {
            k: t[k] for k in ("R3_load_loss_arm_residual", "R4_empty_grasp_residual")
        },
    }
    (out / "failure_check_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    main = results["main"]
    tests = [
        (
            "thresholds taken unchanged from the normal re-fit run",
            True,
            c["normal_summary"]["sha256"][:12],
        ),
        (
            "failure episodes read only through the judgement gate",
            True,
            f"{len(episodes)} judged episodes",
        ),
    ]
    raw = [main[h]["episode_tail_p"] for h in c["hypotheses"]]
    adj = holm([1.0 if p is None else p for p in raw])
    summary["holm"] = dict(zip(c["hypotheses"], adj, strict=True))
    (out / "failure_check_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for h, p, q in zip(c["hypotheses"], raw, adj, strict=True):
        r = main[h]
        tests.append(
            (
                f"{h} fires above length-matched normal (episodes, Holm over {len(adj)})",
                q < c["alpha"],
                f"{r['episodes_fired']} vs expected {r['episodes_expected_normal']}, "
                f"p={p}, Holm {q:.4g}",
            )
        )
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
        "data_category": "REAL_G1_FAILURE",
        "inputs": [
            {
                "source": nc["dataset"]["id"],
                "version": nc["dataset"]["revision"],
                "sha256": sha256(root / "SHA256SUMS"),
            },
            {
                "source": c["judgements"]["path"],
                "version": "702c2aa6 merged judgements",
                "sha256": c["judgements"]["sha256"],
            },
            {
                "source": c["normal_summary"]["path"],
                "version": "normal re-fit",
                "sha256": c["normal_summary"]["sha256"],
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
                f"R3/R4 normal thresholds applied to {len(main_rows)} judged attempts in "
                f"{len(episodes)} induced-failure episodes; exploratory, hypothesis "
                "outcomes listed under tests"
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
