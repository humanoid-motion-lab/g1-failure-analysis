# ruff: noqa: E501  (Korean labels and rule text are kept on one line each)
"""A04 exploratory, descriptive only: are tracking-error offsets in the induced-failure session
(episodes 81-117) session-wide or limited to the failure window? No new tests, no p-values.

Tracking error e = action.wbc - observation.state per joint (all 43 joints of the frozen v4
list; the 14 hand joints are listed separately). Segments per episode:
  pre_pick   frames before the publisher pick start (walk_end)
  failure    first failed attempt window (window B), induced episodes only
  regrasp    first regrasp window (window B), induced episodes only
  normal_B   the normal episode's window B (the normal counterpart of failure and regrasp)
  post_pick  frames from the publisher pick end on
Window frames come from existing runs (p1-order-checks windows.csv for failure and regrasp,
success-graphs windows.csv for normal window B); no judging sheet is read.

Normal range per (segment, joint): pooled frames of the 64 normal episodes, median +- 2 x
(1.4826 MAD + 0.001 rad), the same band width as the results-summary figure 2. failure and
regrasp are compared with the normal_B band.

Rule fixed before the run (descriptive classification, not a test):
  shift(segment) = (induced mean of episode means - normal mean of episode means)
                   / (1.4826 x MAD of the normal episode means + 0.001)
  a segment is shifted when |shift| >= 2.
  SESSION_WIDE   pre_pick, failure, regrasp and post_pick all shifted with the same sign
  FAILURE_ONLY   failure shifted, pre_pick and post_pick not shifted
  NEITHER        anything else
Joints are ranked by the mean |induced - normal| difference (rad) over the four segments.
"""

import csv
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.graph import failure_relations as fr
from g1_failure.reference import data
from g1_failure.reference import split as sp
from g1_failure.validation import validate

WT = Path(__file__).resolve().parents[3]
REAL_BASE = WT / "configs/a04_failure_relations_exploratory.json"
SOURCES = {
    "p1_order": "A04/20261229T050121Z-a04-p1-order-checks-exploratory-real-345ceaad",
    "success_graphs": "A04/20261229T051058Z-success-graphs-n64-B-3f5d5022",
}
INDUCED = list(range(81, 118))
SEGMENTS = ("pre_pick", "failure", "regrasp", "normal_B", "post_pick")
COMPARE = {
    "pre_pick": "pre_pick",
    "failure": "normal_B",
    "regrasp": "normal_B",
    "post_pick": "post_pick",
}
BAND_K, SHIFT_K, MAD_SCALE, FLOOR = 2.0, 2.0, 1.4826, 0.001
MIN_WINDOW = 100
SEGMENT_KO = {
    "pre_pick": "pick 전",
    "failure": "실패 창",
    "regrasp": "재파지 창",
    "normal_B": "정상 파지 창",
    "post_pick": "pick 후",
}
CLASS_KO = {
    "SESSION_WIDE": "세션 전체의 일정한 어긋남으로 보임",
    "FAILURE_ONLY": "실패 구간에 국한됨",
    "NEITHER": "어느 쪽도 아님(작거나 섞임)",
}


# ---- pure helpers (tested on synthetic data) -------------------------------------------------
def segment_masks(frame, pick_start, pick_end, windows):
    """{segment: bool mask}. windows: {segment: (first_frame, end_frame_exclusive)}."""
    out = {"pre_pick": frame < pick_start, "post_pick": frame >= pick_end}
    for name, (a, b) in windows.items():
        out[name] = (frame >= a) & (frame < b)
    return out


def robust_band(values, k=BAND_K):
    """(low, high) per column: median +- k x (1.4826 MAD + floor), NaN ignored."""
    med = np.nanmedian(values, axis=0)
    mad = np.nanmedian(np.abs(values - med), axis=0)
    half = k * (MAD_SCALE * mad + FLOOR)
    return med - half, med + half


def robust_spread(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return MAD_SCALE * float(np.median(np.abs(v - np.median(v)))) + FLOOR


def classify(shifts, k=SHIFT_K):
    """shifts: {segment: shift in normal-spread units} for pre_pick, failure, regrasp, post_pick."""
    s = {n: shifts.get(n, np.nan) for n in ("pre_pick", "failure", "regrasp", "post_pick")}
    hit = {n: np.isfinite(v) and abs(v) >= k for n, v in s.items()}
    signs = {np.sign(v) for v in s.values() if np.isfinite(v)}
    if all(hit.values()) and len(signs) == 1:
        return "SESSION_WIDE"
    if hit["failure"] and not hit["pre_pick"] and not hit["post_pick"]:
        return "FAILURE_ONLY"
    return "NEITHER"


# ---- run --------------------------------------------------------------------------------------
def _rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(outputs_root, command, lockfile):
    if fr.git("status", "--porcelain"):
        raise RuntimeError("working tree has uncommitted changes; commit before the run")
    root = Path(outputs_root).expanduser()
    src = {k: root / v for k, v in SOURCES.items()}
    base = json.loads(REAL_BASE.read_text(encoding="utf-8"))
    inputs_pinned = {k: v for k, v in base["inputs"].items() if k != "judgements"}
    paths = {k: fr.pinned(v, k) for k, v in inputs_pinned.items()}
    frozen = json.loads(paths["frozen_config"].read_text(encoding="utf-8"))
    fa = json.loads(paths["failure_application_config"].read_text(encoding="utf-8"))
    fps = frozen["fps"]
    joints = frozen["joints"]
    hands = set(frozen["excluded_joints"])
    split = sp.load_split(paths["reference_split"])
    reference = sp.require_allowed(split["reference"], split, ["reference"])
    excluded = set(base["normal"]["exclude_episodes"])
    normal_eps = [e for e in reference if e not in excluded]

    p1_path = src["p1_order"] / "windows.csv"
    sg_path = src["success_graphs"] / "windows.csv"
    windows = {}
    for r in _rows(p1_path):
        role = r["role"] if r["group"] in ("attempt1", "regrasp_first") else None
        if role in ("failure_first", "regrasp_first") and int(r["n_frames"]) >= MIN_WINDOW:
            a = round(float(r["start_s"]) * fps)
            seg = "failure" if role == "failure_first" else "regrasp"
            windows.setdefault(int(r["episode"]), {})[seg] = (a, a + int(r["n_frames"]))
    for r in _rows(sg_path):
        if r["kept"] == "True":
            windows.setdefault(int(r["episode"]), {})["normal_B"] = (
                int(r["first_frame"]),
                int(r["last_frame"]) + 1,
            )
    tests = []
    n_fail = sum("failure" in windows.get(e, {}) for e in INDUCED)
    n_reg = sum("regrasp" in windows.get(e, {}) for e in INDUCED)
    n_nb = sum("normal_B" in windows.get(e, {}) for e in normal_eps)
    tests.append(
        (
            "window counts equal the null-check run (18 failure, 23 regrasp, 64 normal)",
            (n_fail, n_reg, n_nb) == (18, 23, 64),
            f"{n_fail}, {n_reg}, {n_nb}",
        )
    )

    finputs = {k: fr.expand(v["path"]) for k, v in frozen["inputs"].items()}
    meta = data.read_meta(finputs["episodes_jsonl"])
    induced = [e for e in INDUCED if e in meta]
    eps = data.load_episodes(
        finputs["a02_parquet"],
        finputs["frame_channels"],
        meta,
        sorted(set(induced) | set(normal_eps)),
        joints,
        fps,
        (),
        fa["channel_exclusions"]["hand_command_elements"],
    )
    # per episode, per segment: frames of e
    seg_err = {}
    modes = {}
    for e, ep in eps.items():
        err = ep.target - ep.position
        masks = segment_masks(ep.frame, ep.pick_start, ep.pick_end, windows.get(e, {}))
        for s, m in masks.items():
            if m.any():
                seg_err[(e, s)] = err[m]
                modes[(e, s)] = sorted({int(x) for x in ep.stream_mode[m]})
    # normal bands per segment
    bands = {}
    for s in ("pre_pick", "normal_B", "post_pick"):
        pooled = np.concatenate([seg_err[(e, s)] for e in normal_eps if (e, s) in seg_err])
        bands[s] = robust_band(pooled)
    per_ep = []
    for (e, s), v in sorted(seg_err.items()):
        lo, hi = bands[COMPARE.get(s, s)]
        mean = np.nanmean(v, axis=0)
        out = np.nanmean((v < lo) | (v > hi), axis=0)
        group = "induced" if e in INDUCED else "normal"
        for j, name in enumerate(joints):
            per_ep.append(
                {
                    "group": group,
                    "episode": e,
                    "segment": s,
                    "joint": name,
                    "n_frames": len(v),
                    "stream_modes": " ".join(map(str, modes[(e, s)])),
                    "mean_error_rad": f"{mean[j]:.6f}",
                    "frac_outside_normal": f"{out[j]:.4f}",
                }
            )
    idx = {}
    for r in per_ep:
        idx.setdefault((r["group"], r["segment"], r["joint"]), []).append(r)
    summary, ranked = [], []
    for name in joints:
        diffs, shifts = {}, {}
        for s in ("pre_pick", "failure", "regrasp", "post_pick"):
            ref_seg = COMPARE[s]
            ind = idx.get(("induced", s, name), [])
            nor = idx.get(("normal", ref_seg, name), [])
            im = np.array([float(r["mean_error_rad"]) for r in ind])
            nm = np.array([float(r["mean_error_rad"]) for r in nor])
            io = np.array([float(r["frac_outside_normal"]) for r in ind])
            no = np.array([float(r["frac_outside_normal"]) for r in nor])
            spread = robust_spread(nm)
            d = float(np.nanmean(im) - np.nanmean(nm))
            diffs[s], shifts[s] = d, d / spread
            summary.append(
                {
                    "joint": name,
                    "hand_joint": name in hands,
                    "segment": s,
                    "normal_segment": ref_seg,
                    "induced_n": len(im),
                    "induced_mean_rad": f"{np.nanmean(im):.4f}",
                    "induced_min_rad": f"{np.nanmin(im):.4f}",
                    "induced_max_rad": f"{np.nanmax(im):.4f}",
                    "induced_frac_outside": f"{np.nanmean(io):.3f}",
                    "normal_n": len(nm),
                    "normal_mean_rad": f"{np.nanmean(nm):.4f}",
                    "normal_min_rad": f"{np.nanmin(nm):.4f}",
                    "normal_max_rad": f"{np.nanmax(nm):.4f}",
                    "normal_frac_outside": f"{np.nanmean(no):.3f}",
                    "normal_episode_spread_rad": f"{spread:.4f}",
                    "difference_rad": f"{d:.4f}",
                    "shift": f"{shifts[s]:.2f}",
                    "shifted": abs(shifts[s]) >= SHIFT_K,
                }
            )
        cls = classify(shifts)
        ranked.append(
            {
                "joint": name,
                "hand_joint": name in hands,
                "mean_abs_difference_rad": f"{np.mean([abs(x) for x in diffs.values()]):.4f}",
                **{f"difference_{s}": f"{d:.4f}" for s, d in diffs.items()},
                **{f"shift_{s}": f"{x:.2f}" for s, x in shifts.items()},
                "class": cls,
                "class_ko": CLASS_KO[cls],
            }
        )
    ranked.sort(key=lambda r: -float(r["mean_abs_difference_rad"]))

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-a04-joint-offset-check-{uuid4().hex[:8]}"
    out = root / "A04" / run_id
    out.mkdir(parents=True, exist_ok=False)
    _write(out / "per_episode.csv", per_ep)
    _write(out / "summary.csv", summary)
    _write(out / "joints_ranked.csv", ranked)
    ra = next(r for r in ranked if r["joint"] == "right_ankle_roll_joint")
    facts = {
        "induced_episodes": induced,
        "normal_episodes": len(normal_eps),
        "classes": {c: [r["joint"] for r in ranked if r["class"] == c] for c in CLASS_KO},
        "right_ankle_roll": ra,
    }
    (out / "summary.json").write_text(
        json.dumps(facts, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    generated = [
        {"path": p.name, "sha256": fr.sha256(p)}
        for p in (
            out / "per_episode.csv",
            out / "summary.csv",
            out / "joints_ranked.csv",
            out / "summary.json",
        )
    ]
    script = Path(__file__)
    rec = {
        "schema_version": "0.1.0",
        "analysis_id": "A04",
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": fr.git("rev-parse", "--verify", "HEAD"),
        "data_category": "REAL_G1_FAILURE",
        "inputs": [
            {
                "source": f"outputs/{SOURCES['p1_order']}/windows.csv",
                "version": "p1_order_windows",
                "sha256": fr.sha256(p1_path),
            },
            {
                "source": f"outputs/{SOURCES['success_graphs']}/windows.csv",
                "version": "success_graphs_windows",
                "sha256": fr.sha256(sg_path),
            },
        ]
        + [
            {"source": v["path"], "version": k, "sha256": v["sha256"]}
            for k, v in inputs_pinned.items()
        ],
        "config": {
            "path": "src/g1_failure/graph/joint_offset_check.py (rules fixed in the module docstring)",
            "sha256": fr.sha256(script),
        },
        "command": [sys.executable, "-m", "g1_failure.graph.joint_offset_check", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": fr.sha256(lockfile)},
        },
        "results": {
            "status": "PASS" if all(ok for _, ok, _ in tests) else "FAIL",
            "summary": "EXPLORATORY, descriptive: tracking-error offsets of the induced session vs 64 normal episodes by segment. "
            f"SESSION_WIDE {len(facts['classes']['SESSION_WIDE'])}, FAILURE_ONLY {len(facts['classes']['FAILURE_ONLY'])} of {len(joints)} joints. No p-values.",
        },
        "generated_files": generated,
        "tests": [
            {"name": n, "status": "PASS" if ok else "FAIL", "evidence": e} for n, ok, e in tests
        ],
        "limitations": [
            "공통 그래프 프로필 합의 전의 기술 통계다. p값과 새 검정은 없다.",
            "구간마다 stream_mode가 다르다(pick 전 2, pick 중 1, pick 후 주로 3). 같은 구간끼리만 비교한다.",
            "실패·재파지 창은 정상 파지 창(창 B)과 비교한다. 재파지 창은 pick 단계 뒤쪽이라 시점이 다르다.",
            "정상 범위는 정상 64개 프레임을 모은 값이다. 시간 정렬 띠(envelope v4)와 다르다.",
            "손 관절 14개는 손 열림·닫힘 상태가 구간마다 달라 구간 사이 비교가 어렵다.",
            "어긋남의 원인(보정, 하드웨어, 조작 방식)은 이 자료로 정할 수 없다. 원인은 미확정이다.",
        ],
        "next_stage_ready": False,
    }
    validate("run", rec)
    (out / "run.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return out


def main(argv):
    root = Path("~/humanoid/outputs").expanduser()
    if "--outputs" in argv:
        root = Path(argv[argv.index("--outputs") + 1]).expanduser()
    out = run(root, argv, WT / "uv.lock")
    print(out)
    rec = json.loads((out / "run.json").read_text(encoding="utf-8"))
    for t in rec["tests"]:
        print(t["status"], t["name"], "|", t["evidence"])
    return 0 if rec["results"]["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
