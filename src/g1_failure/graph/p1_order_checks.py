"""A04 exploratory: descriptive checks around P1 (before profile agreement). No p-values.

(D) natural failure windows: mean similarity to the induced failure, first-regrasp and normal
windows. (A) first vs second failed attempt within the same episode.

Windows follow the window-B rule of the pinned base config. Induced failure and regrasp
anchors come from the pinned failure-apply v2 segments table (no judging sheet is read);
normal and natural anchors come from the hand-closure signal.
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
from g1_failure.graph import window_similarity as ws
from g1_failure.phase import align as al
from g1_failure.reference import data
from g1_failure.reference import split as sp
from g1_failure.validation import validate

TARGETS = ("failure_first", "regrasp_first", "normal")


# ---- pure helpers (tested on synthetic data) -------------------------------------------------
def closure_spans(hand_closed, frame, debounce_frames):
    """[(rise_frame, release_frame or None)] of the debounced closures."""
    closed = al.debounce(hand_closed, debounce_frames)
    return [
        (int(frame[s]), int(frame[e]) if e < len(frame) else None) for s, e in al.closures(closed)
    ]


def pick_closure(hand_closed, frame, pick_start, pick_end, debounce_frames, rule):
    """(anchor, release, n_inside) with the same selection as the window-B anchors."""
    spans = al.closures(al.debounce(hand_closed, debounce_frames))
    chosen, n_inside = al.select_closure(spans, frame, pick_start, pick_end, rule)
    if chosen is None:
        return None, None, 0
    release = int(frame[chosen[1]]) if chosen[1] < len(frame) else None
    return int(frame[chosen[0]]), release, n_inside


def release_after(spans, anchor):
    for a, r in spans:
        if a == anchor:
            return r
    raise ValueError(f"anchor {anchor} is not a debounced rising edge")


def group_means(row, labels):
    """{target group: mean similarity} of one similarity row, NaN-aware."""
    out = {}
    for g in TARGETS:
        v = row[np.array([lab == g for lab in labels])]
        v = v[np.isfinite(v)]
        out[g] = float(v.mean()) if len(v) else float("nan")
    return out


def closest(means):
    finite = {k: v for k, v in means.items() if np.isfinite(v)}
    return max(finite, key=finite.get) if finite else None


# ---- windows -----------------------------------------------------------------------------------
def _window(ep, anchor, release, closure_s, fps, cols):
    m = fr.closure_mask(ep, anchor, release, closure_s[0], closure_s[1], fps)
    f = ep.frame[m]
    start_s = (int(f[0]) - int(ep.frame[0])) / fps if len(f) else None
    return (ep.target - ep.position)[m][:, cols], int(m.sum()), start_s


def run(config_path, output_root, command, lockfile):
    if fr.git("status", "--porcelain"):
        raise RuntimeError("working tree has uncommitted changes; commit before the run")
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("p1-order-checks-config", cfg)
    base = json.loads(fr.pinned(cfg["base_configs"]["real"], "real base").read_text("utf-8"))
    validate("failure-relations-config", base)
    wsc = json.loads(
        fr.pinned(cfg["base_configs"]["window_similarity"], "window similarity").read_text("utf-8")
    )
    if wsc["base_configs"]["real"]["sha256"] != cfg["base_configs"]["real"]["sha256"]:
        raise ValueError("window-similarity config pins a different real base config")
    check_path = fr.pinned(cfg["window_check"], "null-check windows table")
    inputs_pinned = {k: v for k, v in base["inputs"].items() if k != "judgements"}
    paths = {k: fr.pinned(v, k) for k, v in inputs_pinned.items()}
    gc = fr.load_graph_core(base["graph_core"])
    frozen = json.loads(paths["frozen_config"].read_text(encoding="utf-8"))
    fa = json.loads(paths["failure_application_config"].read_text(encoding="utf-8"))
    fps = frozen["fps"]
    spec_b = frozen["criteria"][fa["roles"]["closure"]]
    debounce = spec_b["debounce_frames"]
    regions = {j: part for part, joints in frozen["parts"].items() for j in joints}
    joint_ids = tuple(j for j in frozen["joints"] if j in regions)
    cols = [frozen["joints"].index(j) for j in joint_ids]
    closure_s = base["windows"]["closure_s"]
    min_main = base["windows"]["min_frames"]
    method = base["correlation"]["method"]
    detrend = base["correlation"]["detrend_degree"]
    min_pairs = wsc["similarity"]["min_finite_pairs"]
    nat = cfg["natural"]
    ref_idx, cmp_idx = cfg["failure_attempt_index"]

    with paths["failure_application_segments"].open(encoding="utf-8") as handle:
        segs = [r for r in csv.DictReader(handle) if r["criterion"] == "B" and r["anchor_frame"]]
    fail_eps = sorted({int(r["episode"]) for r in segs})
    split = sp.load_split(paths["reference_split"])
    reference = sp.require_allowed(split["reference"], split, ["reference"])
    excluded = set(base["normal"]["exclude_episodes"])
    normal_eps = [e for e in reference if e not in excluded]
    natural_all = list(nat["episodes"]) + list(nat["separate_episodes"])
    if not set(natural_all) <= set(reference) or set(natural_all) & set(normal_eps):
        raise ValueError("natural episodes must be reference episodes excluded from normal")
    finputs = {k: fr.expand(v["path"]) for k, v in frozen["inputs"].items()}
    meta = data.read_meta(finputs["episodes_jsonl"])
    hand = fa["channel_exclusions"]["hand_command_elements"]
    eps = data.load_episodes(
        finputs["a02_parquet"],
        finputs["frame_channels"],
        meta,
        sorted(set(fail_eps) | set(normal_eps) | set(natural_all)),
        frozen["joints"],
        fps,
        (),
        hand,
    )

    wins = []  # dict(group, episode, attempt, n_frames, start_s, r, rule)

    def add(group, e, anchor, release, **extra):
        vals, n, start = _window(eps[e], anchor, release, closure_s, fps, cols)
        r = fr.correlate(gc, vals, method, detrend, str(e), group).r if n >= 10 else None
        wins.append(
            {
                "group": group,
                "episode": e,
                "n_frames": n,
                "start_s": start,
                "r": r,
                "anchor_s": (anchor - int(eps[e].frame[0])) / fps,
                **extra,
            }
        )

    for e in fail_eps:
        spans = closure_spans(eps[e].hand_closed, eps[e].frame, debounce)
        rows_e = [r for r in segs if int(r["episode"]) == e]
        for idx in (ref_idx, cmp_idx):
            cand = [
                r
                for r in rows_e
                if r["kind"] == "failure_attempt"
                and r["attempt"]
                and int(float(r["attempt"])) == idx
            ]
            if cand:
                a = int(float(cand[0]["anchor_frame"]))
                add(f"attempt{idx}", e, a, release_after(spans, a), attempt=idx)
        rg = [r for r in rows_e if r["kind"] == "regrasp"]
        if rg:
            a = min(int(float(r["anchor_frame"])) for r in rg)
            add("regrasp_first", e, a, release_after(spans, a))
    for e in normal_eps:
        ep = eps[e]
        a, rel, _ = pick_closure(
            ep.hand_closed, ep.frame, ep.pick_start, ep.pick_end, debounce, spec_b["edge_rule"]
        )
        if a is not None:
            add("normal", e, a, rel)
    for e in natural_all:
        ep = eps[e]
        a, rel, n_in = pick_closure(
            ep.hand_closed, ep.frame, ep.pick_start, ep.pick_end, debounce, nat["anchor_rule"]
        )
        group = "natural_separate" if e in nat["separate_episodes"] else "natural"
        rule = (
            "judging_record_span_contains_first_closure"
            if e in nat["judging_record_spans"]
            else f"{nat['anchor_rule']}_closure_in_pick"
        )
        if a is not None:
            add(group, e, a, rel, rule=rule, closures_in_pick=n_in)
    for w in wins:
        if w["group"] == f"attempt{ref_idx}":
            w["role"] = "failure_first"

    # check: rebuilt window lengths equal the null-check run
    with check_path.open(encoding="utf-8") as handle:
        ref_frames = {
            (r["group"], int(r["episode"])): int(r["n_frames"]) for r in csv.DictReader(handle)
        }

    def role(w):
        return w.get("role", w["group"])

    rebuilt = {
        (role(w), w["episode"]): w["n_frames"]
        for w in wins
        if role(w) in TARGETS and w["n_frames"] >= min_main
    }
    frames_match = rebuilt == ref_frames

    def similarity_table(min_nat, min_att):
        pool = [w for w in wins if role(w) in TARGETS and w["n_frames"] >= min_main]
        probes = [
            w
            for w in wins
            if (w["group"].startswith("natural") and w["n_frames"] >= min_nat)
            or (w["group"] == f"attempt{cmp_idx}" and w["n_frames"] >= min_att)
        ]
        allw = pool + probes
        s = ws.similarity_matrix(ws.z_vectors([w["r"] for w in allw]), min_pairs)
        labels = [role(w) for w in pool]
        return pool, probes, s, labels

    natural_rows, attempt_rows = [], []
    for variant, (min_nat, min_att) in (
        ("main", (nat["min_frames"], cfg["attempt_min_frames"])),
        ("sensitivity", (nat["min_frames_sensitivity"], cfg["attempt_min_frames_sensitivity"])),
    ):
        pool, probes, s, labels = similarity_table(min_nat, min_att)
        npool = len(pool)
        for k, w in enumerate(probes):
            row = s[npool + k, :npool]
            if w["group"].startswith("natural"):
                means = group_means(row, labels)
                natural_rows.append(
                    {
                        "variant": variant,
                        "episode": w["episode"],
                        "group": w["group"],
                        "rule": w["rule"],
                        "closures_in_pick": w["closures_in_pick"],
                        "anchor_s": round(w["anchor_s"], 2),
                        "start_s": round(w["start_s"], 2),
                        "n_frames": w["n_frames"],
                        **{f"mean_sim_{g}": round(v, 4) for g, v in means.items()},
                        "closest": closest(means),
                    }
                )
                continue
            e = w["episode"]
            same = {role(p): j for j, p in enumerate(pool) if p["episode"] == e}
            if "failure_first" not in same or "regrasp_first" not in same:
                continue
            other = np.array([p["episode"] != e for p in pool])
            means = group_means(np.where(other, row, np.nan), labels)
            f1, rg = pool[same["failure_first"]], pool[same["regrasp_first"]]
            attempt_rows.append(
                {
                    "variant": variant,
                    "episode": e,
                    "n_frames_attempt1": f1["n_frames"],
                    "n_frames_attempt2": w["n_frames"],
                    "n_frames_regrasp": rg["n_frames"],
                    "start_s_attempt1": round(f1["start_s"], 2),
                    "start_s_attempt2": round(w["start_s"], 2),
                    "start_s_regrasp": round(rg["start_s"], 2),
                    "sim_attempt2_attempt1": round(float(row[same["failure_first"]]), 4),
                    "sim_attempt2_regrasp": round(float(row[same["regrasp_first"]]), 4),
                    "closer_same_episode": "attempt1"
                    if row[same["failure_first"]] > row[same["regrasp_first"]]
                    else "regrasp",
                    "mean_sim_other_failure_first": round(means["failure_first"], 4),
                    "mean_sim_other_regrasp_first": round(means["regrasp_first"], 4),
                }
            )

    def count_closer(variant):
        rows = [r for r in natural_rows if r["variant"] == variant and r["group"] == "natural"]
        return {
            "closer_to_failure_first": sum(r["closest"] == "failure_first" for r in rows),
            "n_windows": len(rows),
            "n_episodes_fixed": len(nat["episodes"]),
        }

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{cfg['run_label']}-real-{uuid4().hex[:8]}"
    out = Path(output_root) / cfg["analysis_id"] / run_id
    out.mkdir(parents=True)
    fr.write_csv(out / "natural_windows.csv", natural_rows)
    fr.write_csv(out / "attempt2.csv", attempt_rows)
    fr.write_csv(
        out / "windows.csv",
        [
            {k: w.get(k) for k in ("group", "episode", "n_frames", "start_s", "anchor_s")}
            | {"role": role(w)}
            for w in wins
        ],
    )
    summary = {
        "status": cfg["status"],
        "pool_windows": {
            g: sum(1 for w in wins if role(w) == g and w["n_frames"] >= min_main) for g in TARGETS
        },
        "window_frames_equal_null_check_run": frames_match,
        "natural": {v: count_closer(v) for v in ("main", "sensitivity")},
        "attempt2_episodes": {
            v: len([r for r in attempt_rows if r["variant"] == v]) for v in ("main", "sensitivity")
        },
        "p_values": "none (descriptive only)",
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    tests = [
        (
            "rebuilt induced, regrasp and normal window lengths equal the null-check run",
            frames_match,
            f"{len(rebuilt)} windows rebuilt, {len(ref_frames)} in the run table",
        ),
        (
            "natural windows found for the fixed episodes",
            all(any(w["episode"] == e for w in wins) for e in natural_all),
            f"{sum(1 for w in wins if w['group'].startswith('natural'))} of {len(natural_all)}",
        ),
    ]
    generated = [
        {"path": str(f), "sha256": fr.sha256(f)} for f in sorted(out.rglob("*")) if f.is_file()
    ]
    nat_main = summary["natural"]["main"]
    rec = {
        "schema_version": "0.1.0",
        "analysis_id": cfg["analysis_id"],
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": fr.git("rev-parse", "--verify", "HEAD"),
        "data_category": "REAL_G1_FAILURE",
        "inputs": [
            {"source": v["path"], "version": k, "sha256": v["sha256"]}
            for k, v in cfg["base_configs"].items()
        ]
        + [
            {
                "source": cfg["window_check"]["path"],
                "version": "null_check_windows",
                "sha256": cfg["window_check"]["sha256"],
            }
        ]
        + [
            {"source": v["path"], "version": k, "sha256": v["sha256"]}
            for k, v in inputs_pinned.items()
        ],
        "config": {"path": str(config_path), "sha256": fr.sha256(config_path)},
        "command": [sys.executable, "-m", "g1_failure", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": fr.sha256(lockfile)},
        },
        "results": {
            "status": "PASS" if all(ok for _, ok, _ in tests) else "FAIL",
            "summary": "EXPLORATORY (before profile agreement), descriptive P1 checks: natural "
            f"windows closer to induced failure {nat_main['closer_to_failure_first']}"
            f"/{nat_main['n_windows']} (main); attempt-2 episodes "
            f"{summary['attempt2_episodes']['main']} (main). No p-values.",
        },
        "generated_files": generated,
        "tests": [
            {"name": n, "status": "PASS" if ok else "FAIL", "evidence": e} for n, ok, e in tests
        ],
        "limitations": cfg["limitations"],
        "next_stage_ready": False,
    }
    validate("run", rec)
    (out / "run.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return out
