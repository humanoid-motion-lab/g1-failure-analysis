"""A07 stage 2: joint-velocity coordination of induced failure, first regrasp and normal windows.

Measured joint VELOCITY of the 29 body joints (gradient of observation.state over the whole
episode, as in stage 1), not the A04 tracking deviation. Windows follow the A04 interaction
analysis: criterion-B closure windows of the first failed attempt, of the first regrasp (anchors
from the pinned failure-application segments table, a run output) and of each normal-64
episode, cut to their first window_frames frames because the stage-1b score D depends on the
window length. On the stage-1b related pairs of one phase: D (RMS of window z - normal mean z),
A (share of pairs with the normal sign) and the Fisher z of each pair.

Comparisons fixed in configs/a07_motion_coordination_stage2.json: primary induced failure vs
time-matched normal, session contrast first regrasp vs all normal, auxiliary failure vs regrasp
of the same episode (descriptive). Label permutation / paired sign flip, Holm per family and
comparison, effect-size floors, sensitivity sign checks, joint reading and the D rule.

Pure functions at the top are tested on SYNTHETIC_FIXTURE data.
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
from g1_failure.graph import motion_coordination as mc
from g1_failure.graph import p1_order_checks as po
from g1_failure.graph import success_graphs as sg
from g1_failure.graph import urdf_coordination as uc
from g1_failure.reference import data
from g1_failure.reference import split as sp
from g1_failure.validation import validate

DIFF, UNSTABLE, NONE, NOT_RUN = (
    "difference (tentative)",
    "difference unstable",
    "no difference confirmed",
    "primary not run (descriptive only)",
)
VERDICT_KO = {
    DIFF: "차이 있음(잠정)",
    UNSTABLE: "차이 불안정",
    NONE: "차이 확인 안 됨",
    NOT_RUN: "주 분석 안 함(기술 통계만)",
}
FAILURE_RELATED = "failure-related difference candidate"
SESSION_MIXED = "not separable from the session / posture difference"
READING_KO = {
    FAILURE_RELATED: "실패 관련 차이 후보",
    SESSION_MIXED: "세션·자세 차이와 구분되지 않음",
}
SUCCESS_CANDIDATE = "SUCCESS_REWARD_CANDIDATE"
STYLE_ONLY = "STYLE_REWARD_ONLY"


# ---- pure functions --------------------------------------------------------------------------
def in_range(value, lo, hi):
    return value is not None and lo <= value <= hi


def label_permutation(a, b, n_perm, rng):
    """(mean(a) - mean(b), two-sided permutation p with the +1 correction)."""
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)], float)
    b = np.asarray([x for x in b if x is not None and np.isfinite(x)], float)
    if len(a) < 2 or len(b) < 2:
        return None, None
    obs = a.mean() - b.mean()
    pool = np.concatenate([a, b])
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        hits += abs(pool[: len(a)].mean() - pool[len(a) :].mean()) >= abs(obs) - 1e-12
    return float(obs), (hits + 1) / (n_perm + 1)


def sign_flip(d, n_perm, rng):
    """(mean of the paired differences d, two-sided sign-flip p with the +1 correction)."""
    d = np.asarray([x for x in d if x is not None and np.isfinite(x)], float)
    if len(d) < 2:
        return None, None
    obs = d.mean()
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    hits = int(np.sum(np.abs((signs * d).mean(axis=1)) >= abs(obs) - 1e-12))
    return float(obs), (hits + 1) / (n_perm + 1)


def mean_diff(a, b):
    a = [x for x in a if x is not None and np.isfinite(x)]
    b = [x for x in b if x is not None and np.isfinite(x)]
    if not a or not b:
        return None
    return float(np.mean(a) - np.mean(b))


def metric_verdict(p_holm, diff, floor, check_diffs, alpha):
    """Per-metric verdict: Holm p, size floor and the sign of every sensitivity difference."""
    if p_holm is None or diff is None or p_holm >= alpha:
        return NONE
    kept = all(c is not None and np.sign(c) == np.sign(diff) for c in check_diffs)
    return DIFF if abs(diff) >= floor and kept else UNSTABLE


def joint_reading(primary, primary_diff, session, session_diff):
    if primary != DIFF:
        return primary
    if session == NONE:
        return FAILURE_RELATED
    if session_diff is not None and np.sign(session_diff) != np.sign(primary_diff):
        return FAILURE_RELATED
    if session in (DIFF, UNSTABLE):
        return SESSION_MIXED
    return primary


def d_rule(reading, diff):
    """SUCCESS-REWARD candidate only for a failure-related difference with failure D higher."""
    if reading == FAILURE_RELATED and diff is not None and diff > 0:
        return SUCCESS_CANDIDATE
    return STYLE_ONLY


def first_frames(mask, n):
    """Mask of the first n True entries of mask (all of them when n is None); None if fewer."""
    idx = np.flatnonzero(mask)
    if n is None:
        return mask
    if len(idx) < n:
        return None
    out = np.zeros_like(mask)
    out[idx[:n]] = True
    return out


def exceed_share(values, threshold):
    v = [x for x in values if x is not None]
    return None if not v or threshold is None else float(np.mean(np.asarray(v) > threshold))


def loo_false_alarm(values, q):
    """Share of normal values above the q quantile of the other normal values."""
    v = np.asarray([x for x in values if x is not None], float)
    if len(v) < 3:
        return None
    return float(np.mean([v[i] > np.quantile(np.delete(v, i), q) for i in range(len(v))]))


# ---- run -------------------------------------------------------------------------------------
def _csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _r(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def run(config_path, stage1_run, stage1b_run, output_root, command, lockfile):
    from g1_failure.graph.readable_figures import joint_ko

    if fr.git("status", "--porcelain"):
        raise RuntimeError("working tree has uncommitted changes; commit before the run")
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("motion-coordination-stage2-config", cfg)
    cfg1 = json.loads(fr.pinned(cfg["stage1_config"], "stage-1 config").read_text("utf-8"))
    cfg1b = json.loads(fr.pinned(cfg["stage1b_config"], "stage-1b config").read_text("utf-8"))
    icfg = json.loads(fr.pinned(cfg["interaction_config"], "interaction config").read_text("utf-8"))
    if cfg1b["stage1_config"]["sha256"] != cfg["stage1_config"]["sha256"]:
        raise ValueError("stage-1b config pins another stage-1 config")
    if icfg["base_configs"]["real"]["sha256"] != cfg1["base_configs"]["real"]["sha256"]:
        raise ValueError("interaction and stage-1 configs use different base configs")
    stage1_run, stage1b_run = Path(stage1_run), Path(stage1b_run)
    rec1 = json.loads((stage1_run / "run.json").read_text(encoding="utf-8"))
    rec1b = json.loads((stage1b_run / "run.json").read_text(encoding="utf-8"))
    for rec, pin, name in (
        (rec1, cfg["stage1_config"], "stage-1"),
        (rec1b, cfg["stage1b_config"], "stage-1b"),
    ):
        if rec["config"]["sha256"] != pin["sha256"] or rec["results"]["status"] != "PASS":
            raise ValueError(f"{name} run used another config or did not pass")
    if not any(stage1_run.name in i["version"] for i in rec1b["inputs"]):
        raise ValueError("stage-1b run was made from another stage-1 run")

    base = json.loads(fr.pinned(icfg["base_configs"]["real"], "real base").read_text("utf-8"))
    paths = {k: fr.pinned(v, k) for k, v in base["inputs"].items() if k != "judgements"}
    check_path = fr.pinned(icfg["window_check"], "null-check windows table")
    gc = fr.load_graph_core(base["graph_core"])
    frozen = json.loads(paths["frozen_config"].read_text(encoding="utf-8"))
    fa = json.loads(paths["failure_application_config"].read_text(encoding="utf-8"))
    fps = frozen["fps"]
    spec_b = frozen["criteria"][fa["roles"]["closure"]]
    debounce = spec_b["debounce_frames"]
    regions = {j: part for part, joints in frozen["parts"].items() for j in joints}
    joints = [j for j in frozen["joints"] if j in regions]
    cols = [frozen["joints"].index(j) for j in joints]
    w_cfg, c_cfg = base["windows"], base["correlation"]
    st, mt, sens, eff = cfg["statistics"], cfg["match"], cfg["sensitivities"], cfg["effect_min"]
    alpha, q = st["alpha"], st["threshold_quantile"]
    floor_std = cfg1["signal"]["static_std_floor_rad_s"]

    split = sp.load_split(paths["reference_split"])
    reference = sp.require_allowed(split["reference"], split, ["reference"])
    cohort = sg.cohort_episodes(reference, cfg1["cohort"]["exclude_episodes"])

    with paths["failure_application_segments"].open(encoding="utf-8") as handle:
        segs = [r for r in csv.DictReader(handle) if r["criterion"] == "B" and r["anchor_frame"]]
    first_rows, regrasp_anchor = {}, {}
    for r in segs:
        if r["kind"] == "failure_attempt" and r["attempt"] and int(float(r["attempt"])) == 1:
            first_rows[int(r["episode"])] = r
        if r["kind"] == "regrasp":
            e, a = int(r["episode"]), int(float(r["anchor_frame"]))
            regrasp_anchor[e] = min(a, regrasp_anchor.get(e, a))
    finputs = {k: fr.expand(v["path"]) for k, v in frozen["inputs"].items()}
    meta = data.read_meta(finputs["episodes_jsonl"])
    eps = data.load_episodes(
        finputs["a02_parquet"],
        finputs["frame_channels"],
        meta,
        sorted(set(first_rows) | set(regrasp_anchor) | set(cohort)),
        frozen["joints"],
        fps,
        (),
        fa["channel_exclusions"]["hand_command_elements"],
    )
    anchors = {}
    for e, r in first_rows.items():
        a = int(float(r["anchor_frame"]))
        spans = po.closure_spans(eps[e].hand_closed, eps[e].frame, debounce)
        anchors[("failure", e)] = (a, po.release_after(spans, a))
    for e, a in regrasp_anchor.items():
        spans = po.closure_spans(eps[e].hand_closed, eps[e].frame, debounce)
        anchors[("regrasp", e)] = (a, po.release_after(spans, a))
    for e in cohort:
        cr = fr.closure_release(eps[e], spec_b)
        if cr is not None:
            anchors[("normal", e)] = cr
    vel = {
        e: mc.joint_velocity(eps[e].position[:, cols], eps[e].frame, fps)
        for e in {e for _, e in anchors}
    }

    # related pairs of the chosen phase, rebuilt from the stage-1 stable pairs and the URDF
    phase = cfg["phase_for_pairs"]
    tau = cfg1["triangles"]["tau_primary"]
    info = uc.parse_urdf(fr.pinned(cfg1b["urdf"], "URDF").read_text(encoding="utf-8"))
    dist = uc.chain_distance(info, joints)
    with open(stage1_run / "stable_pairs.csv", encoding="utf-8") as handle:
        stable = [
            (joints.index(r["joint_a"]), joints.index(r["joint_b"]))
            for r in csv.DictReader(handle)
            if r.get("phase") == phase and float(r["tau"]) == tau
        ]
    pairs = [
        (i, j)
        for i, j in stable
        if dist[i, j] <= cfg1b["structure"]["related_max_distance"]
        and regions[joints[i]] == regions[joints[j]]
    ]
    with open(stage1b_run / "fidelity_thresholds.csv", encoding="utf-8") as handle:
        thr1b = next(r for r in csv.DictReader(handle) if r["phase"] == phase)
    pair_names = [f"{joint_ko(joints[i])}–{joint_ko(joints[j])}" for i, j in pairs]
    pair_keys = [f"z:{joints[i]}|{joints[j]}" for i, j in pairs]
    saved = np.load(stage1_run / "group_r.npz")
    phase_sign = np.sign(saved[phase])

    def windows_for(frames, detrend):
        start_s, end_s = w_cfg["closure_s"]
        out = {}
        for (side, e), (a, rel) in anchors.items():
            ep = eps[e]
            m = fr.closure_mask(ep, a, rel, start_s, end_s, fps)
            if int(m.sum()) < w_cfg["min_frames"]:
                continue
            m = first_frames(m, frames)
            if m is None:
                continue
            v = vel[e][m]
            x = (
                gc["relations"]
                .preprocess_window(v, detrend_degree=detrend, smoothing_sigma_frames=None)
                .values.copy()
            )
            x[:, mc.static_columns(v, floor_std)] = np.nan
            z = mc.fisher_z(gc["relations"].pearson_matrix(x))
            first = int(ep.frame[m][0])
            out[(side, e)] = {"z": z, "n_frames": int(m.sum()), **sg.pick_columns(ep, first, fps)}
        return out

    def scores(win):
        nz = {e: w["z"] for (s, e), w in win.items() if s == "normal"}
        ref = np.nanmean(np.stack([nz[e] for e in sorted(nz)]), axis=0)
        sign = np.sign(ref)
        out = {}
        for e, (d, a) in uc.fidelity(nz, pairs, sign).items():
            out[("normal", e)] = {"D": d, "A": a}
        for side in ("failure", "regrasp"):
            zs = {e: w["z"] for (s, e), w in win.items() if s == side}
            for e, (d, a) in uc.fidelity(zs, pairs, sign, reference=ref).items():
                out[(side, e)] = {"D": d, "A": a}
        for k, w in win.items():
            for (i, j), key in zip(pairs, pair_keys, strict=True):
                out[k][key] = float(w["z"][i, j]) if np.isfinite(w["z"][i, j]) else None
            out[k] |= {
                "n_frames": w["n_frames"],
                "since": w["start_since_pick_s"],
                "rel": w["pick_rel_start"],
            }
        return out, ref

    excluded = set(cfg["failure_exclude_manner"])

    def groups(sc, rel_match=False, keep_excluded=False):
        fail = sorted(
            e
            for s, e in sc
            if s == "failure" and (keep_excluded or first_rows[e]["manner"] not in excluded)
        )
        reg = sorted(e for s, e in sc if s == "regrasp")
        norm = sorted(e for s, e in sc if s == "normal")
        lo, hi = mt["relative_range"] if rel_match else mt["seconds_range"]
        key = "rel" if rel_match else "since"
        matched = [e for e in norm if in_range(sc[("normal", e)][key], lo, hi)]
        return fail, reg, norm, matched

    detrend0 = c_cfg["detrend_degree"]
    base_win = windows_for(cfg["window_frames"], detrend0)
    sc, ref = scores(base_win)
    fail, reg, norm, matched = groups(sc)
    metrics = [("D", "family1", eff["D"]), ("A", "family1", eff["A"])] + [
        (k, "family2", eff["pair_z"]) for k in pair_keys
    ]

    def vals(s, side, e_list, m):
        return [s[(side, e)][m] for e in e_list]

    variants = {}
    if sens["full_length_windows"]:
        variants["full_length"] = (None, detrend0)
    variants[f"frames_{sens['window_frames_alt']}"] = (sens["window_frames_alt"], detrend0)
    for d in sens["detrend"]:
        variants[f"detrend_{d}"] = (cfg["window_frames"], d)
    sens_scores = {}
    for name, (frames, d) in variants.items():
        s, _ = scores(windows_for(frames, d))
        sens_scores[name] = (s, groups(s))
    if sens["relative_match"]:
        sens_scores["relative_match"] = (sc, groups(sc, rel_match=True))
    if sens["include_excluded_manner"]:
        sens_scores["with_excluded_manner"] = (sc, groups(sc, keep_excluded=True))

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{cfg['run_label']}-{uuid4().hex[:8]}"
    out = Path(output_root) / cfg["analysis_id"] / run_id
    (out / "figures").mkdir(parents=True)

    # checks against the A04 null-check windows (same masks, full length) and stage 1b
    full = windows_for(None, detrend0)
    with check_path.open(encoding="utf-8") as handle:
        ref_rows = list(csv.DictReader(handle))
    tests = []
    for side, grp in (
        ("failure", "failure_first"),
        ("regrasp", "regrasp_first"),
        ("normal", "normal"),
    ):
        want = {int(r["episode"]): int(r["n_frames"]) for r in ref_rows if r["group"] == grp}
        got = {e: w["n_frames"] for (s, e), w in full.items() if s == side}
        tests.append(
            (
                f"{side} full-length windows equal the A04 null-check windows",
                got == want,
                f"{len(got)} windows, frames equal {got == want}",
            )
        )
    tests.append(
        (
            f"related pairs of {phase} equal the stage-1b run",
            len(pairs) == int(thr1b["n_related_pairs"]),
            f"{len(pairs)} pairs rebuilt, stage 1b {thr1b['n_related_pairs']}",
        )
    )
    tests.append(
        (
            "every base window has window_frames frames",
            all(w["n_frames"] == cfg["window_frames"] for w in base_win.values()),
            f"{len(base_win)} windows of {cfg['window_frames']} frames",
        )
    )

    # comparisons
    rng = np.random.default_rng(st["seed"])
    comp_rows = []
    matched_ok = len(matched) >= mt["min_matched_normal"]
    for comp, a_side, a_eps, b_side, b_eps in (
        ("primary", "failure", fail, "normal", matched),
        ("session", "regrasp", reg, "normal", norm),
    ):
        rows = []
        for m, fam, floor in metrics:
            diff, p = label_permutation(
                vals(sc, a_side, a_eps, m), vals(sc, b_side, b_eps, m), st["permutations"], rng
            )
            checks = {}
            for name, (s, (f2, r2, n2, m2)) in sens_scores.items():
                if comp == "session" and name in ("relative_match", "with_excluded_manner"):
                    continue
                aa = f2 if comp == "primary" else r2
                bb = m2 if comp == "primary" else n2
                checks[name] = mean_diff(vals(s, a_side, aa, m), vals(s, b_side, bb, m))
            if sens["leave_one_failure_episode_out"]:
                for e in a_eps:
                    rest = [x for x in a_eps if x != e]
                    checks[f"without_{e}"] = mean_diff(
                        vals(sc, a_side, rest, m), vals(sc, b_side, b_eps, m)
                    )
            rows.append(
                {
                    "comparison": comp,
                    "metric": m,
                    "family": fam,
                    "name": "D"
                    if m == "D"
                    else ("A" if m == "A" else pair_names[pair_keys.index(m)]),
                    "n_a": len([x for x in vals(sc, a_side, a_eps, m) if x is not None]),
                    "n_b": len([x for x in vals(sc, b_side, b_eps, m) if x is not None]),
                    "mean_a": _r(
                        np.nanmean([x for x in vals(sc, a_side, a_eps, m) if x is not None])
                    ),
                    "mean_b": _r(
                        np.nanmean([x for x in vals(sc, b_side, b_eps, m) if x is not None])
                    ),
                    "diff": diff,
                    "p": p,
                    "effect_min": floor,
                    "checks": checks,
                }
            )
        for fam in ("family1", "family2"):
            sub = [r for r in rows if r["family"] == fam and r["p"] is not None]
            for r, ph in zip(sub, uc.holm([r["p"] for r in sub]), strict=True):
                r["p_holm"] = ph
        for r in rows:
            r.setdefault("p_holm", None)
            if comp == "primary" and not matched_ok:
                r["verdict"] = NOT_RUN
            else:
                r["verdict"] = metric_verdict(
                    r["p_holm"], r["diff"], r["effect_min"], list(r["checks"].values()), alpha
                )
            r["sign_checks_kept"] = sum(
                c is not None and r["diff"] is not None and np.sign(c) == np.sign(r["diff"])
                for c in r["checks"].values()
            )
            r["sign_checks_total"] = len(r["checks"])
            r["checks_failed"] = "|".join(
                k
                for k, c in r["checks"].items()
                if c is None or r["diff"] is None or np.sign(c) != np.sign(r["diff"])
            )
        comp_rows.extend(rows)

    # auxiliary: same-episode failure - regrasp, descriptive
    paired = sorted(set(fail) & set(reg))
    aux_rows = []
    for m, fam, _ in metrics:
        d = [
            sc[("failure", e)][m] - sc[("regrasp", e)][m]
            for e in paired
            if sc[("failure", e)][m] is not None and sc[("regrasp", e)][m] is not None
        ]
        mean, p = sign_flip(d, st["permutations"], rng)
        aux_rows.append(
            {
                "comparison": "auxiliary",
                "metric": m,
                "family": fam,
                "n_pairs": len(d),
                "mean_failure_minus_regrasp": _r(mean),
                "p_sign_flip_descriptive": _r(p),
                "note": "기술 결과만(순서·시각 교란, A04 9-4)",
            }
        )

    reading_rows = []
    for m, fam, _ in metrics:
        pr = next(r for r in comp_rows if r["comparison"] == "primary" and r["metric"] == m)
        se = next(r for r in comp_rows if r["comparison"] == "session" and r["metric"] == m)
        jr = joint_reading(pr["verdict"], pr["diff"], se["verdict"], se["diff"])
        reading_rows.append(
            {
                "metric": m,
                "name": pr["name"],
                "family": fam,
                "primary_verdict": pr["verdict"],
                "primary_diff": _r(pr["diff"]),
                "session_verdict": se["verdict"],
                "session_diff": _r(se["diff"]),
                "joint_reading": jr,
                "joint_reading_ko": READING_KO.get(jr, VERDICT_KO.get(jr, jr)),
            }
        )
    d_read = next(r for r in reading_rows if r["metric"] == "D")
    decision = d_rule(d_read["joint_reading"], d_read["primary_diff"])

    # descriptive: normal q95 of D on these windows, exceedance, leave-one-out false alarm
    nd = [sc[("normal", e)]["D"] for e in norm]
    thr = float(np.quantile([x for x in nd if x is not None], q))
    describe = {
        "D_threshold_q95_normal64": _r(thr),
        "share_failure_above": _r(exceed_share([sc[("failure", e)]["D"] for e in fail], thr), 3),
        "share_regrasp_above": _r(exceed_share([sc[("regrasp", e)]["D"] for e in reg], thr), 3),
        "share_matched_normal_above": _r(
            exceed_share([sc[("normal", e)]["D"] for e in matched], thr), 3
        ),
        "normal_false_alarm_leave_one_out": _r(loo_false_alarm(nd, q), 3),
        "stage1b_threshold_for_reference": thr1b["D_threshold_q95"],
        "stage1b_window": "stage-1b thresholds are for the whole pick phase (median 7 s), "
        "not comparable",
    }
    sign_rows = [
        {
            "pair": pair_names[n],
            "stage1_phase_sign": int(phase_sign[i, j]),
            "closure_window_normal_sign": int(np.sign(ref[i, j]))
            if np.isfinite(ref[i, j])
            else None,
            "closure_window_normal_mean_z": _r(ref[i, j]),
        }
        for n, (i, j) in enumerate(pairs)
    ]

    win_rows = []
    for (side, e), s in sorted(sc.items()):
        win_rows.append(
            {
                "side": side,
                "episode": e,
                "manner": first_rows[e]["manner"] if side == "failure" else "",
                "in_primary": (side == "failure" and e in fail)
                or (side == "normal" and e in matched),
                "n_frames": s["n_frames"],
                "start_since_pick_s": s["since"],
                "pick_rel_start": s["rel"],
                "D": _r(s["D"]),
                "A": _r(s["A"], 3),
                **{k: _r(s[k]) for k in pair_keys},
            }
        )
    _csv(out / "windows.csv", win_rows)
    flat = [
        {k: (_r(v) if isinstance(v, float) else v) for k, v in r.items() if k != "checks"}
        | {"verdict_ko": VERDICT_KO[r["verdict"]]}
        | {f"check:{k}": _r(v) for k, v in r["checks"].items()}
        for r in comp_rows
    ]
    _csv(out / "comparisons.csv", flat)
    _csv(out / "auxiliary_failure_vs_regrasp.csv", aux_rows)
    _csv(out / "joint_reading.csv", reading_rows)
    _csv(out / "pair_signs.csv", sign_rows)

    written = []
    _figure(out / "figures", sc, fail, reg, norm, matched, thr, d_read, decision, written)
    summary = {
        "note": "EXPLORATORY_BEFORE_PROFILE_AGREEMENT. 실제 관절 속도의 상관(추종 오차 아님). "
        "원인은 미확정.",
        "phase_for_pairs": phase,
        "related_pairs": pair_names,
        "window_frames": cfg["window_frames"],
        "n": {
            "failure": len(fail),
            "failure_excluded_manner": sorted(
                e for s, e in sc if s == "failure" and first_rows[e]["manner"] in excluded
            ),
            "regrasp": len(reg),
            "normal": len(norm),
            "matched_normal": len(matched),
            "auxiliary_pairs": len(paired),
        },
        "joint_reading": reading_rows,
        "D_decision": decision,
        "D_decision_ko": "성공 보상(과제 보조) 후보"
        if decision == SUCCESS_CANDIDATE
        else "스타일 보상으로만 둠(실패 예방 근거 아님)",
        "describe": describe,
        "stage1_run": stage1_run.name,
        "stage1b_run": stage1b_run.name,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    generated = [
        {"path": str(f), "sha256": fr.sha256(f)} for f in sorted(out.rglob("*")) if f.is_file()
    ]
    rec = {
        "schema_version": "0.1.0",
        "analysis_id": cfg["analysis_id"],
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": fr.git("rev-parse", "--verify", "HEAD"),
        "data_category": "REAL_G1_FAILURE",
        "inputs": [
            {"source": cfg[k]["path"], "version": k, "sha256": cfg[k]["sha256"]}
            for k in ("stage1_config", "stage1b_config", "interaction_config")
        ]
        + [
            {
                "source": str(r / "run.json"),
                "version": f"{n} {r.name}",
                "sha256": fr.sha256(r / "run.json"),
            }
            for n, r in (("stage1_run", stage1_run), ("stage1b_run", stage1b_run))
        ]
        + [
            {"source": str(p_), "version": k_, "sha256": base["inputs"][k_]["sha256"]}
            for k_, p_ in paths.items()
        ]
        + [
            {
                "source": str(check_path),
                "version": "window_check",
                "sha256": icfg["window_check"]["sha256"],
            }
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
            "summary": f"EXPLORATORY, joint-velocity coordination failure/regrasp/normal: D "
            f"{d_read['joint_reading']} (primary {d_read['primary_verdict']}, session "
            f"{d_read['session_verdict']}), decision {decision}",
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


def _figure(out, sc, fail, reg, norm, matched, thr, d_read, decision, written):
    from g1_failure.graph import failure_relation_figures as base

    plt = base.plt
    base._font()
    fig, ax = plt.subplots(figsize=(12, 6.5))
    groups = [
        ("정상 64 전체", "normal", norm, "#7f8c8d"),
        ("정상(시각 맞춤)", "normal", matched, "#2c7fb8"),
        ("유도 실패 첫 시도", "failure", fail, "#c0392b"),
        ("첫 재파지", "regrasp", reg, "#e67e22"),
    ]
    rng = np.random.default_rng(0)
    for n, (_label, side, e_list, color) in enumerate(groups):
        v = [sc[(side, e)]["D"] for e in e_list if sc[(side, e)]["D"] is not None]
        ax.boxplot([v], positions=[n], widths=0.5, showfliers=False)
        ax.scatter(n + rng.uniform(-0.15, 0.15, len(v)), v, s=22, color=color, alpha=0.8, zorder=3)
        if v:
            ax.text(n, max(v) + 0.03, f"{len(v)}개", ha="center", fontsize=11)
    ax.axhline(thr, color="black", ls="--", lw=1)
    ax.text(3.45, thr, f"정상 95% 기준 {thr:.2f}", va="bottom", ha="right", fontsize=11)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=12)
    ax.set_ylabel("협응 이탈 D (RMS, 클수록 정상과 다름)", fontsize=12)
    verdict = READING_KO.get(d_read["joint_reading"], VERDICT_KO.get(d_read["joint_reading"]))
    ax.set_title(
        f"A07 2단계: 집기 관련 관절 쌍의 협응 이탈 D (손 닫힘 2초 창)\n판정: {verdict} → "
        + ("성공 보상 후보" if decision == SUCCESS_CANDIDATE else "스타일 보상으로만"),
        fontsize=13,
    )
    fig.text(
        0.5,
        -0.04,
        "실제 관절 속도의 상관, 추종 오차 아님. 모든 창 100프레임(2초)으로 길이 맞춤.\n"
        "탐색 결과(공통 프로필 합의 전). 유도 실패와 정상은 세션이 다름. 원인은 미확정",
        ha="center",
        va="top",
        fontsize=11,
        color="#333333",
    )
    path = out / "fig1_stage2_D.png"
    if path.exists():
        raise FileExistsError(path)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    written.append(path)
