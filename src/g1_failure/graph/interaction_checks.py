"""A04 exploratory interaction analysis M1 and M2 (11-2): timing-matched induced failure vs
normal success. The normal side is team member 2's success-graphs run folder (format-checked
first); the failure side uses the window rule of the null-check run.
"""

import csv
import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.graph import failure_relations as fr
from g1_failure.graph import graph_features as gf
from g1_failure.graph import p1_order_checks as po
from g1_failure.graph import success_graphs as sg
from g1_failure.graph import window_similarity as ws
from g1_failure.reference import data
from g1_failure.reference import split as sp
from g1_failure.validation import validate


class InputFormatError(ValueError):
    """The success-graphs run folder does not have the expected format."""


# ---- input check ---------------------------------------------------------------------------
def _header(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return next(csv.reader(handle), [])


def check_success_run(run_dir, spec, joint_ids, cohort):
    """List of format problems of a success-graphs run folder (empty when it is usable)."""
    run_dir = Path(run_dir)
    problems = []
    need = ["run.json", "summary.json", "windows.csv", "window_edges.csv", "window_features.csv"]
    missing = [n for n in need if not (run_dir / n).is_file()]
    if missing:
        return [f"missing files: {', '.join(missing)}"]
    rec = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if rec.get("analysis_id") != "A04":
        problems.append(f"run.json analysis_id is {rec.get('analysis_id')!r}, expected 'A04'")
    if (rec.get("results") or {}).get("status") != "PASS":
        problems.append("run.json results.status is not PASS")
    summ = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    for key, want in (
        ("normal_cohort", spec["normal_cohort"]),
        ("primary_window", spec["primary_window"]),
    ):
        if summ.get(key) != want:
            problems.append(f"summary.json {key} is {summ.get(key)!r}, expected {want!r}")
    head = _header(run_dir / "windows.csv")
    if head != spec["windows_columns"]:
        problems.append(
            f"windows.csv columns differ: got {len(head)} {head}, "
            f"expected {len(spec['windows_columns'])} {spec['windows_columns']}"
        )
    head_e = _header(run_dir / "window_edges.csv")
    if head_e != spec["edges_columns"]:
        problems.append(
            f"window_edges.csv columns differ: got {head_e}, expected {spec['edges_columns']}"
        )
    head_f = _header(run_dir / "window_features.csv")
    lack = [c for c in spec["features_required"] if c not in head_f]
    if lack:
        problems.append(f"window_features.csv lacks columns: {lack}")
    if problems:
        return problems
    wins = read_rows(run_dir / "windows.csv")
    eps = sorted(int(r["episode"]) for r in wins)
    if eps != sorted(cohort):
        problems.append(
            f"windows.csv episodes differ from the cohort: extra {sorted(set(eps) - set(cohort))}, "
            f"missing {sorted(set(cohort) - set(eps))}"
        )
    kept = {r["window_id"] for r in wins if r["kept"] == "True"}
    count, joints = {}, set()
    for r in read_rows(run_dir / "window_edges.csv"):
        count[r["window_id"]] = count.get(r["window_id"], 0) + 1
        joints.update((r["joint_a"], r["joint_b"]))
    n_pairs = len(joint_ids) * (len(joint_ids) - 1) // 2
    bad = sorted(w for w in kept if count.get(w, 0) != n_pairs)
    if bad:
        problems.append(
            f"windows without {n_pairs} edges: {bad[:5]}{' ...' if len(bad) > 5 else ''}"
        )
    if joints and joints != set(joint_ids):
        problems.append(
            f"window_edges.csv joints differ: extra {sorted(joints - set(joint_ids))}, "
            f"missing {sorted(set(joint_ids) - joints)}"
        )
    for r in wins:
        for k in ("start_since_pick_s", "pick_rel_start"):
            if r["kept"] == "True" and r[k] in ("", "None"):
                problems.append(f"{r['window_id']}: {k} is empty")
    return problems


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def r_from_edges(rows, joint_ids):
    """{window_id: 29 x 29 r} from window_edges rows (diagonal 1)."""
    idx = {j: k for k, j in enumerate(joint_ids)}
    out = {}
    for row in rows:
        m = out.setdefault(row["window_id"], np.eye(len(joint_ids)))
        a, b = idx[row["joint_a"]], idx[row["joint_b"]]
        m[a, b] = m[b, a] = float(row["r"])
    return out


# ---- features and tests (pure, tested on synthetic data) ------------------------------------
def region_cells(r, labels, order):
    """{cell:<a>|<b>: mean |r|} over the 15 cells of the fixed region matrix."""
    labels = np.asarray(labels)
    out = {}
    for i, a in enumerate(order):
        for b in order[i:]:
            ia, ib = np.flatnonzero(labels == a), np.flatnonzero(labels == b)
            if a == b:
                iu = np.triu_indices(len(ia), k=1)
                v = np.abs(r[np.ix_(ia, ia)][iu])
            else:
                v = np.abs(r[np.ix_(ia, ib)]).ravel()
            v = v[np.isfinite(v)]
            out[f"cell:{a}|{b}"] = float(v.mean()) if len(v) else float("nan")
    return out


def window_feature_values(r, labels, order, globals_, cells):
    w = gf.weights(r)
    out = {}
    if "mean_clustering" in globals_:
        out["mean_clustering"] = float(gf.clustering(w).mean())
    if "global_efficiency" in globals_:
        out["global_efficiency"] = gf.efficiency(gf.paths(w)[0])
    if "mean_abs_r" in globals_:
        iu = np.triu_indices(r.shape[0], k=1)
        v = np.abs(r[iu])
        out["mean_abs_r"] = float(v[np.isfinite(v)].mean())
    if cells:
        out |= region_cells(r, labels, order)
    return out


def _design(label, covars):
    return np.column_stack([np.ones(len(label)), label, *covars])


def label_coef(y, label, covars):
    x = _design(label, covars)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return float(beta[1])


def label_perm_test(y, label, covars, n_perm, seed):
    """(failure coefficient, two-sided permutation p) with the label permuted over windows."""
    y, label = np.asarray(y, float), np.asarray(label, float)
    obs = label_coef(y, label, covars)
    rng = np.random.default_rng(seed)
    perms = np.array([rng.permutation(label) for _ in range(n_perm)])
    stats = np.array([label_coef(y, p, covars) for p in perms])
    extreme = int(np.sum(np.abs(stats) >= abs(obs) * (1 - 1e-12)))
    return obs, (extreme + 1) / (n_perm + 1)


def welch_t(za, zb):
    """Per-column Welch t of two (windows x pairs) arrays."""
    ma, mb = np.nanmean(za, 0), np.nanmean(zb, 0)
    va, vb = np.nanvar(za, 0, ddof=1), np.nanvar(zb, 0, ddof=1)
    na, nb = np.sum(np.isfinite(za), 0), np.sum(np.isfinite(zb), 0)
    return (ma - mb) / np.sqrt(va / na + vb / nb)


def group_abs_r(z):
    return np.abs(np.tanh(np.nanmean(z, 0)))


def _spearman(a, b):
    return ws.spearman(a, b)


def mantel(a_vec, t_vec, n_nodes, n_perm, seed):
    """(Spearman, two-sided node-permutation p) between two upper-triangle vectors."""
    iu = np.triu_indices(n_nodes, k=1)
    tm = np.zeros((n_nodes, n_nodes))
    tm[iu] = t_vec
    tm = tm + tm.T
    obs = _spearman(a_vec, t_vec)
    rng = np.random.default_rng(seed)
    stats = np.empty(n_perm)
    for k in range(n_perm):
        p = rng.permutation(n_nodes)
        stats[k] = _spearman(a_vec, tm[np.ix_(p, p)][iu])
    extreme = int(np.sum(np.abs(stats) >= abs(obs) * (1 - 1e-12)))
    return obs, (extreme + 1) / (n_perm + 1)


def in_range(value, lo, hi):
    return value is not None and np.isfinite(value) and lo - 1e-9 <= value <= hi + 1e-9


def m1_verdict(p_holm, sign, sens_signs, matched_ok, alpha):
    if not matched_ok:
        return "주 분석 안 함(기술 통계만)"
    if not (np.isfinite(p_holm) and p_holm < alpha):
        return "차이 확인 안 됨"
    if all(np.sign(s) == np.sign(sign) for s in sens_signs):
        return "차이 있음(잠정)"
    return "차이 불안정"


M1_YES, M1_NO = "차이 있음(잠정)", "차이 확인 안 됨"
JOINT_SESSION = "세션·자세 차이와 구분되지 않음"
JOINT_FAILURE = "실패와 관련된 차이 후보(시점 맞춤 한계 있음)"


def combine_m1_m1c(m1_v, m1_coef, m1c_v, m1c_coef):
    """Pre-registered reading of M1 with the session control M1c (v2 config).

    M1 'difference (provisional)' with M1c 'difference (provisional)' of the same sign ->
    not separable from the session / posture difference; M1 difference with M1c 'not shown' ->
    failure-related candidate; anything else keeps the M1 verdict.
    """
    if m1_v == M1_YES and m1c_v == M1_YES and np.sign(m1_coef) == np.sign(m1c_coef):
        return JOINT_SESSION
    if m1_v == M1_YES and m1c_v == M1_NO:
        return JOINT_FAILURE
    return m1_v


def m2_verdict(p, rho, sens_rhos, matched_ok, alpha):
    if not matched_ok:
        return "주 분석 안 함(기술 통계만)"
    if not (np.isfinite(p) and p < alpha):
        return "관련 확인 안 됨"
    if all(np.sign(s) == np.sign(rho) for s in sens_rhos):
        return "관련 있음(잠정)"
    return "관련 불안정"


# ---- run -------------------------------------------------------------------------------------
def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(config_path, success_run, output_root, command, lockfile):
    if fr.git("status", "--porcelain"):
        raise RuntimeError("working tree has uncommitted changes; commit before the run")
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("interaction-config", cfg)
    base = json.loads(fr.pinned(cfg["base_configs"]["real"], "real base").read_text("utf-8"))
    validate("failure-relations-config", base)
    ftc = json.loads(fr.pinned(cfg["base_configs"]["failure_types"], "types").read_text("utf-8"))
    if ftc["base_configs"]["real"]["sha256"] != cfg["base_configs"]["real"]["sha256"]:
        raise ValueError("failure-type config pins a different real base config")
    check_path = fr.pinned(cfg["window_check"], "null-check windows table")
    inputs_pinned = {k: v for k, v in base["inputs"].items() if k != "judgements"}
    paths = {k: fr.pinned(v, k) for k, v in inputs_pinned.items()}
    gc = fr.load_graph_core(base["graph_core"])
    frozen = json.loads(paths["frozen_config"].read_text(encoding="utf-8"))
    fa = json.loads(paths["failure_application_config"].read_text(encoding="utf-8"))
    fps = frozen["fps"]
    spec_b = frozen["criteria"][fa["roles"]["closure"]]
    debounce = spec_b["debounce_frames"]
    order = list(frozen["parts"])
    regions = {j: part for part, joints in frozen["parts"].items() for j in joints}
    joint_ids = tuple(j for j in frozen["joints"] if j in regions)
    cols = [frozen["joints"].index(j) for j in joint_ids]
    labels = [regions[j] for j in joint_ids]
    w_cfg, c_cfg = base["windows"], base["correlation"]
    min_frames = w_cfg["min_frames"]
    st, mt, sens_cfg, sr = cfg["statistics"], cfg["match"], cfg["sensitivities"], cfg["success_run"]
    alpha = st["alpha"]

    split = sp.load_split(paths["reference_split"])
    reference = sp.require_allowed(split["reference"], split, ["reference"])
    excluded = set(base["normal"]["exclude_episodes"])
    cohort = [e for e in reference if e not in excluded]

    # 1. format check of the success-graphs run (stop with the list of differences)
    success_run = Path(success_run).expanduser()
    problems = check_success_run(success_run, sr, joint_ids, cohort)
    if problems:
        raise InputFormatError(
            "success-graphs run folder has a different format; not run:\n- " + "\n- ".join(problems)
        )
    succ_files = {
        n: success_run / n
        for n in ("run.json", "windows.csv", "window_edges.csv", "window_features.csv")
    }
    succ_win = {
        int(r["episode"]): r for r in read_rows(succ_files["windows.csv"]) if r["kept"] == "True"
    }
    succ_r = r_from_edges(read_rows(succ_files["window_edges.csv"]), joint_ids)
    succ_feat = {int(r["episode"]): r for r in read_rows(succ_files["window_features.csv"])}

    # 2. signals
    with paths["failure_application_segments"].open(encoding="utf-8") as handle:
        segs = [r for r in csv.DictReader(handle) if r["criterion"] == "B" and r["anchor_frame"]]
    first_rows, regrasp_anchor = {}, {}
    for r in segs:
        if r["kind"] == "failure_attempt" and r["attempt"] and int(float(r["attempt"])) == 1:
            first_rows[int(r["episode"])] = r
        if r["kind"] == "regrasp":
            e, a = int(r["episode"]), int(float(r["anchor_frame"]))
            regrasp_anchor[e] = min(a, regrasp_anchor.get(e, a))
    m1c_cfg = cfg.get("session_control")
    if not m1c_cfg:
        regrasp_anchor = {}
    type_of_manner = {m: g for g, ms in ftc["real_types"]["groups"].items() for m in ms}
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

    def windows_for(variant):
        start_s, end_s = w_cfg["closure_s"]
        start_s += variant.get("shift_s", 0.0)
        end_s += variant.get("shift_s", 0.0)
        if variant.get("truncate_s"):
            end_s = start_s + variant["truncate_s"]
        detrend = variant.get("detrend", c_cfg["detrend_degree"])
        out = {}
        for (side, e), (a, rel) in anchors.items():
            ep = eps[e]
            m = fr.closure_mask(ep, a, rel, start_s, end_s, fps)
            n = int(m.sum())
            if n < min_frames:
                continue
            vals = (ep.target - ep.position)[m][:, cols]
            wc = fr.correlate(gc, vals, c_cfg["method"], detrend, str(e), side)
            first = int(ep.frame[m][0])
            out[(side, e)] = {"r": wc.r, "n_frames": n, **sg.pick_columns(ep, first, fps)}
        return out

    primary = windows_for({})
    fail_eps = sorted(e for s, e in primary if s == "failure")
    reg_eps = sorted(e for s, e in primary if s == "regrasp")

    # 3. checks
    with check_path.open(encoding="utf-8") as handle:
        ref = {
            int(r["episode"]): int(r["n_frames"])
            for r in csv.DictReader(handle)
            if r["group"] == "failure_first"
        }
    fail_match = {e: primary[("failure", e)]["n_frames"] for e in fail_eps} == ref
    with check_path.open(encoding="utf-8") as handle:
        ref_reg = {
            int(r["episode"]): int(r["n_frames"])
            for r in csv.DictReader(handle)
            if r["group"] == "regrasp_first"
        }
    reg_match = {e: primary[("regrasp", e)]["n_frames"] for e in reg_eps} == ref_reg
    norm_eps = sorted(succ_win)
    diff_r = max(
        float(np.nanmax(np.abs(primary[("normal", e)]["r"] - succ_r[succ_win[e]["window_id"]])))
        for e in norm_eps
    )
    frames_same = all(
        primary[("normal", e)]["n_frames"] == int(succ_win[e]["n_frames"])
        and abs(
            primary[("normal", e)]["start_since_pick_s"] - float(succ_win[e]["start_since_pick_s"])
        )
        < 1e-6
        for e in norm_eps
    )
    normal_same = frames_same and diff_r <= sr["r_tolerance"]

    # 4. features: normal from team member 2's r, failure from the signals
    gl, cells = cfg["features"]["global"], cfg["features"]["region_cells"]

    def feats(r):
        return window_feature_values(r, labels, order, gl, cells)

    names = list(feats(np.eye(len(joint_ids))))
    succ_vals = {e: feats(succ_r[succ_win[e]["window_id"]]) for e in norm_eps}
    feat_diff = max(
        abs(succ_vals[e][k] - float(succ_feat[e][k]))
        for e in norm_eps
        for k in ("mean_clustering", "global_efficiency")
    )

    def table(win, normal_from_success=False):
        rows = {}
        for (side, e), w in win.items():
            if side == "normal" and normal_from_success:
                continue
            rows[(side, e)] = {
                **feats(w["r"]),
                "n_frames": w["n_frames"],
                "since": w["start_since_pick_s"],
                "rel": w["pick_rel_start"],
            }
        if normal_from_success:
            for e in norm_eps:
                s = succ_win[e]
                rows[("normal", e)] = {
                    **succ_vals[e],
                    "n_frames": int(s["n_frames"]),
                    "since": float(s["start_since_pick_s"]),
                    "rel": float(s["pick_rel_start"]),
                }
        return rows

    lo, hi = mt["seconds_range"]
    rlo, rhi = mt["relative_range"]
    prim_rows = table(primary, normal_from_success=True)
    matched = [e for e in norm_eps if in_range(prim_rows[("normal", e)]["since"], lo, hi)]
    rel_matched = [e for e in norm_eps if in_range(prim_rows[("normal", e)]["rel"], rlo, rhi)]
    matched_ok = len(matched) >= mt["min_matched_normal"]

    def z_vec(r):
        iu = np.triu_indices(len(joint_ids), k=1)
        return gf.fisher_z(r)[iu]

    def m1(rows, f_eps, n_eps, n_perm, seed, with_p=True, side="failure"):
        keys = [(side, e) for e in f_eps] + [("normal", e) for e in n_eps]
        label = np.array([1.0] * len(f_eps) + [0.0] * len(n_eps))
        cov = [
            np.array([rows[k]["n_frames"] for k in keys], float),
            np.array([rows[k]["since"] for k in keys], float),
        ]
        out = []
        for i, name in enumerate(names):
            y = np.array([rows[k][name] for k in keys], float)
            if with_p:
                b, p = label_perm_test(y, label, cov, n_perm, seed + i)
            else:
                b, p = label_coef(y, label, cov), float("nan")
            out.append(
                {
                    "feature": name,
                    "coef_failure": b,
                    "p": p,
                    "mean_failure": float(y[label == 1].mean()),
                    "mean_normal": float(y[label == 0].mean()),
                    "n_failure": len(f_eps),
                    "n_normal": len(n_eps),
                }
            )
        if with_p:
            for row, q in zip(out, ws.holm([r["p"] for r in out]), strict=True):
                row["p_holm"] = q
        return out

    def m2(zf, zn_t, zn_abs, n_perm, seed, with_p=True):
        a = group_abs_r(zn_abs)
        t = welch_t(zf, zn_t)
        if with_p:
            rho, p = mantel(a, t, len(joint_ids), n_perm, seed)
        else:
            rho, p = _spearman(a, t), float("nan")
        return {"spearman": rho, "p": p}

    def zs(win, side, e_list, from_success=False):
        if from_success:
            return np.stack([z_vec(succ_r[succ_win[e]["window_id"]]) for e in e_list])
        return np.stack([z_vec(win[(side, e)]["r"]) for e in e_list])

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{cfg['run_label']}-real-{uuid4().hex[:8]}"
    out = Path(output_root) / cfg["analysis_id"] / run_id
    out.mkdir(parents=True)
    n_main, n_sens, seed = st["permutations"], st["permutations_sensitivity"], st["seed"]

    zf_prim = zs(primary, "failure", fail_eps)
    m1_rows, m2_row, sens_rows, loo_rows = [], {}, [], []
    if matched_ok:
        m1_rows = m1(prim_rows, fail_eps, matched, n_main, seed)
        zn = zs(None, "normal", matched, from_success=True)
        m2_row = m2(zf_prim, zn, zn, n_main, seed + 100)
    # descriptive by failure type (no tests)
    type_rows = []
    for g in ftc["real_types"]["groups"]:
        ge = [e for e in fail_eps if type_of_manner.get(first_rows[e]["manner"]) == g]
        for name in names:
            vals = [prim_rows[("failure", e)][name] for e in ge]
            nv = [prim_rows[("normal", e)][name] for e in matched]
            type_rows.append(
                {
                    "type": g,
                    "n_failure": len(ge),
                    "feature": name,
                    "mean_failure": float(np.mean(vals)) if vals else float("nan"),
                    "mean_matched_normal": float(np.mean(nv)) if nv else float("nan"),
                }
            )

    # sensitivities
    variants = [("truncate_2s", {"truncate_s": sens_cfg["truncate_s"]})]
    variants += [(f"detrend_{d}", {"detrend": d}) for d in sens_cfg["detrend"]]
    variants += [(f"shift_{x:+.1f}s", {"shift_s": x}) for x in sens_cfg["shift_s"]]
    sens_m1_signs = {n: [] for n in names}
    sens_m2_rhos = []

    def record(vname, rows, f_eps, n_eps, zf, zn_t, zn_abs, k):
        r1 = m1(rows, f_eps, n_eps, n_sens, seed + 1000 * k)
        r2 = m2(zf, zn_t, zn_abs, n_sens, seed + 1000 * k + 500)
        for r in r1:
            sens_m1_signs[r["feature"]].append(r["coef_failure"])
            sens_rows.append({"variant": vname, "test": "M1", **r})
        sens_m2_rhos.append(r2["spearman"])
        sens_rows.append(
            {"variant": vname, "test": "M2", "n_failure": len(f_eps), "n_normal": len(n_eps), **r2}
        )

    for k, (vname, var) in enumerate(variants, start=1):
        win = windows_for(var)
        f_v = [e for e in fail_eps if ("failure", e) in win]
        n_v = [e for e in matched if ("normal", e) in win]
        rows = table(win)
        zf, zn = zs(win, "failure", f_v), zs(win, "normal", n_v)
        record(vname, rows, f_v, n_v, zf, zn, zn, k)
    refsets = {
        "cohort_63": [e for e in matched if e not in sr["cohort_63_drop"]],
        "all_64": norm_eps,
        "relative_match": rel_matched,
    }
    for k, name in enumerate(sens_cfg["normal_reference"], start=len(variants) + 1):
        n_v = refsets[name]
        zn = zs(None, "normal", n_v, from_success=True)
        record(name, prim_rows, fail_eps, n_v, zf_prim, zn, zn, k)
    halves_rhos = []
    if sens_cfg["normal_halves_m2"]:
        rng = np.random.default_rng(base["normal"]["half_split_seed"])
        perm = list(rng.permutation(matched))
        ha, hb = sorted(perm[: len(perm) // 2]), sorted(perm[len(perm) // 2 :])
        for vname, (abs_side, t_side) in (
            ("halves_a_abs_b_t", (ha, hb)),
            ("halves_b_abs_a_t", (hb, ha)),
        ):
            r2 = m2(
                zf_prim,
                zs(None, "normal", t_side, True),
                zs(None, "normal", abs_side, True),
                n_sens,
                seed + 9000 + len(halves_rhos),
            )
            halves_rhos.append(r2["spearman"])
            sens_rows.append(
                {
                    "variant": vname,
                    "test": "M2",
                    "n_failure": len(fail_eps),
                    "n_normal": len(t_side),
                    **r2,
                }
            )
    loo_m1 = {n: [] for n in names}
    loo_m2 = []
    if sens_cfg["leave_one_failure_episode_out"]:
        zn = zs(None, "normal", matched, from_success=True)
        for e in fail_eps:
            f_v = [x for x in fail_eps if x != e]
            r1 = m1(prim_rows, f_v, matched, 0, 0, with_p=False)
            zf = zs(primary, "failure", f_v)
            r2 = m2(zf, zn, zn, 0, 0, with_p=False)
            row = {"left_out_episode": e, "m2_spearman": r2["spearman"]}
            for r in r1:
                loo_m1[r["feature"]].append(r["coef_failure"])
                row[f"m1_coef:{r['feature']}"] = r["coef_failure"]
            loo_m2.append(r2["spearman"])
            loo_rows.append(row)

    # M1c session control (v2 config): first regrasp windows vs all normal windows
    m1c_rows, m1c_loo_rows, m1c_verdicts = [], [], {}
    m1c_design = {}
    if m1c_cfg:
        m1c_rows = m1(prim_rows, reg_eps, norm_eps, n_main, seed + 50000, side="regrasp")
        loo_c = {n: [] for n in names}
        for e in reg_eps:
            r1 = m1(prim_rows, [x for x in reg_eps if x != e], norm_eps, 0, 0, False, "regrasp")
            row = {"left_out_episode": e}
            for r in r1:
                loo_c[r["feature"]].append(r["coef_failure"])
                row[f"m1c_coef:{r['feature']}"] = r["coef_failure"]
            m1c_loo_rows.append(row)
        for r in m1c_rows:
            m1c_verdicts[r["feature"]] = (
                m1_verdict(r["p_holm"], r["coef_failure"], loo_c[r["feature"]], True, alpha),
                r["coef_failure"],
            )
        lab = np.array([1.0] * len(reg_eps) + [0.0] * len(norm_eps))
        since = np.array(
            [prim_rows[("regrasp", e)]["since"] for e in reg_eps]
            + [prim_rows[("normal", e)]["since"] for e in norm_eps]
        )
        m1c_design = {
            "n_regrasp": len(reg_eps),
            "n_normal": len(norm_eps),
            "regrasp_since_range_s": [float(since[lab == 1].min()), float(since[lab == 1].max())],
            "normal_since_range_s": [float(since[lab == 0].min()), float(since[lab == 0].max())],
            "corr_label_since": float(np.corrcoef(lab, since)[0, 1]),
        }

    verdicts = []
    for r in m1_rows or [
        {"feature": n, "p_holm": float("nan"), "coef_failure": float("nan")} for n in names
    ]:
        signs = sens_m1_signs[r["feature"]] + loo_m1[r["feature"]]
        v1 = m1_verdict(r["p_holm"], r["coef_failure"], signs, matched_ok, alpha)
        row = {
            "test": "M1",
            "item": r["feature"],
            "coef_failure": r["coef_failure"],
            "p_holm": r["p_holm"],
            "verdict": v1,
        }
        if m1c_cfg:
            vc, cc = m1c_verdicts[r["feature"]]
            row["m1c_verdict"] = vc
            row["m1c_coef_regrasp"] = cc
            row["joint_reading"] = combine_m1_m1c(v1, r["coef_failure"], vc, cc)
        verdicts.append(row)
    m2_p, m2_rho = m2_row.get("p", float("nan")), m2_row.get("spearman", float("nan"))
    verdicts.append(
        {
            "test": "M2",
            "item": "group |r| vs failure-normal t",
            "coef_failure": m2_rho,
            "p_holm": m2_p,
            "verdict": m2_verdict(
                m2_p, m2_rho, sens_m2_rhos + halves_rhos + loo_m2, matched_ok, alpha
            ),
        }
    )

    win_rows = [
        {
            "side": s,
            "episode": e,
            "n_frames": v["n_frames"],
            "start_since_pick_s": v["since"],
            "pick_rel_start": v["rel"],
            "matched_primary": s == "failure" or e in matched,
            "matched_relative": s == "failure" or e in rel_matched,
        }
        for (s, e), v in sorted(prim_rows.items())
    ]
    for name, rows in (
        ("windows.csv", win_rows),
        ("m1_primary.csv", m1_rows),
        ("m1_by_type_descriptive.csv", type_rows),
        ("sensitivity.csv", sens_rows),
        ("leave_one_out.csv", loo_rows),
        ("m1c_session_control.csv", m1c_rows),
        ("m1c_leave_one_out.csv", m1c_loo_rows),
        ("verdict.csv", verdicts),
    ):
        if rows:
            fr.write_csv(out / name, rows)
    summary = {
        "status": cfg["status"],
        "n_failure_windows": len(fail_eps),
        "n_normal_windows": len(norm_eps),
        "n_matched_normal_seconds": len(matched),
        "n_matched_normal_relative": len(rel_matched),
        "primary_tested": matched_ok,
        "m2": m2_row,
        "m1c_design": m1c_design,
        "comparisons": {
            "m1_tests": len(names) if matched_ok else 0,
            "m1c_tests": len(m1c_rows),
            "m2_tests": 1 if matched_ok else 0,
            "sensitivity_rows": len(sens_rows),
            "leave_one_out_rows": len(loo_rows),
        },
        "success_run": str(success_run),
        "success_files_sha256": {n: _sha(p) for n, p in succ_files.items()},
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    tests = [
        ("success-graphs run format", True, "all format checks passed"),
        ("failure window lengths equal the null-check run", fail_match, f"{len(fail_eps)} windows"),
        (
            "primary normal windows recomputed from the signals equal team member 2's",
            normal_same,
            f"max |r| difference {diff_r:.2e}, frames and start times equal {frames_same}",
        ),
        *(
            [
                (
                    "first regrasp window lengths equal the null-check run",
                    reg_match,
                    f"{len(reg_eps)} windows",
                )
            ]
            if m1c_cfg
            else []
        ),
        (
            "recomputed normal features equal window_features.csv",
            feat_diff < 1e-9,
            f"max difference {feat_diff:.2e}",
        ),
    ]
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
            {"source": str(p), "version": f"success_run_{n}", "sha256": _sha(p)}
            for n, p in succ_files.items()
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
            "summary": "EXPLORATORY (before profile agreement), interaction M1/M2: "
            f"{len(matched)} matched normal windows, primary tested {matched_ok}; "
            + "; ".join(f"{v['test']} {v['item']}: {v['verdict']}" for v in verdicts[-1:]),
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
