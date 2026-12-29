"""A04 exploratory: joint-relation graphs of the synthetic box-squeeze failures (SIM_FAILURE).

Same method as failure_relations (Trash): tracking deviation, closure-analogue window, per-window
detrending, Pearson, Fisher z aggregation and region metrics from g1-graph-core at the pinned
commit. The first box-squeeze set records only the 14 arm joints (graph of 14 nodes, 2 regions);
the full-body set also records the 15 leg and waist joints (29 nodes, 5 regions, as Trash).
Unit: one simulated run. Primary contrast: failure vs success inside the same perturbation
family (labels permuted within family). See configs/a04_sim_failure_relations_exploratory.json.
Synthetic results are never pooled with the real groups.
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
from g1_failure.validation import validate

GLOBALS = ("global_strength", "modularity")


# ---- data ------------------------------------------------------------------------------------
class SimRun:
    def __init__(self, run_id, family, label, events, deviation, position, phase):
        self.run_id, self.family, self.label, self.events = run_id, family, label, events
        self.deviation, self.position, self.phase = deviation, position, phase


def load_runs(manifest_path, blocks=("arm",)):
    """Runs of the manifest; every array file is checked against its manifest SHA-256.

    blocks: recorded array prefixes concatenated in order (arm -> arm_target/arm_q,
    lower -> lower_target/lower_q, the 15 leg and waist joints)."""
    root = Path(manifest_path).parent
    runs, errors = [], []
    for line in Path(manifest_path).read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if "error" in entry:
            errors.append(entry["run_id"])
            continue
        path = root / entry["file"]
        if fr.sha256(path) != entry["sha256"]:
            raise ValueError(f"{entry['run_id']}: array differs from the manifest SHA-256")
        with np.load(path, allow_pickle=False) as z:
            runs.append(
                SimRun(
                    entry["run_id"],
                    entry["family"],
                    entry["label"],
                    entry.get("events", {}),
                    np.hstack([z[f"{b}_target"] - z[f"{b}_q"] for b in blocks]),
                    np.hstack([z[f"{b}_q"] for b in blocks]),
                    z["phase"].copy(),
                )
            )
    return runs, errors


def phase_start(phase, name):
    idx = np.flatnonzero(phase == name)
    return int(idx[0]) if len(idx) else None


def window_slice(run, anchor_phase, span_s, stop_phase, fps):
    """[anchor + start, anchor + end) in control steps, cut before the stop phase; or None."""
    anchor = phase_start(run.phase, anchor_phase)
    if anchor is None:
        return None
    first = max(0, anchor + round(span_s[0] * fps))
    last = min(len(run.phase), anchor + round(span_s[1] * fps))
    stop = phase_start(run.phase, stop_phase)
    if stop is not None:
        last = min(last, stop)
    return slice(first, last) if last > first else None


# ---- metrics and tests -----------------------------------------------------------------------
def sim_metrics(gc, r, joint_ids, regions, region_order, arm_trunk=None):
    rm = gc["metrics"].region_matrix(joint_ids, r, regions, region_order)
    out = {f"cell:{c.region_a}|{c.region_b}": c.mean_abs_r for c in rm.cells}
    out["global_strength"] = gc["metrics"].global_strength(r)
    out["modularity"] = gc["metrics"].modularity(joint_ids, r, regions)
    if arm_trunk is not None:
        set_a = [j for j in joint_ids if regions[j] in arm_trunk["set_a"]]
        set_b = [j for j in joint_ids if regions[j] in arm_trunk["set_b"]]
        out["left_arm_trunk"] = gc["metrics"].between_set_strength(joint_ids, r, set_a, set_b)
    return out


def _weights(n_s, n_f):
    return n_s * n_f / (n_s + n_f)


def stratified_difference(values, is_fail, strata):
    """Mean over strata of (mean failure - mean success), weights n_s n_f / (n_s + n_f)."""
    values, is_fail, strata = (
        np.asarray(values, float),
        np.asarray(is_fail, bool),
        np.asarray(strata),
    )
    num = den = 0.0
    for s in np.unique(strata):
        m = (strata == s) & np.isfinite(values)
        f, c = values[m & is_fail], values[m & ~is_fail]
        if len(f) and len(c):
            w = _weights(len(c), len(f))
            num += w * (f.mean() - c.mean())
            den += w
    return num / den if den else float("nan")


def stratified_permutation(values, is_fail, strata, n_perm, seed):
    """Labels permuted within each stratum; p = (b + 1) / (B + 1) with |T_perm| >= |T_obs|.

    values may be (runs,) or (runs, k); returns (observed, p) with shape () or (k,)."""
    X = np.asarray(values, float)
    one = X.ndim == 1
    X = X[:, None] if one else X
    is_fail, strata = np.asarray(is_fail, bool), np.asarray(strata)
    rng = np.random.default_rng(seed)
    num_obs = np.zeros(X.shape[1])
    num_perm = np.zeros((n_perm, X.shape[1]))
    den = 0.0
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        n_f = int(is_fail[idx].sum())
        n_s = len(idx) - n_f
        if n_f == 0 or n_s == 0:
            continue
        w = _weights(n_s, n_f)
        Xs = np.where(np.isfinite(X[idx]), X[idx], 0.0)
        lab = is_fail[idx].astype(float)
        num_obs += w * (lab @ Xs / n_f - (1 - lab) @ Xs / n_s)
        order = np.argsort(rng.random((n_perm, len(idx))), axis=1)
        perm_lab = lab[order]  # (B, n)
        num_perm += w * (perm_lab @ Xs / n_f - (1 - perm_lab) @ Xs / n_s)
        den += w
    if den == 0:
        nan = np.full(X.shape[1], np.nan)
        return (nan[0], nan[0]) if one else (nan, nan)
    obs, stats = num_obs / den, num_perm / den
    extreme = np.sum(np.abs(stats) >= np.abs(obs) * (1 - 1e-12), axis=0)
    p = (extreme + 1) / (n_perm + 1)
    return (float(obs[0]), float(p[0])) if one else (obs, p)


def stratified_bootstrap(values, is_fail, strata, n_boot, level, seed):
    """Percentile CI of the stratified difference, resampling within (stratum, label) cells."""
    values, is_fail, strata = (
        np.asarray(values, float),
        np.asarray(is_fail, bool),
        np.asarray(strata),
    )
    rng = np.random.default_rng(seed)
    num = np.zeros(n_boot)
    den = 0.0
    for s in np.unique(strata):
        m = (strata == s) & np.isfinite(values)
        f, c = values[m & is_fail], values[m & ~is_fail]
        if not len(f) or not len(c):
            continue
        w = _weights(len(c), len(f))
        bf = f[rng.integers(len(f), size=(n_boot, len(f)))].mean(axis=1)
        bc = c[rng.integers(len(c), size=(n_boot, len(c)))].mean(axis=1)
        num += w * (bf - bc)
        den += w
    if den == 0:
        return None
    lo, hi = np.quantile(num / den, [(1 - level) / 2, (1 + level) / 2])
    return [round(float(lo), 4), round(float(hi), 4)]


def mantel(a, b, n_perm, seed):
    """Spearman over the upper triangle of two symmetric matrices; node-permutation p."""
    from scipy.stats import rankdata

    n = a.shape[0]
    iu = np.triu_indices(n, k=1)
    x = rankdata(a[iu])
    x = (x - x.mean()) / x.std()

    def stat(m):
        y = rankdata(m[iu])
        y = (y - y.mean()) / y.std()
        return float(np.mean(x * y))

    obs = stat(b)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        p = rng.permutation(n)
        if abs(stat(b[np.ix_(p, p)])) >= abs(obs) * (1 - 1e-12):
            count += 1
    return obs, (count + 1) / (n_perm + 1)


# ---- variants --------------------------------------------------------------------------------
class Context:
    """Runs, joints, regions and settings."""


def compute_variant(ctx, variant):
    """{run_id: metrics}, {run_id: r}, {run_id: n_frames} for one variant."""
    gc, cfg, w = ctx.gc, ctx.config, ctx.config["windows"]
    method = variant.get("method", cfg["correlation"]["method"])
    detrend = variant.get("detrend", cfg["correlation"]["detrend_degree"])
    anchor = variant.get("anchor_phase", w["anchor_phase"])
    start, end = variant.get("span_s", w["anchor_s"])
    shift = variant.get("shift_s", 0.0)
    start, end = start + shift, end + shift
    if variant.get("truncate_s"):
        end = start + variant["truncate_s"]
    metrics, rs, frames, windows = {}, {}, {}, []
    for run in ctx.runs:
        sl = window_slice(run, anchor, (start, end), w["stop_phase"], ctx.fps)
        if sl is None:
            continue
        x = run.position if variant.get("signal") == "position" else run.deviation
        wc = fr.correlate(gc, x[sl], method, detrend, run.run_id, "sim")
        frames[run.run_id] = wc.n_frames
        if wc.n_frames < w["min_frames"]:
            continue
        windows.append(wc)
        rs[run.run_id] = wc.r
        metrics[run.run_id] = sim_metrics(
            gc, wc.r, ctx.joint_ids, ctx.regions, ctx.region_order, ctx.arm_trunk
        )
    return {"metrics": metrics, "r": rs, "frames": frames, "windows": windows}


def group_aggregate(ctx, result, run_ids):
    ws = [w for w in result["windows"] if w.episode_id in run_ids]
    return (
        ctx.gc["relations"]
        .aggregate_fisher_z(
            ws,
            joint_ids=ctx.joint_ids,
            weighting="equal",
            min_window_frames=ctx.config["windows"]["min_frames"],
        )
        .r
    )


def primary_rows(ctx, result, families, tag=""):
    st = ctx.config["statistics"]
    runs = [r for r in ctx.runs if r.run_id in result["metrics"] and r.family in families]
    is_fail = np.array([r.label != ctx.success for r in runs])
    strata = np.array([r.family for r in runs])
    names = list(result["metrics"][runs[0].run_id]) if runs else []
    rows = []
    for k, name in enumerate(names):
        v = np.array([result["metrics"][r.run_id][name] for r in runs])
        obs, p = stratified_permutation(v, is_fail, strata, st["permutations"], st["seed"] + k)
        rows.append(
            {
                "contrast": "failure - success (within family)" + tag,
                "metric": name,
                "family": fr.family_of(name),
                "n_failure": int(is_fail.sum()),
                "n_success": int((~is_fail).sum()),
                "families": len(set(strata)),
                "mean_failure": float(np.nanmean(v[is_fail])),
                "mean_success": float(np.nanmean(v[~is_fail])),
                "difference": obs,
                "ci95": stratified_bootstrap(
                    v,
                    is_fail,
                    strata,
                    st["bootstrap_resamples"],
                    st["confidence_level"],
                    st["seed"] + k,
                ),
                "p": p,
            }
        )
    return fr.holm_table(rows, ctx.gc, ("region_cells", "global"))


def per_family_rows(ctx, result, families):
    rows = []
    for fam in families:
        runs = [r for r in ctx.runs if r.run_id in result["metrics"] and r.family == fam]
        fail = [r for r in runs if r.label != ctx.success]
        ok = [r for r in runs if r.label == ctx.success]
        for name in ctx.globals:
            a = [result["metrics"][r.run_id][name] for r in fail]
            b = [result["metrics"][r.run_id][name] for r in ok]
            rows.append(
                {
                    "perturbation_family": fam,
                    "metric": name,
                    "n_failure": len(a),
                    "n_success": len(b),
                    "difference": float(np.nanmean(a) - np.nanmean(b)),
                }
            )
    return rows


def label_rows(ctx, result, reference_ids, ref_name):
    st = ctx.config["statistics"]
    labels = sorted({r.label for r in ctx.runs if r.label != ctx.success})
    rows = []
    for label in labels:
        ids = [r.run_id for r in ctx.runs if r.label == label and r.run_id in result["metrics"]]
        sub = [
            {
                "contrast": f"{label} - {ref_name}",
                "metric": name,
                "family": fr.family_of(name),
                "n_a": len(ids),
                "n_b": len(reference_ids),
            }
            for name in (list(result["metrics"][ids[0]]) if ids else [])
        ]
        for k, row in enumerate(sub):
            xa = [result["metrics"][i][row["metric"]] for i in ids]
            xb = [result["metrics"][i][row["metric"]] for i in reference_ids]
            obs, p = fr.two_sample(xa, xb, st["permutations"], st["seed"] + 100 + k)
            row |= {
                "mean_a": float(np.nanmean(xa)),
                "mean_b": float(np.nanmean(xb)),
                "difference": obs,
                "p": p,
            }
        rows += fr.holm_table(sub, ctx.gc, ("region_cells", "global"))
    return rows


def pair_rows(ctx, result, families):
    st, gc = ctx.config["statistics"], ctx.gc
    runs = [r for r in ctx.runs if r.run_id in result["r"] and r.family in families]
    is_fail = np.array([r.label != ctx.success for r in runs])
    strata = np.array([r.family for r in runs])
    iu = np.triu_indices(len(ctx.joint_ids), k=1)
    Z = np.stack([gc["relations"].fisher_z(result["r"][r.run_id])[iu] for r in runs])
    obs, p = stratified_permutation(Z, is_fail, strata, st["permutations"], st["seed"] + 999)
    finite = np.isfinite(Z).all(axis=0)
    p = np.where(finite, p, np.nan)
    q = np.full_like(p, np.nan)
    q[finite] = gc["stats"].benjamini_hochberg(p[finite])
    rf = gc["relations"].inverse_fisher_z(np.nanmean(Z[is_fail], axis=0))
    rs = gc["relations"].inverse_fisher_z(np.nanmean(Z[~is_fail], axis=0))
    rows = []
    for k, (i, j) in enumerate(zip(*iu, strict=True)):
        rows.append(
            {
                "joint_a": ctx.joint_ids[i],
                "joint_b": ctx.joint_ids[j],
                "r_failure": float(rf[k]),
                "r_success": float(rs[k]),
                "mean_dz_within_family": float(obs[k]),
                "p": float(p[k]),
                "q_bh": float(q[k]),
            }
        )
    rows.sort(key=lambda r: (np.nan_to_num(r["p"], nan=2.0), -abs(r["mean_dz_within_family"])))
    for rank, r in enumerate(rows, start=1):
        r["rank_post_hoc"] = rank
    return rows, obs


def real_arm_matrix(path, joint_ids):
    with Path(path).open(encoding="utf-8") as handle:
        header = handle.readline().strip().split(",")
    full = np.loadtxt(path, delimiter=",", skiprows=1)
    idx = [header.index(j) for j in joint_ids]
    return full[np.ix_(idx, idx)]


def real_arm_contrast(path, joint_ids):
    pos = {j: k for k, j in enumerate(joint_ids)}
    out = np.full((len(joint_ids), len(joint_ids)), np.nan)
    with Path(path).open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            a, b = row["joint_a"], row["joint_b"]
            if a in pos and b in pos:
                out[pos[a], pos[b]] = out[pos[b], pos[a]] = float(row["mean_dz"])
    np.fill_diagonal(out, 0.0)
    return out


# ---- run -------------------------------------------------------------------------------------
def prepare(config, paths, gc):
    """Context of the simulation run: runs, joints, regions, eligible families."""
    frozen = json.loads(paths["frozen_config"].read_text(encoding="utf-8"))
    sim = config["sim"]

    ctx = Context()
    ctx.gc, ctx.config, ctx.fps, ctx.success = gc, config, sim["fps"], sim["success_label"]
    ctx.region_order = list(sim["regions"])
    ctx.regions = {j: part for part in ctx.region_order for j in frozen["parts"][part]}
    ctx.joint_ids = tuple(j for part in ctx.region_order for j in frozen["parts"][part])
    blocks = tuple(sim.get("blocks", ["arm"]))
    recorded = sim.get("recorded_joints", list(ctx.joint_ids))
    ctx.arm_trunk = config.get("metrics", {}).get("left_arm_trunk")
    ctx.globals = GLOBALS + (("left_arm_trunk",) if ctx.arm_trunk else ())
    ctx.runs, errors = load_runs(paths["sim_manifest"], blocks)
    width = {r.deviation.shape[1] for r in ctx.runs}

    counts = {}
    for r in ctx.runs:
        key = (r.family, r.label == ctx.success)
        counts[key] = counts.get(key, 0) + 1
    fams = sorted({r.family for r in ctx.runs})
    eligible = [
        f
        for f in fams
        if counts.get((f, True), 0) >= sim["min_runs_per_cell"]
        and counts.get((f, False), 0) >= sim["min_runs_per_cell"]
    ]

    return ctx, errors, counts, eligible, recorded, width


def run(config_path, output_root, command, lockfile):
    if fr.git("status", "--porcelain"):
        raise RuntimeError("working tree has uncommitted changes; commit before the run")
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("sim-failure-relations-config", config)
    paths = {k: fr.pinned(v, k) for k, v in config["inputs"].items()}
    gc = fr.load_graph_core(config["graph_core"])
    ctx, errors, counts, eligible, recorded, width = prepare(config, paths, gc)
    st, sim = config["statistics"], config["sim"]

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{config['run_label']}-{uuid4().hex[:8]}"
    out = Path(output_root) / config["analysis_id"] / run_id
    out.mkdir(parents=True)

    primary = compute_variant(ctx, {})
    p1 = primary_rows(ctx, primary, eligible)
    fr.write_csv(out / "primary_failure_vs_success_within_family.csv", p1)
    fr.write_csv(out / "per_family_differences.csv", per_family_rows(ctx, primary, eligible))
    nominal_ok = [
        r.run_id
        for r in ctx.runs
        if r.family == sim["reference_family"]
        and r.label == ctx.success
        and r.run_id in primary["metrics"]
    ]
    p2 = label_rows(ctx, primary, nominal_ok, f"SUCCESS({sim['reference_family']})")
    fr.write_csv(out / "secondary_label_vs_nominal_success.csv", p2)
    pairs, dz = pair_rows(ctx, primary, eligible)
    fr.write_csv(out / "exploratory_joint_pairs_post_hoc.csv", pairs)

    # leave-one-family-out (primary)
    loo = []
    for drop in eligible:
        keep = [f for f in eligible if f != drop]
        for r in primary_rows(ctx, primary, keep):
            if r["family"] == "global":
                loo.append({"dropped_family": drop} | r)
    fr.write_csv(out / "leave_one_family_out.csv", loo)

    # sensitivities (global metrics)
    w, c = config["windows"], config["correlation"]
    variants = [("truncate_2s", {"truncate_s": w["truncate_s"]})]
    variants += [(f"detrend_{d}", {"detrend": d}) for d in c["detrend_sensitivity"]]
    variants += [("spearman", {"method": c["method_sensitivity"]})]
    variants += [(f"shift_{s:+.1f}s", {"shift_s": s}) for s in w["shift_s"]]
    variants += [("lift_window", {"anchor_phase": w["lift_phase"], "span_s": w["lift_s"]})]
    variants += [("position_graph", {"signal": "position"})]
    sens = []
    for name, variant in variants:
        res = compute_variant(ctx, variant)
        for r in primary_rows(ctx, res, eligible):
            if r["family"] == "global":
                sens.append({"variant": name} | {k: v for k, v in r.items() if k != "ci95"})
        ok = [i for i in nominal_ok if i in res["metrics"]]
        for r in label_rows(ctx, res, ok, "SUCCESS(nominal)"):
            if r["family"] == "global":
                sens.append({"variant": name} | r)
    all_ok = [
        r.run_id for r in ctx.runs if r.label == ctx.success and r.run_id in primary["metrics"]
    ]
    for r in label_rows(ctx, primary, all_ok, "SUCCESS(all families)"):
        if r["family"] == "global":
            sens.append({"variant": "reference_all_success"} | r)
    rng = np.random.default_rng(sim["half_split_seed"])
    half = set(rng.choice(sorted(all_ok), size=len(all_ok) // 2, replace=False).tolist())
    for label, keep in (("reference_half_1", half), ("reference_half_2", set(all_ok) - half)):
        for r in label_rows(ctx, primary, sorted(keep), f"SUCCESS({label})"):
            if r["family"] == "global":
                sens.append({"variant": label} | r)
    fr.write_csv(out / "sensitivity_global_metrics.csv", sens)

    # window length check and event timing (descriptive)
    lengths = sorted(set(primary["frames"].values()))
    win = window_slice(ctx.runs[0], w["anchor_phase"], w["anchor_s"], w["stop_phase"], ctx.fps)
    timing = []
    for r in ctx.runs:
        if r.label == ctx.success or not r.events:
            continue
        first_event = min(r.events.values())
        sl = window_slice(r, w["anchor_phase"], w["anchor_s"], w["stop_phase"], ctx.fps)
        where = (
            "before" if first_event < sl.start else "inside" if first_event < sl.stop else "after"
        )
        timing.append(
            {
                "label": r.label,
                "perturbation_family": r.family,
                "first_event_s_from_anchor": (first_event - phase_start(r.phase, w["anchor_phase"]))
                / ctx.fps,
                "relative_to_window": where,
            }
        )
    fr.write_csv(out / "event_timing.csv", timing)

    # group graphs and sim-real similarity (arm subset of the Trash run, descriptive)
    fail_ids = {r.run_id for r in ctx.runs if r.label != ctx.success}
    ok_ids = {r.run_id for r in ctx.runs if r.label == ctx.success}
    sim_r = {
        "success": group_aggregate(ctx, primary, ok_ids),
        "failure": group_aggregate(ctx, primary, fail_ids),
    }
    for g, m in sim_r.items():
        np.savetxt(
            out / f"group_r_sim_{g}.csv",
            m,
            delimiter=",",
            header=",".join(ctx.joint_ids),
            comments="",
        )
    real = {
        g: real_arm_matrix(paths[f"real_group_r_{g}"], ctx.joint_ids)
        for g in ("normal", "failure_first", "regrasp_first")
    }
    real_dz = real_arm_contrast(paths["real_joint_pairs"], ctx.joint_ids)
    sim_dz = np.zeros((len(ctx.joint_ids),) * 2)
    iu = np.triu_indices(len(ctx.joint_ids), k=1)
    sim_dz[iu] = dz
    sim_dz = sim_dz + sim_dz.T
    comparisons = [
        ("sim success vs real normal", sim_r["success"], real["normal"]),
        ("sim failure vs real failure_first", sim_r["failure"], real["failure_first"]),
        ("sim success vs real regrasp_first", sim_r["success"], real["regrasp_first"]),
        ("sim failure vs real normal", sim_r["failure"], real["normal"]),
        (
            "contrast: sim failure-success (within family) vs real failure_first-regrasp_first",
            sim_dz,
            real_dz,
        ),
    ]
    sim_real = []
    for k, (name, a, b) in enumerate(comparisons):
        rho, p = mantel(a, b, st["permutations"], st["seed"] + 500 + k)
        sim_real.append(
            {"comparison": name, "n_pairs": len(iu[0]), "spearman_over_pairs": rho, "mantel_p": p}
        )
    fr.write_csv(out / "sim_real_similarity.csv", sim_real)

    from g1_failure.graph import sim_failure_relation_figures as fig

    fig.draw_all(out, ctx, primary, sim_r, real, sim_real, p1, config["figures"]["visual_density"])

    labels = {}
    for r in ctx.runs:
        labels[r.label] = labels.get(r.label, 0) + 1
    summary = {
        "status": config["status"],
        "data_category": "SIM_FAILURE vs SIM_SUCCESS (simulated)",
        "runs": len(ctx.runs),
        "runs_with_error": errors,
        "labels": labels,
        "families_in_primary": {
            f: {"failure": counts.get((f, False), 0), "success": counts.get((f, True), 0)}
            for f in eligible
        },
        "window_frames": lengths,
        "primary_global": [r for r in p1 if r["family"] == "global"],
        "primary_holm_below_alpha": [r["metric"] for r in p1 if r.get("p_holm", 1) < st["alpha"]],
        "secondary_holm_below_alpha": [
            f"{r['contrast']}: {r['metric']}" for r in p2 if r.get("p_holm", 1) < st["alpha"]
        ],
        "pair_level_q_below_0_05": sum(1 for r in pairs if r["q_bh"] < 0.05),
        "event_timing": {
            k: sum(1 for t in timing if t["relative_to_window"] == k)
            for k in ("before", "inside", "after")
        },
        "comparisons": {
            "primary": len(p1),
            "secondary": len(p2),
            "joint_pairs_post_hoc": len(pairs),
            "sensitivity_rows": len(sens),
            "sim_real_similarity": len(sim_real),
        },
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )

    tests = [
        ("no simulation run with an error", not errors, f"{len(errors)} errors"),
        (
            "recorded joint order equals the graph joint order",
            list(recorded) == list(ctx.joint_ids) and width == {len(ctx.joint_ids)},
            f"{len(ctx.joint_ids)} joints, {len(ctx.region_order)} regions, array width {width}",
        ),
        (
            "all windows have the same length (length controlled)",
            len(lengths) == 1 and win is not None,
            f"{lengths}",
        ),
        (
            "every run has a window of at least min_frames",
            len(primary["metrics"]) == len(ctx.runs),
            f"{len(primary['metrics'])}/{len(ctx.runs)}",
        ),
        (
            "at least 3 families in the within-family contrast",
            len(eligible) >= 3,
            ", ".join(eligible),
        ),
    ]
    generated = [
        {"path": str(f), "sha256": fr.sha256(f)} for f in sorted(out.iterdir()) if f.is_file()
    ]
    rec = {
        "schema_version": "0.1.0",
        "analysis_id": config["analysis_id"],
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": fr.git("rev-parse", "--verify", "HEAD"),
        "data_category": "SIM_FAILURE",
        "inputs": [
            {"source": v["path"], "version": k, "sha256": v["sha256"]}
            for k, v in config["inputs"].items()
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
            "summary": f"EXPLORATORY (before profile agreement), SIMULATED, g1-graph-core"
            f" {config['graph_core']['commit']}: {len(ctx.runs)} runs, {len(eligible)} families"
            f" in the within-family contrast, {len(summary['primary_holm_below_alpha'])} primary"
            " metrics below Holm alpha",
        },
        "generated_files": generated,
        "tests": [
            {"name": n, "status": "PASS" if ok else "FAIL", "evidence": e} for n, ok, e in tests
        ],
        "limitations": config["limitations"],
        "next_stage_ready": False,
    }
    validate("run", rec)
    (out / "run.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return out
