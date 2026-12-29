"""A04 exploratory: null-model and mean |r| checks of the real joint-relation graphs.

Criteria 2 and 3 of docs/A04_GRAPH_METHODOLOGY.md section 11-3, real failure side only
(first failed attempt, first regrasp, normal reference). Criterion 2a compares the graphs with
phase-randomised surrogates (each joint keeps its spectrum, relations between joints removed);
2b compares clustering, efficiency and modularity with strength-preserving random weights;
criterion 3 asks whether the failure - regrasp results (global features, NBS, window-similarity
P1) remain once mean |r| is controlled. See configs/a04_graph_null_checks_exploratory.json.
"""

import json
import multiprocessing
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from g1_failure.graph import failure_relation_figures as base_fig  # noqa: E402
from g1_failure.graph import failure_relations as fr  # noqa: E402
from g1_failure.graph import graph_features as gf  # noqa: E402
from g1_failure.graph import window_similarity as ws  # noqa: E402
from g1_failure.validation import validate  # noqa: E402

GLOBAL = gf.GLOBAL_FEATURES
METRICS = (*GLOBAL, "mean_abs_r")
W_FEATURES = (
    "mean_clustering",
    "global_efficiency",
    "detected_modularity",
    "n_modules",
    "ari_vs_regions",
)
GROUP_KO = {"failure_first": "실패 첫 시도", "regrasp_first": "첫 재파지", "normal": "정상 참조"}
METRIC_KO = {
    "mean_clustering": "평균 군집 계수",
    "global_efficiency": "전역 효율",
    "detected_modularity": "탐지 모듈성 Q",
    "n_modules": "탐지 모듈 수",
    "ari_vs_regions": "모듈-부위 일치(ARI)",
    "template_distance": "기준 그래프와의 거리",
    "mean_abs_r": "평균 |r|",
}
NOTE = "프로필 합의 전 탐색 결과. 실측(REAL_G1_FAILURE)만. 원인은 미확정"
_GC = None  # graph-core modules, set before the worker pool is forked


# ---- pure functions (tested on synthetic data) -------------------------------------------------
def phase_surrogate(x, rng):
    """Each finite column gets independent random Fourier phases; amplitudes, DC and Nyquist are
    kept. Columns with a non-finite value stay NaN."""
    x = np.asarray(x, dtype=float)
    out = np.full_like(x, np.nan)
    valid = np.all(np.isfinite(x), axis=0)
    if not valid.any():
        return out
    n = x.shape[0]
    f = np.fft.rfft(x[:, valid], axis=0)
    ph = rng.uniform(0.0, 2.0 * np.pi, size=f.shape)
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    out[:, valid] = np.fft.irfft(f * np.exp(1j * ph), n=n, axis=0)
    return out


def mean_abs_r(r):
    iu = np.triu_indices(r.shape[0], k=1)
    v = np.abs(r[iu])
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float("nan")


def features_from_w(w, region_labels):
    """The weight-only global features of graph_features.window_features."""
    dist, _ = gf.paths(w)
    cl = gf.clustering(w)
    labels = gf.communities(w)
    return {
        "mean_clustering": float(cl.mean()),
        "global_efficiency": gf.efficiency(dist),
        "detected_modularity": gf.modularity_q(w, labels),
        "n_modules": float(labels.max() + 1),
        "ari_vs_regions": gf.adjusted_rand(labels, region_labels),
    }


def metrics_from_r(r, region_labels, template_z):
    """Vector in METRICS order."""
    f = features_from_w(gf.weights(r), region_labels)
    f["template_distance"] = gf.template_distance(r, template_z)
    f["mean_abs_r"] = mean_abs_r(r)
    return np.array([f[m] for m in METRICS])


def strength_null(w, n_null, n_moves, rng):
    """n_null weight matrices with exactly the node strengths of w (weights kept in [0, 1]).

    Markov chain of four-node moves: w_ab, w_cd += delta and w_ad, w_cb -= delta with delta
    uniform on the interval that keeps all four weights in [0, 1]; every node's strength is
    unchanged. The chains run side by side (vectorised over n_null)."""
    n = w.shape[0]
    W = np.repeat(np.asarray(w, dtype=float)[None], n_null, axis=0)
    ch = np.arange(n_null)
    for _ in range(n_moves):
        q = rng.random((n_null, n)).argsort(axis=1)[:, :4]
        a, b, c, d = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        wab, wcd, wad, wcb = W[ch, a, b], W[ch, c, d], W[ch, a, d], W[ch, c, b]
        lo = np.maximum.reduce([-wab, -wcd, wad - 1.0, wcb - 1.0])
        hi = np.minimum.reduce([wad, wcb, 1.0 - wab, 1.0 - wcd])
        delta = np.where(hi > lo, lo + rng.random(n_null) * (hi - lo), 0.0)
        for i, j, s in ((a, b, 1.0), (c, d, 1.0), (a, d, -1.0), (c, b, -1.0)):
            W[ch, i, j] += s * delta
            W[ch, j, i] += s * delta
    return np.clip(W, 0.0, 1.0)


def group_null_test(obs, null):
    """obs (windows,), null (windows, B): group mean vs the distribution of surrogate-set means.

    Two-sided around the null mean. Also the fraction of windows outside their own central 95%
    null interval."""
    obs, null = np.asarray(obs, float), np.asarray(null, float)
    ok = np.isfinite(obs) & np.all(np.isfinite(null), axis=1)
    o, nl = obs[ok], null[ok]
    m_obs = float(o.mean())
    sets = nl.mean(axis=0)
    centre, sd = float(sets.mean()), float(sets.std(ddof=1))
    p = (1 + np.sum(np.abs(sets - centre) >= abs(m_obs - centre) - 1e-12)) / (len(sets) + 1)
    lo, hi = np.percentile(nl, [2.5, 97.5], axis=1)
    return {
        "n_windows": int(ok.sum()),
        "observed_mean": m_obs,
        "null_mean": centre,
        "null_sd": sd,
        "z": (m_obs - centre) / sd if sd > 0 else float("nan"),
        "p": float(p),
        "fraction_windows_outside_95": float(np.mean((o < lo) | (o > hi))),
    }


def diff_null_test(obs_diff, null_diffs):
    """Observed paired difference vs spectrum-only differences (two-sided around their mean)."""
    nd = np.asarray(null_diffs, float)
    nd = nd[np.isfinite(nd)]
    centre = float(nd.mean())
    lo, hi = np.percentile(nd, [2.5, 97.5])
    p = (1 + np.sum(np.abs(nd - centre) >= abs(obs_diff - centre) - 1e-12)) / (len(nd) + 1)
    return {
        "observed": float(obs_diff),
        "null_mean": centre,
        "null_2.5": float(lo),
        "null_97.5": float(hi),
        "outside_95": bool(obs_diff < lo or obs_diff > hi),
        "p": float(p),
    }


def sign_flip_mean(d, n_perm, seed):
    """Paired sign-flip test of the mean of d (units,)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    obs = float(d.mean())
    null = flips @ d / len(d)
    return obs, float((np.sum(np.abs(null) >= abs(obs) * (1 - 1e-12)) + 1) / (n_perm + 1))


def _ols_intercept(y, x):
    """Intercept and slope of y ~ 1 + x for each row of y (B, n) and x (B, n)."""
    xm, ym = x.mean(axis=1, keepdims=True), y.mean(axis=1, keepdims=True)
    sxx = np.sum((x - xm) ** 2, axis=1)
    b = np.where(sxx > 0, np.sum((x - xm) * (y - ym), axis=1) / np.where(sxx > 0, sxx, 1), 0.0)
    return ym[:, 0] - b * xm[:, 0], b


def paired_intercept_test(df, dm, n_perm, seed):
    """Intercept of df ~ 1 + dm (difference at equal mean |r|), sign flips applied to both."""
    df, dm = np.asarray(df, float), np.asarray(dm, float)
    ok = np.isfinite(df) & np.isfinite(dm)
    df, dm = df[ok], dm[ok]
    a, b = _ols_intercept(df[None], dm[None])
    rng = np.random.default_rng(seed)
    s = rng.choice([-1.0, 1.0], size=(n_perm, len(df)))
    an, _ = _ols_intercept(s * df, s * dm)
    p = (np.sum(np.abs(an) >= abs(a[0]) * (1 - 1e-12)) + 1) / (n_perm + 1)
    return {"intercept": float(a[0]), "slope": float(b[0]), "p": float(p), "n_units": len(df)}


def intercept_t(D, dm):
    """t of the intercept of each column of D (units, edges) regressed on [1, dm]."""
    n = D.shape[0]
    X = np.column_stack([np.ones(n), dm])
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ D
    resid = D - X @ beta
    s2 = np.sum(resid**2, axis=0) / (n - 2)
    se = np.sqrt(s2 * xtx_inv[0, 0])
    return np.where(se > 0, beta[0] / np.where(se > 0, se, 1), 0.0)


def nbs_intercept(D, dm, n_nodes, threshold, n_perm, seed):
    """NBS on the mean-|r|-adjusted per-edge intercept t; joint sign flips of D and dm."""
    pairs = list(zip(*np.triu_indices(n_nodes, k=1), strict=True))
    t = intercept_t(D, dm)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for k in range(n_perm):
        s = rng.choice([-1.0, 1.0], size=D.shape[0])
        null[k] = gf._max_component(
            n_nodes, pairs, np.abs(intercept_t(D * s[:, None], dm * s)) > threshold
        )
    return gf._nbs_result(n_nodes, pairs, t, threshold, null, n_perm) | {
        "n_supra": int(np.sum(np.abs(t) > threshold))
    }


def residual_similarity(s, m):
    """Similarity minus its OLS fit on [1, m_i + m_j, |m_i - m_j|] over the finite i != j."""
    n = s.shape[0]
    iu = np.triu_indices(n, k=1)
    y = s[iu]
    X = np.column_stack([np.ones(len(y)), m[iu[0]] + m[iu[1]], np.abs(m[iu[0]] - m[iu[1]])])
    ok = np.isfinite(y)
    beta, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    out = np.full_like(s, np.nan)
    res = y - X @ beta
    out[iu] = res
    out[(iu[1], iu[0])] = res
    return out, beta


def nbs_max_component(D, n_nodes, threshold):
    pairs = list(zip(*np.triu_indices(n_nodes, k=1), strict=True))
    t = gf.paired_t(D)
    return gf._max_component(n_nodes, pairs, np.abs(t) > threshold), int(
        np.sum(np.abs(t) > threshold)
    )


# ---- per-window work (runs in worker processes) ---------------------------------------------
def _window_task(task):
    (values, detrend, seed, n_surr, n_null, n_moves, r_real, tz, labels, want_z) = task
    rel = _GC["relations"]
    rng = np.random.default_rng(seed)
    pre = rel.preprocess_window(values, detrend_degree=detrend, smoothing_sigma_frames=None)
    x = pre.smoothed
    iu = np.triu_indices(r_real.shape[0], k=1)
    surr = np.empty((n_surr, len(METRICS)))
    zs = np.empty((n_surr, len(iu[0])), dtype=np.float32) if want_z else None
    for b in range(n_surr):
        rs = rel.pearson_matrix(phase_surrogate(x, rng))
        surr[b] = metrics_from_r(rs, labels, tz)
        if want_z:
            zs[b] = gf.fisher_z(rs)[iu]
    w = gf.weights(r_real)
    nulls = strength_null(w, n_null, n_moves, rng)
    strength_err = float(np.max(np.abs(nulls.sum(axis=2) - w.sum(axis=1)[None])))
    nf = np.array([[features_from_w(nw, labels)[k] for k in W_FEATURES] for nw in nulls])
    iu_w = np.triu_indices(w.shape[0], k=1)
    mix = float(np.mean([np.corrcoef(nw[iu_w], w[iu_w])[0, 1] for nw in nulls[: min(20, n_null)]]))
    return {"surr": surr, "z": zs, "null": nf, "strength_err": strength_err, "null_corr": mix}


# ---- one variant ------------------------------------------------------------------------------
def evaluate_variant(ctx, cfg, variant, n_surr, n_null, vindex, pool, labels):
    base = ctx.config
    detrend = variant.get("detrend", base["correlation"]["detrend_degree"])
    method = base["correlation"]["method"]
    built = fr.build_windows(ctx, variant)
    min_frames = base["windows"]["min_frames"]
    wins = []
    for g in cfg["groups"]:
        for e in sorted(built[g]):
            v = built[g][e]
            if v.shape[0] >= min_frames:
                r = fr.correlate(ctx.gc, v, method, detrend, str(e), g).r
                wins.append({"group": g, "episode": int(e), "values": v, "r": r, "n": v.shape[0]})
    normal = {w["episode"]: w["r"] for w in wins if w["group"] == "normal"}
    full = np.nanmean(np.stack([gf.fisher_z(r) for r in normal.values()]), axis=0)
    for w in wins:
        tz = full
        if w["group"] == "normal":
            with np.errstate(all="ignore"):
                tz = np.nanmean(
                    np.stack([gf.fisher_z(r) for k, r in normal.items() if k != w["episode"]]),
                    axis=0,
                )
        w["tz"] = tz
        w["real"] = metrics_from_r(w["r"], labels, tz)
        w["real_w"] = features_from_w(gf.weights(w["r"]), labels)
    fe = {w["episode"] for w in wins if w["group"] == "failure_first"}
    re_ = {w["episode"] for w in wins if w["group"] == "regrasp_first"}
    common = sorted(fe & re_)
    n_moves = cfg["strength_null"]["moves_per_edge"] * len(np.triu_indices(29, k=1)[0])
    tasks = [
        (
            w["values"],
            detrend,
            [cfg["phase_surrogates"]["seed"], vindex, k],
            n_surr,
            n_null,
            n_moves,
            w["r"],
            w["tz"],
            labels,
            w["group"] in ("failure_first", "regrasp_first") and w["episode"] in common,
        )
        for k, w in enumerate(wins)
    ]
    outs = pool.map(_window_task, tasks, chunksize=1)
    for w, o in zip(wins, outs, strict=True):
        w |= o
    return {"wins": wins, "common": common}


def _idx(res, group, eps=None):
    return [
        i
        for i, w in enumerate(res["wins"])
        if w["group"] == group and (eps is None or w["episode"] in eps)
    ]


def tests_2a(res, groups, drop=None):
    rows = []
    for g in groups:
        idx = [i for i in _idx(res, g) if res["wins"][i]["episode"] != drop or g == "normal"]
        ps = []
        for m, name in enumerate(METRICS):
            obs = [res["wins"][i]["real"][m] for i in idx]
            null = [res["wins"][i]["surr"][:, m] for i in idx]
            t = group_null_test(obs, null)
            rows.append({"group": g, "metric": name} | t)
            ps.append(t["p"])
        for row, h in zip(rows[-len(METRICS) :], ws.holm(ps), strict=True):
            row["p_holm"] = h
    return rows


def tests_2b(res, groups, feats, normal_keep=None, drop=None):
    rows = []
    for g in groups:
        idx = [i for i in _idx(res, g) if res["wins"][i]["episode"] != drop or g == "normal"]
        if g == "normal" and normal_keep is not None:
            idx = [i for i in idx if res["wins"][i]["episode"] in normal_keep]
        ps = []
        for name in feats:
            k = W_FEATURES.index(name)
            obs = [res["wins"][i]["real_w"][name] for i in idx]
            null = [res["wins"][i]["null"][:, k] for i in idx]
            t = group_null_test(obs, null)
            rows.append({"group": g, "feature": name} | t)
            ps.append(t["p"])
        for row, h in zip(rows[-len(feats) :], ws.holm(ps), strict=True):
            row["p_holm"] = h
    return rows


def paired_arrays(res, eps):
    wins = res["wins"]
    f = {wins[i]["episode"]: wins[i] for i in _idx(res, "failure_first", eps)}
    r = {wins[i]["episode"]: wins[i] for i in _idx(res, "regrasp_first", eps)}
    return [f[e] for e in eps], [r[e] for e in eps]


def contrasts(res, cfg, st, gfc, min_pairs, labels, drop=None, with_nbs_perm=True):
    """Uncontrolled, spectrum-only (2a) and mean |r| controlled (3a, 3b) failure - regrasp."""
    eps = [e for e in res["common"] if e != drop]
    F, R = paired_arrays(res, eps)
    m_idx = METRICS.index("mean_abs_r")
    dm = np.array([f["real"][m_idx] - r["real"][m_idx] for f, r in zip(F, R, strict=True)])
    rows_unc, rows_2a, rows_3a, rows_3b = [], [], [], []
    for m, name in enumerate(METRICS):
        d = np.array([f["real"][m] - r["real"][m] for f, r in zip(F, R, strict=True)])
        obs, p = sign_flip_mean(d, st["permutations"], st["seed"] + m)
        rows_unc.append({"feature": name, "difference": obs, "p": p, "n_units": len(eps)})
        sd = np.mean([f["surr"][:, m] - r["surr"][:, m] for f, r in zip(F, R, strict=True)], 0)
        rows_2a.append({"feature": name} | diff_null_test(obs, sd))
        if name != "mean_abs_r":
            rows_3a.append(
                {"feature": name}
                | paired_intercept_test(d, dm, st["permutations"], st["seed"] + 100 + m)
            )
    for k, name in enumerate(cfg["strength_null"]["features"]):
        j = W_FEATURES.index(name)
        d = np.array(
            [
                (f["real_w"][name] - f["null"][:, j].mean())
                - (r["real_w"][name] - r["null"][:, j].mean())
                for f, r in zip(F, R, strict=True)
            ]
        )
        obs, p = sign_flip_mean(d, st["permutations"], st["seed"] + 200 + k)
        rows_3b.append({"feature": name, "difference": obs, "p": p, "n_units": len(eps)})
    for rows in (rows_unc[: len(GLOBAL)], rows_2a[: len(GLOBAL)], rows_3a, rows_3b):
        for row, h in zip(rows, ws.holm([x["p"] for x in rows]), strict=True):
            row["p_holm"] = h
    iu = np.triu_indices(29, k=1)
    D = np.stack(
        [gf.fisher_z(f["r"])[iu] - gf.fisher_z(r["r"])[iu] for f, r in zip(F, R, strict=True)]
    )
    D = np.where(np.isfinite(D), D, 0.0)
    thr, n_perm = gfc["nbs"]["threshold"], gfc["nbs"]["permutations"]
    nbs = {}
    if with_nbs_perm:
        unc = gf.nbs_paired(D, 29, thr, n_perm, st["seed"])
        nbs["uncontrolled"] = {
            "n_supra": int(np.sum(np.abs(gf.paired_t(D)) > thr)),
            "largest": unc["components"][0]["size"] if unc["components"] else 0,
            "p_fwer": unc["components"][0]["p_fwer"] if unc["components"] else 1.0,
        }
        cov = nbs_intercept(D, dm, 29, thr, n_perm, st["seed"] + 300)
        nbs["mean_abs_r_covariate"] = {
            "n_supra": cov["n_supra"],
            "largest": cov["components"][0]["size"] if cov["components"] else 0,
            "p_fwer": cov["components"][0]["p_fwer"] if cov["components"] else 1.0,
        }
    else:
        largest, n_supra = nbs_max_component(D, 29, thr)
        nbs["uncontrolled"] = {"n_supra": n_supra, "largest": largest}
    n_surr = F[0]["surr"].shape[0]
    sur_largest = np.empty(n_surr)
    sur_p1 = np.empty(n_surr)
    k = len(eps)
    f_loc, r_loc = list(range(k)), list(range(k, 2 * k))
    for b in range(n_surr):
        Db = np.stack(
            [f["z"][b].astype(float) - r["z"][b].astype(float) for f, r in zip(F, R, strict=True)]
        )
        Db = np.where(np.isfinite(Db), Db, 0.0)
        sur_largest[b], _ = nbs_max_component(Db, 29, thr)
        zb = np.stack([w["z"][b].astype(float) for w in F + R])
        sur_p1[b] = ws.paired_state_stats(ws.similarity_matrix(zb, min_pairs), f_loc, r_loc)["p1"]
    obs_largest = nbs["uncontrolled"]["largest"]
    nbs["surrogate"] = {
        "n_sets": n_surr,
        "largest_median": float(np.median(sur_largest)),
        "largest_95": float(np.percentile(sur_largest, 95)),
        "fraction_reaching_observed": float(np.mean(sur_largest >= obs_largest)),
    }
    z_real = np.stack([gf.fisher_z(w["r"])[iu] for w in F + R])
    s = ws.similarity_matrix(z_real, min_pairs)
    p1 = ws.paired_state_test(s, f_loc, r_loc, st["permutations"], st["seed"])
    mvec = np.array([w["real"][m_idx] for w in F + R])
    s_res, beta = residual_similarity(s, mvec)
    p1r = ws.paired_state_test(s_res, f_loc, r_loc, st["permutations"], st["seed"])
    p1_out = {
        "uncontrolled": {"p1": p1["p1"], "p": p1["p_p1"]},
        "mean_abs_r_residual": {
            "p1": p1r["p1"],
            "p": p1r["p_p1"],
            "beta_sum": float(beta[1]),
            "beta_absdiff": float(beta[2]),
        },
        "surrogate": {
            "n_sets": n_surr,
            "p1_mean": float(np.mean(sur_p1)),
            "p1_2.5": float(np.percentile(sur_p1, 2.5)),
            "p1_97.5": float(np.percentile(sur_p1, 97.5)),
            "abs_p1_95": float(np.percentile(np.abs(sur_p1), 95)),
            "fraction_abs_reaching_observed": float(np.mean(np.abs(sur_p1) >= abs(p1["p1"]))),
        },
    }
    return {
        "n_units": len(eps),
        "uncontrolled": rows_unc,
        "spectrum_only": rows_2a,
        "covariate": rows_3a,
        "strength_matched": rows_3b,
        "nbs": nbs,
        "p1": p1_out,
        "mean_abs_r_difference": float(dm.mean()),
    }


# ---- verdicts -------------------------------------------------------------------------------
def feature_verdicts(prim2a, prim2b, sens2a, groups, alpha, feats_2b):
    out = []
    for name in METRICS:
        r2a = {r["group"]: r for r in prim2a if r["metric"] == name}
        c1 = all(r2a[g]["p_holm"] < alpha for g in groups)
        c2 = None
        if name in feats_2b:
            r2b = {r["group"]: r for r in prim2b if r["feature"] == name}
            c2 = all(r2b[g]["p_holm"] < alpha for g in groups)
        c3 = True
        for row in sens2a:
            if row["metric"] != name:
                continue
            sign = np.sign(r2a[row["group"]]["observed_mean"] - r2a[row["group"]]["null_mean"])
            if row["p"] >= alpha or np.sign(row["observed_mean"] - row["null_mean"]) != sign:
                c3 = False
        ok = c1 and (c2 is None or c2) and c3
        out.append(
            {
                "metric": name,
                "phase_surrogate_all_groups": c1,
                "strength_null_all_groups": c2,
                "window_variants_hold": c3,
                "verdict": "관계로 해석 가능(기준 2·3만, 잠정)" if ok else "기술적 요약으로만 사용",
            }
        )
    return out


def contrast_verdicts(con, alpha):
    out = []
    unc = {r["feature"]: r for r in con["uncontrolled"]}
    cov = {r["feature"]: r for r in con["covariate"]}
    sm = {r["feature"]: r for r in con["strength_matched"]}
    sp = {r["feature"]: r for r in con["spectrum_only"]}
    for name in GLOBAL:
        u = unc[name]
        if u["p"] >= alpha:
            v = "설명할 차이 없음(통제 전 p ≥ 0.05)"
        else:
            sign = np.sign(u["difference"])
            ok = cov[name]["p_holm"] < alpha and np.sign(cov[name]["intercept"]) == sign
            if name in sm:
                ok = ok and sm[name]["p_holm"] < alpha and np.sign(sm[name]["difference"]) == sign
            ok = ok and sp[name]["outside_95"]
            v = "평균 |r|로 설명되지 않음" if ok else "평균 |r| 또는 신호 특성으로 설명될 수 있음"
        out.append({"result": name, "uncontrolled_p": u["p"], "verdict": v})
    nb = con["nbs"]
    unc_p = nb["uncontrolled"]["p_fwer"]
    if unc_p >= alpha:
        v = "설명할 차이 없음(통제 전 p ≥ 0.05)"
    else:
        ok = nb["mean_abs_r_covariate"]["p_fwer"] < alpha
        ok = ok and nb["surrogate"]["fraction_reaching_observed"] < 0.05
        v = "평균 |r|로 설명되지 않음" if ok else "평균 |r| 또는 신호 특성으로 설명될 수 있음"
    out.append({"result": "NBS |t|>3", "uncontrolled_p": unc_p, "verdict": v})
    p1 = con["p1"]
    if p1["uncontrolled"]["p"] >= alpha:
        v = "설명할 차이 없음(통제 전 p ≥ 0.05)"
    else:
        ok = p1["mean_abs_r_residual"]["p"] < alpha
        ok = ok and np.sign(p1["mean_abs_r_residual"]["p1"]) == np.sign(p1["uncontrolled"]["p1"])
        ok = ok and abs(p1["uncontrolled"]["p1"]) > p1["surrogate"]["abs_p1_95"]
        v = "평균 |r|로 설명되지 않음" if ok else "평균 |r| 또는 신호 특성으로 설명될 수 있음"
    out.append(
        {
            "result": "P1 구간 유사도 상태 구조",
            "uncontrolled_p": p1["uncontrolled"]["p"],
            "verdict": v,
        }
    )
    return out


# ---- figures --------------------------------------------------------------------------------
def _save(fig, stem, written):
    for ext in ("png", "svg"):
        p = stem.with_suffix(f".{ext}")
        fig.savefig(p, dpi=150 if ext == "png" else None, bbox_inches="tight")
        written.append(p)
    plt.close(fig)


def fig_surrogates(out, res, rows2a, groups, written):
    fig, axes = plt.subplots(1, len(METRICS), figsize=(3.0 * len(METRICS), 4.2))
    for ax, (m, name) in zip(axes, enumerate(METRICS), strict=True):
        for k, g in enumerate(groups):
            idx = _idx(res, g)
            sets = np.nanmean([res["wins"][i]["surr"][:, m] for i in idx], axis=0)
            ax.violinplot([sets], positions=[k], showextrema=False, widths=0.7)
            obs = np.nanmean([res["wins"][i]["real"][m] for i in idx])
            row = next(r for r in rows2a if r["group"] == g and r["metric"] == name)
            ax.plot([k], [obs], "o", color="#c0392b")
            ax.annotate(
                f"Holm {row['p_holm']:.3g}",
                (k, obs),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=6.5,
            )
        ax.set_xticks(range(len(groups)), [GROUP_KO[g] for g in groups], rotation=30, fontsize=7)
        ax.set_title(METRIC_KO[name], fontsize=9)
    fig.subplots_adjust(wspace=0.5)
    fig.suptitle(
        "기준 2a: 실제 그래프(빨간 점, 창 평균) 대 위상 무작위화 대리 그래프"
        "(보라, 대리 세트 평균 분포)"
    )
    fig.text(0.5, -0.04, NOTE, ha="center", fontsize=8)
    _save(fig, out / "fig1_phase_surrogates", written)


def fig_strength(out, res, rows2b, groups, feats, written):
    fig, axes = plt.subplots(1, len(feats), figsize=(3.4 * len(feats), 4.2))
    for ax, name in zip(np.atleast_1d(axes), feats, strict=True):
        j = W_FEATURES.index(name)
        for k, g in enumerate(groups):
            idx = _idx(res, g)
            sets = np.nanmean([res["wins"][i]["null"][:, j] for i in idx], axis=0)
            ax.violinplot([sets], positions=[k], showextrema=False, widths=0.7)
            obs = np.nanmean([res["wins"][i]["real_w"][name] for i in idx])
            row = next(r for r in rows2b if r["group"] == g and r["feature"] == name)
            ax.plot([k], [obs], "o", color="#c0392b")
            ax.annotate(
                f"Holm {row['p_holm']:.3g}",
                (k, obs),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=6.5,
            )
        ax.set_xticks(range(len(groups)), [GROUP_KO[g] for g in groups], rotation=30, fontsize=7)
        ax.set_title(METRIC_KO[name], fontsize=9)
    fig.subplots_adjust(wspace=0.5)
    fig.suptitle("기준 2b: 실제 그래프 대 강도 보존 무작위 가중치")
    fig.text(0.5, -0.04, NOTE, ha="center", fontsize=8)
    _save(fig, out / "fig2_strength_null", written)


def fig_control(out, con, written):
    names = list(GLOBAL)
    unc = {r["feature"]: r for r in con["uncontrolled"]}
    cov = {r["feature"]: r for r in con["covariate"]}
    fig, axes = plt.subplots(1, len(names), figsize=(2.6 * len(names), 3.8))
    for ax, n in zip(axes, names, strict=True):
        vals = [unc[n]["difference"], cov[n]["intercept"]]
        ax.bar([0, 1], vals, color=["#7f8c8d", "#2c6fbb"])
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks([0, 1], ["통제 전", "평균 |r|\n통제 후"], fontsize=7)
        ax.set_title(f"{METRIC_KO[n]}\np {unc[n]['p']:.3f} -> {cov[n]['p']:.3f}", fontsize=8)
    fig.subplots_adjust(top=0.78, wspace=0.6)
    fig.suptitle("기준 3: 실패 - 재파지 차이, 평균 |r| 공변량 통제 전후 (짝 에피소드)", y=1.0)
    fig.text(0.5, -0.04, NOTE, ha="center", fontsize=8)
    _save(fig, out / "fig3_mean_abs_r_control", written)


# ---- run ------------------------------------------------------------------------------------
def write_csv(path, rows, written):
    fr.write_csv(path, rows)
    written.append(path)


def run(config_path, output_root, command, lockfile):
    global _GC
    if fr.git("status", "--porcelain"):
        raise RuntimeError("working tree has uncommitted changes; commit before the run")
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("graph-null-checks-config", cfg)
    bc = cfg["base_configs"]
    base = json.loads(fr.pinned(bc["real"], "real base config").read_text(encoding="utf-8"))
    validate("failure-relations-config", base)
    gfc = json.loads(fr.pinned(bc["graph_features"], "graph features").read_text("utf-8"))
    wsc = json.loads(fr.pinned(bc["window_similarity"], "window similarity").read_text("utf-8"))
    for name, c in (("graph_features", gfc), ("window_similarity", wsc)):
        if c["base_configs"]["real"]["sha256"] != bc["real"]["sha256"]:
            raise ValueError(f"{name} config pins a different real base config")
    paths = {k: fr.pinned(v, k) for k, v in base["inputs"].items()}
    gc = fr.load_graph_core(base["graph_core"])
    _GC = gc
    st = base["statistics"]
    alpha = cfg["verdict"]["alpha"]
    groups = cfg["groups"]
    feats_2b = cfg["strength_null"]["features"]
    min_pairs = wsc["similarity"]["min_finite_pairs"]
    ctx, anchors_match, _, _ = fr.prepare(base, paths, gc)
    labels = [ctx.regions[j] for j in ctx.joint_ids]
    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{cfg['run_label']}-real-{uuid4().hex[:8]}"
    out = Path(output_root) / cfg["analysis_id"] / run_id
    out.mkdir(parents=True)
    base_fig._font()
    written, tests = [], []
    w, c = base["windows"], base["correlation"]
    variants = [("truncate_2s", {"truncate_s": w["truncate_s"]})]
    variants += [(f"detrend_{d}", {"detrend": d}) for d in c["detrend_sensitivity"]]
    variants += [(f"shift_{x:+.1f}s", {"shift_s": x}) for x in w["shift_s"]]
    ps, sn = cfg["phase_surrogates"], cfg["strength_null"]
    with multiprocessing.get_context("fork").Pool(cfg["workers"]) as pool:
        prim = evaluate_variant(ctx, cfg, {}, ps["n_primary"], sn["n_primary"], 0, pool, labels)
        sens_res = [
            (
                name,
                evaluate_variant(
                    ctx, cfg, v, ps["n_sensitivity"], sn["n_sensitivity"], k + 1, pool, labels
                ),
            )
            for k, (name, v) in enumerate(variants)
        ]
    # reproduction checks against earlier runs (same definitions)
    rows2a = tests_2a(prim, groups)
    rows2b = tests_2b(prim, groups, feats_2b)
    con = contrasts(prim, cfg, st, gfc, min_pairs, labels)
    strength_err = max(x["strength_err"] for x in prim["wins"])
    tests.append(
        ("strength-null keeps node strengths", strength_err < 1e-9, f"max {strength_err:.2e}")
    )
    tests.append(("anchors match failure application", bool(anchors_match), str(anchors_match)))
    sens2a, sens2b, sens_con = [], [], []
    for name, res in sens_res:
        sens2a += [{"variant": name} | r for r in tests_2a(res, groups)]
        sens2b += [{"variant": name} | r for r in tests_2b(res, groups, feats_2b)]
        cv = contrasts(res, cfg, st, gfc, min_pairs, labels)
        sens_con.append((name, cv))
    # normal reference change: each seeded half of the normal windows
    rng = np.random.default_rng(base["normal"]["half_split_seed"])
    normal_eps = sorted(x["episode"] for x in prim["wins"] if x["group"] == "normal")
    half = set(rng.choice(normal_eps, size=len(normal_eps) // 2, replace=False).tolist())
    halves = (("normal_half_1", half), ("normal_half_2", set(normal_eps) - half))
    half_rows = []
    td = METRICS.index("template_distance")
    for label, keep in halves:
        idx = [i for i in _idx(prim, "normal") if prim["wins"][i]["episode"] in keep]
        for m, name in enumerate(METRICS):
            t = group_null_test(
                [prim["wins"][i]["real"][m] for i in idx],
                [prim["wins"][i]["surr"][:, m] for i in idx],
            )
            half_rows.append({"variant": label, "check": "2a normal", "metric": name} | t)
        for r in tests_2b(prim, ["normal"], feats_2b, normal_keep=keep):
            half_rows.append({"variant": label, "check": "2b normal", "metric": r["feature"]} | r)
        tz = np.nanmean(np.stack([gf.fisher_z(prim["wins"][i]["r"]) for i in idx]), axis=0)
        F, R = paired_arrays(prim, prim["common"])
        d = [
            gf.template_distance(f["r"], tz) - gf.template_distance(r["r"], tz)
            for f, r in zip(F, R, strict=True)
        ]
        mi = METRICS.index("mean_abs_r")
        dm = [f["real"][mi] - r["real"][mi] for f, r in zip(F, R, strict=True)]
        obs, p = sign_flip_mean(d, st["permutations"], st["seed"] + td)
        cov = paired_intercept_test(d, dm, st["permutations"], st["seed"] + 100 + td)
        half_rows.append(
            {
                "variant": label,
                "check": "3a template_distance",
                "metric": "template_distance",
                "observed_mean": obs,
                "p": p,
            }
            | cov
        )
    # leave one paired episode out
    loo = []
    for e in prim["common"]:
        cv = contrasts(prim, cfg, st, gfc, min_pairs, labels, drop=e)
        row = {"left_out_episode": e}
        for r in cv["covariate"]:
            row[f"3a_{r['feature']}_p"] = r["p"]
        for r in cv["strength_matched"]:
            row[f"3b_{r['feature']}_p"] = r["p"]
        for r in cv["spectrum_only"]:
            row[f"2a_diff_{r['feature']}_outside95"] = r["outside_95"]
        row |= {
            "nbs_uncontrolled_p": cv["nbs"]["uncontrolled"]["p_fwer"],
            "nbs_covariate_p": cv["nbs"]["mean_abs_r_covariate"]["p_fwer"],
            "nbs_covariate_largest": cv["nbs"]["mean_abs_r_covariate"]["largest"],
            "nbs_surrogate_fraction": cv["nbs"]["surrogate"]["fraction_reaching_observed"],
            "p1": cv["p1"]["uncontrolled"]["p1"],
            "p1_residual": cv["p1"]["mean_abs_r_residual"]["p1"],
            "p1_residual_p": cv["p1"]["mean_abs_r_residual"]["p"],
        }
        for r in tests_2a(prim, groups, drop=e):
            if r["group"] != "normal":
                row[f"2a_{r['group']}_{r['metric']}_p_holm"] = r["p_holm"]
        loo.append(row)
    fverd = feature_verdicts(rows2a, rows2b, sens2a, groups, alpha, feats_2b)
    cverd = contrast_verdicts(con, alpha)
    # files
    wrows = [
        {"group": x["group"], "episode": x["episode"], "n_frames": x["n"]}
        | {f"real_{m}": float(x["real"][k]) for k, m in enumerate(METRICS)}
        | {f"surrogate_mean_{m}": float(np.mean(x["surr"][:, k])) for k, m in enumerate(METRICS)}
        | {
            f"strength_null_mean_{n}": float(np.mean(x["null"][:, j]))
            for j, n in enumerate(W_FEATURES)
        }
        | {"strength_null_weight_corr": x["null_corr"]}
        for x in prim["wins"]
    ]
    write_csv(out / "windows.csv", wrows, written)
    write_csv(out / "criterion2a_groups.csv", rows2a, written)
    write_csv(out / "criterion2b_groups.csv", rows2b, written)
    con_rows = []
    for key in ("uncontrolled", "spectrum_only", "covariate", "strength_matched"):
        con_rows += [{"test": key} | r for r in con[key]]
    write_csv(out / "contrasts.csv", con_rows, written)
    sc_rows = []
    for name, cv in sens_con:
        for key in ("uncontrolled", "spectrum_only", "covariate", "strength_matched"):
            sc_rows += [{"variant": name, "test": key} | r for r in cv[key]]
        sc_rows.append(
            {"variant": name, "test": "nbs"}
            | {f"{k}_{kk}": vv for k, v in cv["nbs"].items() for kk, vv in v.items()}
        )
        sc_rows.append(
            {"variant": name, "test": "p1"}
            | {f"{k}_{kk}": vv for k, v in cv["p1"].items() for kk, vv in v.items()}
        )
    write_csv(out / "sensitivity_contrasts.csv", sc_rows, written)
    write_csv(out / "sensitivity_2a.csv", sens2a, written)
    write_csv(out / "sensitivity_2b.csv", sens2b, written)
    write_csv(out / "sensitivity_normal_halves.csv", half_rows, written)
    write_csv(out / "leave_one_out.csv", loo, written)
    write_csv(out / "verdict_features.csv", fverd, written)
    write_csv(out / "verdict_contrasts.csv", cverd, written)
    fig_surrogates(out, prim, rows2a, groups, written)
    fig_strength(out, prim, rows2b, groups, feats_2b, written)
    fig_control(out, con, written)
    n_counts = {
        "criterion2a_group_tests": len(rows2a),
        "criterion2a_contrast_tests": len(con["spectrum_only"]) + 2,
        "criterion2b_group_tests": len(rows2b),
        "criterion3_covariate": len(con["covariate"]) + 2,
        "criterion3_strength_matched": len(con["strength_matched"]),
        "sensitivity_rows": len(sens2a) + len(sens2b) + len(sc_rows) + len(half_rows),
        "leave_one_out_rows": len(loo),
    }
    summary = {
        "status": cfg["status"],
        "n_windows": {g: len(_idx(prim, g)) for g in groups},
        "n_paired_episodes": len(prim["common"]),
        "phase_surrogates": {"primary": ps["n_primary"], "sensitivity": ps["n_sensitivity"]},
        "strength_null": {
            "primary": sn["n_primary"],
            "sensitivity": sn["n_sensitivity"],
            "moves": sn["moves_per_edge"] * 406,
            "max_strength_error": strength_err,
            "mean_weight_corr_with_real": float(np.mean([x["null_corr"] for x in prim["wins"]])),
        },
        "nbs": con["nbs"],
        "p1": con["p1"],
        "mean_abs_r_difference_failure_minus_regrasp": con["mean_abs_r_difference"],
        "feature_verdicts": fverd,
        "contrast_verdicts": cverd,
        "comparisons": n_counts,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    written.append(out / "summary.json")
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
            {"source": v["path"], "version": f"{k}_config", "sha256": v["sha256"]}
            for k, v in bc.items()
        ]
        + [
            {"source": v["path"], "version": k, "sha256": v["sha256"]}
            for k, v in base["inputs"].items()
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
            "summary": "EXPLORATORY (before profile agreement), real null-model and mean |r| "
            "checks: " + "; ".join(f"{v['metric']} {v['verdict']}" for v in fverd),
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
