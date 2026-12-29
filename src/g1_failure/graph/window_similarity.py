"""A04 exploratory: graph of behaviour windows (nodes = windows, edges = joint-graph similarity).

Each analysis window has a 29-joint correlation graph (406 Fisher z values). Two windows are
similar when these 406 values correlate. This module builds the window x window similarity
matrix, tests whether windows group by state (failure / regrasp, or failure / success within a
perturbation family) and by episode or family, runs the sensitivities, and draws a k-NN window
graph with deterministic classical-MDS coordinates (PNG, SVG, GEXF). Real and simulated data are
separate runs and never pooled. See configs/a04_window_similarity_exploratory.json.
"""

import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import networkx as nx
import numpy as np

from g1_failure.graph import failure_relation_figures as base_fig
from g1_failure.graph import failure_relations as fr
from g1_failure.graph import graph_features as gf
from g1_failure.graph import sim_failure_relations as sfr
from g1_failure.validation import validate

BASE_SCHEMA = {"real": "failure-relations-config", "sim": "sim-failure-relations-config"}
DATA_CATEGORY = {"real": "REAL_G1_FAILURE", "sim": "SIM_FAILURE"}
REAL_GROUPS = ("failure_first", "regrasp_first", "normal", "natural")
GROUP_KO = {
    "failure_first": "실패 첫 시도",
    "regrasp_first": "첫 재파지",
    "normal": "정상 참조",
    "natural": "자연 실패 후보",
    "failure": "시뮬 실패",
    "success": "시뮬 성공",
}
GROUP_COLOR = {
    "failure_first": "#c0392b",
    "regrasp_first": "#e67e22",
    "normal": "#2c6fbb",
    "natural": "#8e44ad",
    "failure": "#c0392b",
    "success": "#2c6fbb",
}
FAMILY_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<", ">"]
COMMON_NOTE = "프로필 합의 전 탐색 결과"


# ---- similarity and statistics (pure functions, tested on synthetic data) ----------------------
def z_vectors(rs):
    """Upper-triangle Fisher z of each correlation matrix, stacked (windows x pairs)."""
    n = rs[0].shape[0]
    iu = np.triu_indices(n, k=1)
    return np.stack([gf.fisher_z(r)[iu] for r in rs])


def similarity_matrix(z, min_pairs):
    """Pearson correlation between rows of z over the pairs finite in both rows."""
    n = z.shape[0]
    s = np.full((n, n), np.nan)
    fin = np.isfinite(z)
    for i in range(n):
        for j in range(i, n):
            m = fin[i] & fin[j]
            if m.sum() < min_pairs:
                continue
            a, b = z[i, m], z[j, m]
            a, b = a - a.mean(), b - b.mean()
            den = np.sqrt((a * a).sum() * (b * b).sum())
            s[i, j] = s[j, i] = (a * b).sum() / den if den > 0 else np.nan
    return s


def offdiag(block):
    """Values of a square block without its diagonal."""
    return block[~np.eye(block.shape[0], dtype=bool)]


def _offdiag_mean(block):
    """Mean of a square block without its diagonal (i != j)."""
    n = block.shape[0]
    mask = ~np.eye(n, dtype=bool)
    return float(np.nanmean(block[mask])) if n > 1 else float("nan")


def paired_state_stats(s, f_idx, r_idx):
    """P1 and P2 on the paired windows: f_idx[k], r_idx[k] are the failure and regrasp windows of
    episode k. Returns ff, rr, fr_cross, fr_same, p1 = (ff + rr) / 2 - fr_cross,
    p2 = fr_same - fr_cross (all over i != j except fr_same)."""
    f_idx, r_idx = np.asarray(f_idx), np.asarray(r_idx)
    ff = _offdiag_mean(s[np.ix_(f_idx, f_idx)])
    rr = _offdiag_mean(s[np.ix_(r_idx, r_idx)])
    cross = s[np.ix_(f_idx, r_idx)]
    fr_cross = _offdiag_mean(cross)
    fr_same = float(np.nanmean(np.diag(cross)))
    return {
        "ff": ff,
        "rr": rr,
        "fr_cross": fr_cross,
        "fr_same": fr_same,
        "p1": (ff + rr) / 2 - fr_cross,
        "p2": fr_same - fr_cross,
    }


def _p_two_sided(obs, null):
    null = np.asarray(null)
    null = null[np.isfinite(null)]
    return float((1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (len(null) + 1))


def paired_state_test(s, f_idx, r_idx, n_perm, seed):
    """P1 null: swap failure / regrasp within each episode. P2 null: permute the regrasp episode
    assignment. Returns the observed stats and both p values."""
    obs = paired_state_stats(s, f_idx, r_idx)
    rng = np.random.default_rng(seed)
    f_idx, r_idx = np.asarray(f_idx), np.asarray(r_idx)
    null1, null2 = [], []
    for _ in range(n_perm):
        flip = rng.random(len(f_idx)) < 0.5
        a = np.where(flip, r_idx, f_idx)
        b = np.where(flip, f_idx, r_idx)
        null1.append(paired_state_stats(s, a, b)["p1"])
        null2.append(paired_state_stats(s, f_idx, rng.permutation(r_idx))["p2"])
    return obs | {"p_p1": _p_two_sided(obs["p1"], null1), "p_p2": _p_two_sided(obs["p2"], null2)}


def within_minus_between(s, labels, a, b):
    """Mean similarity within group a (i != j) minus mean similarity between groups a and b."""
    labels = np.asarray(labels)
    ia, ib = np.flatnonzero(labels == a), np.flatnonzero(labels == b)
    return _offdiag_mean(s[np.ix_(ia, ia)]) - float(np.nanmean(s[np.ix_(ia, ib)]))


def two_group_test(s, labels, a, b, n_perm, seed):
    """within(a) - between(a, b), labels permuted over the windows of a and b."""
    labels = np.asarray(labels, dtype=object)
    keep = np.flatnonzero((labels == a) | (labels == b))
    sub, lab = s[np.ix_(keep, keep)], labels[keep]
    obs = within_minus_between(sub, lab, a, b)
    rng = np.random.default_rng(seed)
    null = [within_minus_between(sub, rng.permutation(lab), a, b) for _ in range(n_perm)]
    return {
        "difference": obs,
        "p": _p_two_sided(obs, null),
        "n_a": int((lab == a).sum()),
        "n_b": int((lab == b).sum()),
    }


def _label_structure(s, is_fail, strata):
    """Weighted mean over strata of (same-label mean - cross-label mean); weights n_s n_f / n."""
    num = den = 0.0
    for st in np.unique(strata):
        idx = np.flatnonzero(strata == st)
        f, o = idx[is_fail[idx]], idx[~is_fail[idx]]
        if len(f) < 2 or len(o) < 2:
            continue
        same = (_offdiag_mean(s[np.ix_(f, f)]) + _offdiag_mean(s[np.ix_(o, o)])) / 2
        cross = float(np.nanmean(s[np.ix_(f, o)]))
        w = len(f) * len(o) / (len(f) + len(o))
        num += w * (same - cross)
        den += w
    return num / den if den else float("nan")


def stratified_label_test(s, is_fail, strata, n_perm, seed):
    """Sim P1: labels permuted within stratum."""
    is_fail, strata = np.asarray(is_fail, bool), np.asarray(strata)
    obs = _label_structure(s, is_fail, strata)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        perm = is_fail.copy()
        for st in np.unique(strata):
            idx = np.flatnonzero(strata == st)
            perm[idx] = rng.permutation(perm[idx])
        null.append(_label_structure(s, perm, strata))
    return {"difference": obs, "p": _p_two_sided(obs, null)}


def _group_signature(s, groups):
    groups = np.asarray(groups)
    same = groups[:, None] == groups[None, :]
    off = ~np.eye(len(groups), dtype=bool)
    return float(np.nanmean(s[same & off]) - np.nanmean(s[~same]))


def group_signature_test(s, groups, n_perm, seed):
    """Sim P2: same-group minus cross-group mean similarity, group labels permuted."""
    groups = np.asarray(groups)
    obs = _group_signature(s, groups)
    rng = np.random.default_rng(seed)
    null = [_group_signature(s, rng.permutation(groups)) for _ in range(n_perm)]
    return {"difference": obs, "p": _p_two_sided(obs, null)}


def fmt_p(p, st):
    """p as text; the permutation floor 1 / (n + 1) is written as an upper bound."""
    floor = 1.0 / (st["permutations"] + 1)
    if p <= floor + 1e-12:
        return f"≤ 1/{st['permutations'] + 1}"
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj.tolist()


def knn_edges(s, k):
    """Union of each window's k most similar other windows: {(i, j): similarity}, i < j."""
    edges = {}
    for i in range(s.shape[0]):
        row = s[i].copy()
        row[i] = -np.inf
        row[~np.isfinite(row)] = -np.inf
        for j in np.argsort(-row)[:k]:
            if np.isfinite(row[j]):
                edges[(min(i, j), max(i, j))] = float(s[i, j])
    return edges


def same_group_fraction(edges, groups):
    if not edges:
        return float("nan")
    return float(np.mean([groups[i] == groups[j] for i, j in edges]))


def classical_mds(s, radius):
    """2-D classical MDS of d = sqrt(2 (1 - s)); sign fixed so that the largest |coordinate| of
    each axis is positive; scaled so the farthest window sits at `radius`."""
    d2 = 2.0 * (1.0 - np.where(np.isfinite(s), s, 0.0))
    np.fill_diagonal(d2, 0.0)
    n = d2.shape[0]
    j = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * j @ d2 @ j
    vals, vecs = np.linalg.eigh(b)
    top = np.argsort(vals)[::-1][:2]
    xy = vecs[:, top] * np.sqrt(np.clip(vals[top], 0, None))
    for a in range(2):
        if xy[np.argmax(np.abs(xy[:, a])), a] < 0:
            xy[:, a] = -xy[:, a]
    scale = np.max(np.hypot(xy[:, 0], xy[:, 1])) or 1.0
    return xy / scale * radius


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a[m])).astype(float)
    rb = np.argsort(np.argsort(b[m])).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


# ---- windows ---------------------------------------------------------------------------------
def real_windows(ctx, variant):
    """[(group, episode, r, n_frames)] for one variant, in REAL_GROUPS then episode order."""
    res = fr.compute_variant(ctx, variant)
    out = []
    for g in REAL_GROUPS:
        for e in sorted(res[g]["r"]):
            out.append((g, int(e), res[g]["r"][e], res[g]["frames"][e]))
    return out


def sim_windows(ctx, variant):
    """[(label_group, run, r, n_frames)] with label_group failure / success."""
    res = sfr.compute_variant(ctx, variant)
    out = []
    for run in ctx.runs:
        if run.run_id in res["r"]:
            g = "success" if run.label == ctx.success else "failure"
            out.append((g, run, res["r"][run.run_id], res["frames"][run.run_id]))
    return out


def real_tests(wins, s, st, k):
    groups = [w[0] for w in wins]
    eps = [w[1] for w in wins]
    where = {(g, e): i for i, (g, e) in enumerate(zip(groups, eps, strict=True))}
    common = sorted(e for g, e in where if g == "failure_first" and ("regrasp_first", e) in where)
    f_idx = [where[("failure_first", e)] for e in common]
    r_idx = [where[("regrasp_first", e)] for e in common]
    p = paired_state_test(s, f_idx, r_idx, st["permutations"], st["seed"])
    sec = {
        g: two_group_test(s, groups, g, "normal", st["permutations"], st["seed"] + 1 + n)
        for n, g in enumerate(("failure_first", "regrasp_first"))
    }
    return p, sec, common, f_idx, r_idx


def sim_tests(wins, s, eligible, st):
    groups = [w[0] for w in wins]
    fam = np.array([w[1].family for w in wins])
    is_fail = np.array([g == "failure" for g in groups])
    keep = np.flatnonzero(np.isin(fam, list(eligible)))
    p1 = stratified_label_test(
        s[np.ix_(keep, keep)], is_fail[keep], fam[keep], st["permutations"], st["seed"]
    )
    p2 = group_signature_test(s, fam, st["permutations"], st["seed"] + 1)
    return p1, p2


# ---- figures and GEXF ------------------------------------------------------------------------
def _caption(fig, lines):
    fig.text(0.5, 0.01, "\n".join(lines), ha="center", va="bottom", fontsize=8.5, linespacing=1.6)


def _save(fig, path_stem, written):
    for ext in ("png", "svg"):
        p = path_stem.with_suffix(f".{ext}")
        with open(p, "xb") as f:
            fig.savefig(f, format=ext, dpi=300 if ext == "png" else None)
        written.append(p)
    base_fig.plt.close(fig)


def fig_matrix(out, s, wins, dataset, notes, written):
    plt = base_fig.plt
    if dataset == "real":
        order = list(range(len(wins)))
        keys = [w[0] for w in wins]
    else:
        order = sorted(range(len(wins)), key=lambda i: (wins[i][0], wins[i][1].family))
        keys = [wins[i][0] for i in order]
    fig = plt.figure(figsize=(9.5, 9.8))
    ax = fig.add_axes([0.12, 0.2, 0.72, 0.7])
    im = ax.imshow(s[np.ix_(order, order)], cmap="viridis", vmin=np.nanpercentile(s, 2), vmax=1)
    bounds = [i for i in range(1, len(keys)) if keys[i] != keys[i - 1]]
    for b in bounds:
        ax.axhline(b - 0.5, color="white", lw=1)
        ax.axvline(b - 0.5, color="white", lw=1)
    starts = [0, *bounds]
    ends = [*bounds, len(keys)]
    ax.set_xticks([(a + b - 1) / 2 for a, b in zip(starts, ends, strict=True)])
    ax.set_xticklabels(
        [f"{GROUP_KO[keys[a]]}\n({b - a})" for a, b in zip(starts, ends, strict=True)], fontsize=8
    )
    ax.set_yticks(ax.get_xticks())
    ax.set_yticklabels([GROUP_KO[keys[a]] for a in starts], fontsize=8)
    cax = fig.add_axes([0.86, 0.2, 0.025, 0.7])
    fig.colorbar(im, cax=cax, label="유사도 (406쌍 Fisher z의 Pearson r)")
    title = "행동 구간끼리의 관절 관계 그래프 유사도"
    if dataset == "sim":
        title += " (시뮬 합성; 그룹 안은 섭동 계열 순)"
    else:
        title += " (실측; 그룹 안은 에피소드 순)"
    fig.suptitle(title, fontsize=12)
    _caption(fig, notes)
    _save(fig, out / "fig1_similarity_matrix", written)


def fig_graph(out, xy, edges, wins, dataset, k, pairs, notes, written):
    plt = base_fig.plt
    fig = plt.figure(figsize=(10, 10.8))
    ax = fig.add_axes([0.03, 0.15, 0.94, 0.72])
    sims = np.array(list(edges.values()))
    lo, hi = float(np.min(sims)), float(np.max(sims))
    for (i, j), v in edges.items():
        t = (v - lo) / (hi - lo) if hi > lo else 1.0
        ax.plot(
            *zip(xy[i], xy[j], strict=True),
            color="0.55",
            lw=0.3 + 1.8 * t,
            alpha=0.25 + 0.5 * t,
            zorder=1,
        )
    for i, j in pairs:
        ax.plot(*zip(xy[i], xy[j], strict=True), color="black", lw=0.7, ls=":", zorder=2)
    families = sorted({w[1].family for w in wins}) if dataset == "sim" else []
    handles = []
    for g in dict.fromkeys(w[0] for w in wins):
        idx = [i for i, w in enumerate(wins) if w[0] == g]
        if dataset == "sim":
            for fi, fam in enumerate(families):
                sub = [i for i in idx if wins[i][1].family == fam]
                ax.scatter(
                    xy[sub, 0],
                    xy[sub, 1],
                    s=28,
                    color=GROUP_COLOR[g],
                    edgecolor="black",
                    lw=0.3,
                    marker=FAMILY_MARKERS[fi % len(FAMILY_MARKERS)],
                    zorder=3,
                )
        else:
            ax.scatter(
                xy[idx, 0],
                xy[idx, 1],
                s=46,
                color=GROUP_COLOR[g],
                edgecolor="black",
                lw=0.4,
                zorder=3,
            )
            for i in idx:
                ax.text(
                    xy[i, 0], xy[i, 1] + 14, str(wins[i][1]), fontsize=5.5, ha="center", zorder=4
                )
        handles.append(
            plt.Line2D(
                [],
                [],
                marker="o",
                ls="",
                color=GROUP_COLOR[g],
                mec="black",
                label=f"{GROUP_KO[g]} ({len(idx)})",
            )
        )
    if dataset == "sim":
        handles += [
            plt.Line2D(
                [],
                [],
                marker=FAMILY_MARKERS[fi % len(FAMILY_MARKERS)],
                ls="",
                color="0.6",
                mec="black",
                label=fam,
            )
            for fi, fam in enumerate(families)
        ]
    else:
        handles.append(
            plt.Line2D([], [], color="black", ls=":", label="같은 에피소드의 실패–재파지")
        )
    handles.append(
        plt.Line2D([], [], color="0.55", lw=1.5, label=f"k-NN 엣지 (k={k}), 굵기 ∝ 유사도")
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        fontsize=7.5,
        ncol=4,
        frameon=False,
    )
    ax.set_aspect("equal")
    ax.axis("off")
    kind = "실측" if dataset == "real" else "시뮬 합성"
    fig.suptitle(
        f"행동 구간 그래프 ({kind}): 노드 = 구간, 가까울수록 관절 관계가 닮음", fontsize=12
    )
    _caption(fig, notes)
    _save(fig, out / "fig2_window_graph", written)


def fig_pairs(out, cats, notes, written, title):
    plt = base_fig.plt
    fig = plt.figure(figsize=(9.5, 6.8))
    ax = fig.add_axes([0.1, 0.27, 0.86, 0.63])
    names = list(cats)
    ax.boxplot([cats[n] for n in names], showfliers=False)
    rng = np.random.default_rng(0)
    for i, n in enumerate(names, start=1):
        v = np.asarray(cats[n])
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=4, alpha=0.35, color="0.3")
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels([f"{n}\n(쌍 {len(cats[n])})" for n in names], fontsize=8)
    ax.set_ylabel("유사도")
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(title, fontsize=12)
    _caption(fig, notes)
    _save(fig, out / "fig3_pair_categories", written)


def write_gexf(path, xy, edges, wins, dataset):
    g = nx.Graph()
    for i, w in enumerate(wins):
        grp = w[0]
        unit = str(w[1]) if dataset == "real" else w[1].run_id
        attrs = {"group": grp, "unit": unit, "n_frames": int(w[3])}
        if dataset == "sim":
            attrs |= {"family": w[1].family, "outcome_label": w[1].label}
        c = GROUP_COLOR[grp].lstrip("#")
        g.add_node(f"{grp}:{unit}", label=f"{grp}:{unit}", **attrs)
        g.nodes[f"{grp}:{unit}"]["viz"] = {
            "position": {"x": float(xy[i, 0]), "y": float(xy[i, 1]), "z": 0.0},
            "color": {"r": int(c[0:2], 16), "g": int(c[2:4], 16), "b": int(c[4:6], 16)},
            "size": 8.0,
        }
    ids = list(g.nodes)
    for (i, j), v in edges.items():
        g.add_edge(ids[i], ids[j], weight=float(v), similarity=float(v))
    with open(path, "xb") as f:
        nx.write_gexf(g, f)


def write_csv_rows(path, rows):
    if rows:
        fr.write_csv(path, rows)


# ---- run -------------------------------------------------------------------------------------
def run(config_path, dataset, output_root, command, lockfile):
    if fr.git("status", "--porcelain"):
        raise RuntimeError("working tree has uncommitted changes; commit before the run")
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("window-similarity-config", config)
    pin = config["base_configs"][dataset]
    base = json.loads(fr.pinned(pin, f"{dataset} base config").read_text(encoding="utf-8"))
    validate(BASE_SCHEMA[dataset], base)
    paths = {k: fr.pinned(v, k) for k, v in base["inputs"].items()}
    gc = fr.load_graph_core(base["graph_core"])
    st = base["statistics"]
    min_pairs = config["similarity"]["min_finite_pairs"]
    k = config["graph"]["knn_k"]
    w, c = base["windows"], base["correlation"]
    variants = [("truncate_2s", {"truncate_s": w["truncate_s"]})]
    variants += [(f"detrend_{d}", {"detrend": d}) for d in c["detrend_sensitivity"]]
    variants += [(f"shift_{x:+.1f}s", {"shift_s": x}) for x in w["shift_s"]]
    if dataset == "real":
        ctx, anchors_match, _, _ = fr.prepare(base, paths, gc)
        window_fn = real_windows
    else:
        ctx, errors, _, eligible, _, _ = sfr.prepare(base, paths, gc)
        window_fn = sim_windows
        variants += [("lift_window", {"anchor_phase": w["lift_phase"], "span_s": w["lift_s"]})]
    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{config['run_label']}-{dataset}-{uuid4().hex[:8]}"
    out = Path(output_root) / config["analysis_id"] / run_id
    (out / "gexf").mkdir(parents=True)
    base_fig._font()
    written, tests, sens, loo = [], [], [], []

    def sim_of(wins):
        return similarity_matrix(z_vectors([x[2] for x in wins]), min_pairs)

    wins = window_fn(ctx, {})
    s = sim_of(wins)
    groups = [x[0] for x in wins]
    lengths = [x[3] for x in wins]
    mean_sim = [float(np.nanmean(np.delete(s[i], i))) for i in range(len(wins))]
    edges = knn_edges(s, k)
    xy = classical_mds(s, config["graph"]["layout_radius"])
    knn_desc = {
        f"k_{kk}": same_group_fraction(knn_edges(s, kk), groups)
        for kk in [k, *config["graph"].get("knn_k_sensitivity", [])]
    }
    if dataset == "real":
        p, sec, common, f_idx, r_idx = real_tests(wins, s, st, k)
        p_holm = holm([p["p_p1"], p["p_p2"]])
        sec_holm = holm([sec[g]["p"] for g in sec])
        primary = [
            {
                "test": "P1 failure-state structure ((FF + RR) / 2 - FR, different episodes)",
                "value": p["p1"],
                "p": p["p_p1"],
                "p_holm": p_holm[0],
                "n_episodes": len(common),
            },
            {
                "test": "P2 episode signature (FR same episode - FR different episodes)",
                "value": p["p2"],
                "p": p["p_p2"],
                "p_holm": p_holm[1],
                "n_episodes": len(common),
            },
        ]
        descriptive = {k2: p[k2] for k2 in ("ff", "rr", "fr_cross", "fr_same")}
        secondary = [
            {
                "test": f"{g} within - {g} x normal",
                "value": sec[g]["difference"],
                "p": sec[g]["p"],
                "p_holm": sec_holm[n],
                "n_a": sec[g]["n_a"],
                "n_b": sec[g]["n_b"],
            }
            for n, g in enumerate(sec)
        ]
        for name, variant in variants:
            wv = window_fn(ctx, variant)
            sv = sim_of(wv)
            pv, secv, cv, _, _ = real_tests(wv, sv, st, k)
            sens.append(
                {
                    "variant": name,
                    "n_episodes": len(cv),
                    "p1": pv["p1"],
                    "p_p1": pv["p_p1"],
                    "p2": pv["p2"],
                    "p_p2": pv["p_p2"],
                    "sec_failure_vs_normal": secv["failure_first"]["difference"],
                    "p_sec_failure": secv["failure_first"]["p"],
                    "sec_regrasp_vs_normal": secv["regrasp_first"]["difference"],
                    "p_sec_regrasp": secv["regrasp_first"]["p"],
                }
            )
        # normal reference change: each seeded half of the normal windows
        rng = np.random.default_rng(base["normal"]["half_split_seed"])
        normal_eps = sorted(e for g, e, *_ in wins if g == "normal")
        half = set(rng.choice(normal_eps, size=len(normal_eps) // 2, replace=False).tolist())
        for label, keep_eps in (("normal_half_1", half), ("normal_half_2", set(normal_eps) - half)):
            keep = [i for i, x in enumerate(wins) if x[0] != "normal" or x[1] in keep_eps]
            sub = s[np.ix_(keep, keep)]
            gsub = [groups[i] for i in keep]
            row = {"variant": label}
            for n, (g, short) in enumerate(
                (("failure_first", "failure"), ("regrasp_first", "regrasp"))
            ):
                t = two_group_test(sub, gsub, g, "normal", st["permutations"], st["seed"] + 1 + n)
                row |= {f"sec_{short}_vs_normal": t["difference"], f"p_sec_{short}": t["p"]}
            sens.append(row)
        for drop in range(len(common)):
            keep = [m for m in range(len(common)) if m != drop]
            st_l = paired_state_stats(s, [f_idx[m] for m in keep], [r_idx[m] for m in keep])
            loo.append({"left_out_episode": common[drop], "p1": st_l["p1"], "p2": st_l["p2"]})
        pairs = list(zip(f_idx, r_idx, strict=True))
        cats = {
            "실패-실패\n(다른 에피소드)": offdiag(s[np.ix_(f_idx, f_idx)]),
            "재파지-재파지\n(다른 에피소드)": offdiag(s[np.ix_(r_idx, r_idx)]),
            "실패-재파지\n(다른 에피소드)": offdiag(s[np.ix_(f_idx, r_idx)]),
            "실패-재파지\n(같은 에피소드)": np.diag(s[np.ix_(f_idx, r_idx)]),
        }
        ni = [i for i, g in enumerate(groups) if g == "normal"]
        fi = [i for i, g in enumerate(groups) if g == "failure_first"]
        cats["정상-정상"] = offdiag(s[np.ix_(ni, ni)])
        cats["실패-정상"] = s[np.ix_(fi, ni)].ravel()
        cats = {n: v[np.isfinite(v)] for n, v in cats.items()}
        p_text = (
            f"P1 상태 구조 {p['p1']:+.3f} (Holm p {fmt_p(p_holm[0], st)}), "
            f"P2 에피소드 고유성 {p['p2']:+.3f} (Holm p {fmt_p(p_holm[1], st)}), "
            f"짝 에피소드 {len(common)}개"
        )
        data_note = (
            "실패 구간이 항상 재파지보다 먼저 옴(순서 교란). 정상 대비는 세션 차이가 섞인 보조 비교"
        )
        tests.append(
            ("closure anchors equal those of failure-apply v2", anchors_match, "cross-check")
        )
        tests.append(("paired episodes >= 5", len(common) >= 5, str(len(common))))
    else:
        p1, p2 = sim_tests(wins, s, eligible, st)
        p_holm = holm([p1["p"], p2["p"]])
        primary = [
            {
                "test": "P1 within-family label structure (same label - cross label)",
                "value": p1["difference"],
                "p": p1["p"],
                "p_holm": p_holm[0],
                "families": ", ".join(sorted(eligible)),
            },
            {
                "test": "P2 family signature (same family - cross family, all runs)",
                "value": p2["difference"],
                "p": p2["p"],
                "p_holm": p_holm[1],
                "families": "all",
            },
        ]
        descriptive, secondary = {}, []
        for name, variant in variants:
            wv = window_fn(ctx, variant)
            q1, q2 = sim_tests(wv, sim_of(wv), eligible, st)
            sens.append(
                {
                    "variant": name,
                    "n_runs": len(wv),
                    "p1": q1["difference"],
                    "p_p1": q1["p"],
                    "p2": q2["difference"],
                    "p_p2": q2["p"],
                }
            )
        fam = np.array([x[1].family for x in wins])
        is_fail = np.array([g == "failure" for g in groups])
        for drop in sorted(eligible):
            keep = np.flatnonzero(np.isin(fam, [f for f in eligible if f != drop]))
            t = stratified_label_test(
                s[np.ix_(keep, keep)], is_fail[keep], fam[keep], st["permutations"], st["seed"]
            )
            loo.append({"left_out_family": drop, "p1": t["difference"], "p_p1": t["p"]})
        pairs = []
        same_fam = fam[:, None] == fam[None, :]
        same_lab = is_fail[:, None] == is_fail[None, :]
        off = ~np.eye(len(wins), dtype=bool)
        elig = np.isin(fam, list(eligible))
        both = elig[:, None] & elig[None, :]
        cats = {
            "같은 계열·같은 라벨": s[same_fam & same_lab & off & both],
            "같은 계열·다른 라벨": s[same_fam & ~same_lab & both],
            "다른 계열": s[~same_fam],
        }
        cats = {n: v[np.isfinite(v)] for n, v in cats.items()}
        p_text = (
            f"P1 계열 안 라벨 구조 {p1['difference']:+.4f} (Holm p {fmt_p(p_holm[0], st)}), "
            f"P2 계열 고유성 {p2['difference']:+.4f} (Holm p {fmt_p(p_holm[1], st)})"
        )
        data_note = (
            "합성 데이터(SIM_FAILURE/SIM_SUCCESS), 팔은 스크립트 IK. "
            "라벨이 섭동 크기와 겹칠 수 있음"
        )
        tests.append(("no simulation run with an error", not errors, f"{len(errors)} errors"))
        tests.append(
            ("at least 3 eligible families", len(eligible) >= 3, ", ".join(sorted(eligible)))
        )
    tests.append(
        (
            "every window has a finite similarity to all others",
            bool(np.isfinite(s).all()),
            f"{len(wins)} windows",
        )
    )
    length_rho = spearman(lengths, mean_sim)
    notes = [
        p_text,
        f"{COMMON_NOTE}. {data_note}. "
        "유사도 = 두 구간의 406쌍 Fisher z 사이 Pearson r. 원인은 미확정",
    ]
    fig_matrix(out, s, wins, dataset, notes, written)
    graph_notes = [
        "좌표 = 상관 거리 √(2(1-유사도))의 고전 MDS(결정적, 힘 레이아웃 없음). "
        "같은 그룹끼리 잇는 k-NN 엣지 비율 "
        + ", ".join(f"{a} {b:.2f}" for a, b in knn_desc.items()),
        *notes,
    ]
    fig_graph(out, xy, edges, wins, dataset, k, pairs, graph_notes, written)
    fig_pairs(out, cats, notes, written, "관절 관계 그래프 유사도: 구간 쌍 종류별")
    write_gexf(out / "gexf" / "window_graph.gexf", xy, edges, wins, dataset)
    gx = nx.read_gexf(out / "gexf" / "window_graph.gexf")
    tests.append(
        (
            "GEXF parses with every window as a node",
            gx.number_of_nodes() == len(wins),
            f"{gx.number_of_nodes()} nodes, {gx.number_of_edges()} edges",
        )
    )

    units = (
        [
            {"group": x[0], "unit": str(x[1]), "n_frames": x[3], "mean_similarity": mean_sim[i]}
            for i, x in enumerate(wins)
        ]
        if dataset == "real"
        else [
            {
                "group": x[0],
                "unit": x[1].run_id,
                "family": x[1].family,
                "label": x[1].label,
                "n_frames": x[3],
                "mean_similarity": mean_sim[i],
            }
            for i, x in enumerate(wins)
        ]
    )
    write_csv_rows(out / "windows.csv", units)
    write_csv_rows(out / "primary.csv", primary)
    write_csv_rows(out / "secondary.csv", secondary)
    write_csv_rows(out / "sensitivity.csv", sens)
    write_csv_rows(out / "leave_one_out.csv", loo)
    np.save(out / "similarity_matrix.npy", s)
    summary = {
        "status": config["status"],
        "dataset": dataset,
        "n_windows": len(wins),
        "windows_per_group": {g: groups.count(g) for g in dict.fromkeys(groups)},
        "primary": primary,
        "descriptive": descriptive,
        "secondary": secondary,
        "knn_same_group_fraction": knn_desc,
        "length_vs_mean_similarity_spearman": length_rho,
        "comparisons": {
            "primary": len(primary),
            "secondary": len(secondary),
            "sensitivity_rows": len(sens),
            "leave_one_out_rows": len(loo),
        },
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    generated = [
        {"path": str(f), "sha256": fr.sha256(f)} for f in sorted(out.rglob("*")) if f.is_file()
    ]
    rec = {
        "schema_version": "0.1.0",
        "analysis_id": config["analysis_id"],
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": fr.git("rev-parse", "--verify", "HEAD"),
        "data_category": DATA_CATEGORY[dataset],
        "inputs": [
            {"source": pin["path"], "version": f"{dataset}_base_config", "sha256": pin["sha256"]}
        ]
        + [
            {"source": v["path"], "version": kk, "sha256": v["sha256"]}
            for kk, v in base["inputs"].items()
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
            "summary": "EXPLORATORY (before profile agreement), "
            f"{dataset} window-similarity graph: "
            + "; ".join(f"{r['test'].split(' (')[0]} Holm p {r['p_holm']:.4f}" for r in primary),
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
