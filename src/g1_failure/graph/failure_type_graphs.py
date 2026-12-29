"""A04 exploratory: joint-relation graphs by failure type (real and simulated, separate runs).

Real: the type of an episode is the video-judged manner of its first failure attempt, grouped as
fixed in the config (NO_REACH vs CONTACT). Simulation: every failure label is a type, compared with
SUCCESS inside the perturbation families where both occur. Global graph features, window
similarity structure by type, type group graphs (figures, GEXF), and in the simulation run a
descriptive correspondence matrix between real type group graphs and simulation label group graphs.
See configs/a04_failure_type_graphs_exploratory.json.
"""

import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from g1_failure.graph import failure_relation_figures as base_fig
from g1_failure.graph import failure_relations as fr
from g1_failure.graph import graph_feature_analysis as gfa
from g1_failure.graph import graph_feature_viz as gviz
from g1_failure.graph import graph_features as gf
from g1_failure.graph import sim_failure_relations as sfr
from g1_failure.graph import window_similarity as ws
from g1_failure.validation import validate

BASE_SCHEMA = {"real": "failure-relations-config", "sim": "sim-failure-relations-config"}
DATA_CATEGORY = {"real": "REAL_G1_FAILURE", "sim": "SIM_FAILURE"}
GLOBALS = list(gf.GLOBAL_FEATURES)
COMMON_NOTE = "프로필 합의 전 탐색 결과"


# ---- pure helpers (tested on synthetic data) --------------------------------------------------
def type_groups(codes, groups):
    """{unit: group name} from {unit: code} and {group: [codes]}; units with other codes dropped."""
    lookup = {c: g for g, cs in groups.items() for c in cs}
    return {u: lookup[c] for u, c in codes.items() if c in lookup}


def type_structure(s, types, strata=None):
    """Same-type minus cross-type mean similarity; with strata, computed inside each stratum and
    averaged with weights = number of units in the stratum (strata with < 2 types skipped)."""
    types = np.asarray(types)
    strata = np.zeros(len(types)) if strata is None else np.asarray(strata)
    num = den = 0.0
    for st in np.unique(strata):
        idx = np.flatnonzero(strata == st)
        if len(set(types[idx])) < 2:
            continue
        sub, t = s[np.ix_(idx, idx)], types[idx]
        same = t[:, None] == t[None, :]
        off = ~np.eye(len(idx), dtype=bool)
        val = float(np.nanmean(sub[same & off]) - np.nanmean(sub[~same]))
        num += len(idx) * val
        den += len(idx)
    return num / den if den else float("nan")


def type_structure_test(s, types, strata, n_perm, seed):
    """type_structure with type labels permuted (within stratum when strata is given)."""
    types = np.asarray(types)
    strata_arr = np.zeros(len(types)) if strata is None else np.asarray(strata)
    obs = type_structure(s, types, strata)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        perm = types.copy()
        for st in np.unique(strata_arr):
            idx = np.flatnonzero(strata_arr == st)
            perm[idx] = rng.permutation(perm[idx])
        null.append(type_structure(s, perm, strata))
    null = np.asarray(null)
    p = float((1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (n_perm + 1))
    return {"difference": obs, "p": p}


def sim_type_families(runs, success, kind, m):
    """Families with >= m runs of label `kind` and >= m SUCCESS runs."""
    out = []
    for fam in sorted({r.family for r in runs}):
        labs = [r.label for r in runs if r.family == fam]
        if labs.count(kind) >= m and labs.count(success) >= m:
            out.append(fam)
    return out


def multi_type_families(runs, success, m):
    """{family: [failure labels with >= m runs]} for families holding >= 2 such labels."""
    out = {}
    for fam in sorted({r.family for r in runs}):
        labs = [r.label for r in runs if r.family == fam and r.label != success]
        kinds = sorted(k for k in set(labs) if labs.count(k) >= m)
        if len(kinds) >= 2:
            out[fam] = kinds
    return out


def upper_spearman(a, b):
    iu = np.triu_indices(a.shape[0], k=1)
    return ws.spearman(a[iu], b[iu])


def group_r(rs):
    """Group graph: tanh of the Fisher z mean (equal window weights)."""
    return np.tanh(gfa.nanmean_z(rs))


# ---- real ------------------------------------------------------------------------------------
def real_types(ctx, axis):
    """{episode: code} of the first failure attempt (the failure_first window's attempt)."""
    out = {}
    for e, segs in ctx.segments.items():
        first = next((s for s in segs if s.kind == "failure_attempt"), None)
        if first is not None:
            out[e] = first.codes[axis]
    return out


def real_analysis(ctx, variant, cfg, st, gc, min_pairs):
    feats, res = gfa.real_features(ctx, variant)
    codes = real_types(ctx, cfg["axis"])
    tg = type_groups(codes, cfg["groups"])
    ff, rg = feats["failure_first"], feats["regrasp_first"]
    r1, diffs = [], {}
    for k, g in enumerate(cfg["groups"]):
        eps = sorted(e for e in ff if tg.get(e) == g and e in rg)
        if len(eps) < cfg["min_paired_episodes"]:
            continue
        rows, common = gfa.paired_table(
            {e: ff[e] for e in eps}, {e: rg[e] for e in eps}, GLOBALS, st, gc, seed_offset=10 + k
        )
        for row in rows:
            row["contrast"] = f"{g}: failure_first - regrasp_first (paired)"
            row["type"] = g
        r1 += rows
        diffs[g] = {e: {n: ff[e][n] - rg[e][n] for n in GLOBALS} for e in common}
    r2 = []
    names = list(diffs)
    if len(names) == 2:
        r2 = gfa.two_sample_rows(
            diffs[names[0]],
            diffs[names[1]],
            f"{names[0]} - {names[1]} of (failure_first - regrasp_first)",
            GLOBALS,
            st,
            gc,
        )
    # R3: type structure of the failure windows; R3c: regrasp windows by episode type (control)
    r3 = {}
    for group, label in (("failure_first", "R3 failure windows"), ("regrasp_first", "R3c regrasp")):
        eps = sorted(e for e in res[group]["r"] if e in tg)
        s = ws.similarity_matrix(ws.z_vectors([res[group]["r"][e] for e in eps]), min_pairs)
        t = type_structure_test(s, [tg[e] for e in eps], None, st["permutations"], st["seed"] + 5)
        r3[label] = t | {"n_windows": len(eps), "s": s, "types": [tg[e] for e in eps]}
    return feats, res, codes, tg, r1, r2, r3


def real_descriptive(feats, codes):
    """Per manner code: n of failure windows / pairs and the mean paired difference."""
    ff, rg = feats["failure_first"], feats["regrasp_first"]
    rows = []
    for code in sorted(set(codes.values())):
        eps = [e for e in ff if codes.get(e) == code]
        pair = [e for e in eps if e in rg]
        row = {"manner": code, "n_failure_windows": len(eps), "n_paired": len(pair)}
        for n in GLOBALS:
            row[f"{n}_paired_difference"] = (
                float(np.nanmean([ff[e][n] - rg[e][n] for e in pair])) if pair else None
            )
        rows.append(row)
    return rows


# ---- simulation ------------------------------------------------------------------------------
def sim_analysis(ctx, variant, cfg, st, gc, min_pairs, families_override=None):
    feats, res = gfa.sim_features(ctx, variant)
    m = cfg["min_runs_per_cell"]
    runs = [r for r in ctx.runs if r.run_id in feats]
    kinds = sorted({r.label for r in runs if r.label != ctx.success})
    s1, used = [], {}
    for k, kind in enumerate(kinds):
        fams = sim_type_families(runs, ctx.success, kind, m)
        if families_override is not None:
            fams = [f for f in fams if f in families_override]
        if not fams:
            continue
        sub = SimpleNamespace(
            runs=[r for r in runs if r.label in (kind, ctx.success)], success=ctx.success
        )
        rows = gfa.stratified_table(sub, feats, GLOBALS, fams, st, gc, seed_offset=20 + k)
        for row in rows:
            row["contrast"] = f"{kind} - SUCCESS (within family)"
            row["type"] = kind
            row["families"] = ", ".join(fams)
        s1 += rows
        used[kind] = fams
    mt = multi_type_families(runs, ctx.success, m)
    if families_override is not None:
        mt = {f: v for f, v in mt.items() if f in families_override}
    keep = [r for r in runs if r.family in mt and r.label in mt[r.family]]
    s2 = {"families": mt, "n_runs": len(keep)}
    if len(mt) >= 1:
        s = ws.similarity_matrix(ws.z_vectors([res["r"][r.run_id] for r in keep]), min_pairs)
        s2 |= type_structure_test(
            s, [r.label for r in keep], [r.family for r in keep], st["permutations"], st["seed"] + 6
        )
        s2["s"], s2["types"], s2["strata"] = s, [r.label for r in keep], [r.family for r in keep]
    return feats, res, kinds, s1, used, s2


# ---- figures ---------------------------------------------------------------------------------
def _caption(fig, lines, width=None):
    import textwrap

    width = width or max(60, int(fig.get_figwidth() * 13))
    wrapped = [w for line in lines for w in textwrap.wrap(line, width)]
    fig.text(0.5, 0.01, "\n".join(wrapped), ha="center", va="bottom", fontsize=8.5, linespacing=1.6)


def _save(fig, stem, written):
    for ext in ("png", "svg"):
        p = stem.with_suffix(f".{ext}")
        with open(p, "xb") as f:
            fig.savefig(f, format=ext, dpi=300 if ext == "png" else None)
        written.append(p)
    base_fig.plt.close(fig)


def fig_type_graphs(out, gexf_paths, titles, notes, written, stem="fig1_type_graphs"):
    plt = base_fig.plt
    graphs = [gviz.read(p) for p in gexf_paths]
    w_max = max(abs(d["r"]) for g, _, _ in graphs for *_, d in g.edges(data=True))
    n = len(graphs)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(4.2 * cols, 4.4 * rows + 1.6))
    h = (1 - 0.24) / rows
    for k, ((g, pos, color), title) in enumerate(zip(graphs, titles, strict=True)):
        r, c = divmod(k, cols)
        ax = fig.add_axes([c / cols + 0.005, 1 - 0.12 - (r + 1) * h, 1 / cols - 0.01, h - 0.04])
        ax.set_title(title, fontsize=9)
        for u, v, d in sorted(g.edges(data=True), key=lambda e: abs(e[2]["r"])):
            t = abs(d["r"]) / w_max
            ax.plot(
                *zip(pos[u], pos[v], strict=True),
                lw=0.1 + 2.0 * t,
                alpha=0.04 + 0.8 * t,
                color=gviz.POS_COLOR if d["r"] > 0 else gviz.NEG_COLOR,
                zorder=1,
            )
        gviz._nodes(ax, g, pos, color, size={x: 18 for x in g.nodes}, labels=False)
    fig.suptitle(
        f"실패 유형별 관절 관계 집단 그래프 (|r|, 모든 그림 같은 척도, 최대 {w_max:.2f}; "
        "빨강 r > 0, 파랑 r < 0; 노드 색 = 부위)",
        fontsize=11,
    )
    gviz._region_legend(fig, graphs[0][0], graphs[0][2])
    _caption(fig, notes)
    _save(fig, out / stem, written)
    return w_max


def fig_contrast_heatmap(out, blocks, notes, written, title):
    """blocks: [(row label, [rows of one table])]; cell = sign(diff) * -log10(p), Holm marks."""
    plt = base_fig.plt
    labels = [b[0] for b in blocks]
    m = np.full((len(blocks), len(GLOBALS)), np.nan)
    marks = [["" for _ in GLOBALS] for _ in blocks]
    for i, (_, rows) in enumerate(blocks):
        by = {r["feature"]: r for r in rows}
        for j, n in enumerate(GLOBALS):
            if n in by:
                r = by[n]
                m[i, j] = np.sign(r["difference"]) * -np.log10(max(r["p"], 1e-12))
                marks[i][j] = "*" if r.get("p_holm", 1) < 0.05 else ("+" if r["p"] < 0.05 else "")
    fig = plt.figure(figsize=(11, 1.2 + 0.55 * len(blocks) + 1.6))
    ax = fig.add_axes([0.36, 0.3, 0.52, 0.58])
    lim = max(2.0, np.nanmax(np.abs(m)) if np.isfinite(m).any() else 2.0)
    im = ax.imshow(m, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(len(blocks)):
        for j in range(len(GLOBALS)):
            if np.isfinite(m[i, j]):
                ax.text(j, i, f"{m[i, j]:+.1f}{marks[i][j]}", ha="center", va="center", fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xticks(range(len(GLOBALS)))
    ax.set_xticklabels([gviz_feature(n) for n in GLOBALS], fontsize=8, rotation=20, ha="right")
    cax = fig.add_axes([0.9, 0.3, 0.015, 0.58])
    fig.colorbar(im, cax=cax, label="부호 × -log10(p) (양수: 앞 집단이 큼)")
    fig.suptitle(title, fontsize=11)
    _caption(fig, ["* Holm p < 0.05 (표마다 전체 지표 6개), + 보정 전 p < 0.05", *notes])
    _save(fig, out / "fig2_type_contrasts", written)


def gviz_feature(n):
    from g1_failure.graph import graph_feature_figures as gff

    return gff.GLOBAL_KO.get(n, n)


def fig_type_similarity(out, panels, notes, written):
    """panels: [(title, s, types, strata or None, result)] -> same-type vs cross-type boxes."""
    plt = base_fig.plt
    fig = plt.figure(figsize=(max(7.5, 5.0 * len(panels) + 1), 7.0))
    for k, (title, s, types, strata, res) in enumerate(panels):
        ax = fig.add_axes([0.1 / len(panels) + k / len(panels), 0.3, 0.85 / len(panels), 0.5])
        types = np.asarray(types)
        strata = np.zeros(len(types)) if strata is None else np.asarray(strata)
        same = (types[:, None] == types[None, :]) & (strata[:, None] == strata[None, :])
        cross = (types[:, None] != types[None, :]) & (strata[:, None] == strata[None, :])
        iu = np.triu(np.ones_like(s, dtype=bool), k=1)
        vals = [s[same & iu], s[cross & iu]]
        vals = [v[np.isfinite(v)] for v in vals]
        ax.boxplot(vals, showfliers=False)
        rng = np.random.default_rng(0)
        for i, v in enumerate(vals, start=1):
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=4, alpha=0.3, color="0.3")
        ax.set_xticks([1, 2])
        ax.set_xticklabels([f"같은 유형\n(쌍 {len(vals[0])})", f"다른 유형\n(쌍 {len(vals[1])})"])
        import textwrap

        head = "\n".join(textwrap.wrap(title, 45))
        ax.set_title(f"{head}\n차이 {res['difference']:+.3f}, p {res['p']:.4f}", fontsize=9)
        ax.set_ylabel("구간 유사도")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("실패 유형이 같으면 관절 관계 그래프가 더 닮는가", fontsize=11)
    _caption(fig, notes)
    _save(fig, out / "fig3_type_similarity", written)


def fig_correspondence(out, mat, p_bh, row_labels, col_labels, notes, written):
    plt = base_fig.plt
    fig = plt.figure(figsize=(1.6 + 0.95 * len(col_labels), 1.6 + 0.6 * len(row_labels) + 1.6))
    ax = fig.add_axes([0.24, 0.3, 0.64, 0.58])
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            mark = "*" if p_bh[i, j] < 0.05 else ""
            ax.text(j, i, f"{mat[i, j]:+.2f}{mark}", ha="center", va="center", fontsize=8)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=8, rotation=30, ha="right")
    cax = fig.add_axes([0.9, 0.3, 0.015, 0.58])
    fig.colorbar(im, cax=cax, label="Spearman (406쌍)")
    fig.suptitle("실측 유형 집단 그래프 대 시뮬 라벨 집단 그래프 (기술 통계)", fontsize=11)
    _caption(fig, ["* Mantel 노드 순열 p의 BH q < 0.05", *notes])
    _save(fig, out / "fig4_real_sim_correspondence", written)


# ---- run -------------------------------------------------------------------------------------
def _load(config, dataset):
    pin = config["base_configs"][dataset]
    base = json.loads(fr.pinned(pin, f"{dataset} base config").read_text(encoding="utf-8"))
    validate(BASE_SCHEMA[dataset], base)
    paths = {k: fr.pinned(v, k) for k, v in base["inputs"].items()}
    return pin, base, paths


def _variants(base, dataset):
    w, c = base["windows"], base["correlation"]
    out = [("truncate_2s", {"truncate_s": w["truncate_s"]})]
    out += [(f"detrend_{d}", {"detrend": d}) for d in c["detrend_sensitivity"]]
    out += [(f"shift_{x:+.1f}s", {"shift_s": x}) for x in w["shift_s"]]
    if dataset == "sim":
        out += [("lift_window", {"anchor_phase": w["lift_phase"], "span_s": w["lift_s"]})]
    return out


def _sens_rows(name, tables, structure):
    rows = []
    for r in tables:
        rows.append(
            {
                "variant": name,
                "test": r["contrast"],
                "feature": r["feature"],
                "difference": r["difference"],
                "p": r["p"],
                "p_holm": r.get("p_holm"),
            }
        )
    for label, res in structure.items():
        if "p" in res:
            rows.append(
                {
                    "variant": name,
                    "test": label,
                    "feature": "type_structure",
                    "difference": res["difference"],
                    "p": res["p"],
                    "p_holm": None,
                }
            )
    return rows


def run(config_path, dataset, output_root, command, lockfile):
    if fr.git("status", "--porcelain"):
        raise RuntimeError("working tree has uncommitted changes; commit before the run")
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("failure-type-graphs-config", config)
    pin, base, paths = _load(config, dataset)
    gc = fr.load_graph_core(base["graph_core"])
    st = base["statistics"]
    min_pairs = config["similarity"]["min_finite_pairs"]
    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{config['run_label']}-{dataset}-{uuid4().hex[:8]}"
    out = Path(output_root) / config["analysis_id"] / run_id
    (out / "gexf").mkdir(parents=True)
    base_fig._font()
    written, tests, sens, loo, extra_inputs = [], [], [], [], []
    radius = config["graph"]["layout_radius"]
    summary = {"status": config["status"], "dataset": dataset}

    if dataset == "real":
        ctx, anchors_match, _, _ = fr.prepare(base, paths, gc)
        cfg = config["real_types"]
        feats, res, codes, tg, r1, r2, r3 = real_analysis(ctx, {}, cfg, st, gc, min_pairs)
        r4 = []
        for g in cfg["groups"]:
            fa = {e: f for e, f in feats["failure_first"].items() if tg.get(e) == g}
            r4 += gfa.two_sample_rows(
                fa, feats["normal"], f"{g} failure_first - normal", GLOBALS, st, gc
            )
        for name, variant in _variants(base, dataset):
            _, _, _, _, v1, v2, v3 = real_analysis(ctx, variant, cfg, st, gc, min_pairs)
            sens += _sens_rows(name, v1 + v2, v3)
        rng = np.random.default_rng(base["normal"]["half_split_seed"])
        neps = sorted(feats["normal"])
        half = set(rng.choice(neps, size=len(neps) // 2, replace=False).tolist())
        for label, keep in (("normal_half_1", half), ("normal_half_2", set(neps) - half)):
            for g in cfg["groups"]:
                fa = {e: f for e, f in feats["failure_first"].items() if tg.get(e) == g}
                rows = gfa.two_sample_rows(
                    fa,
                    {e: feats["normal"][e] for e in keep},
                    f"{g} failure_first - normal",
                    GLOBALS,
                    st,
                    gc,
                )
                sens += _sens_rows(label, rows, {})
        ff, rg = feats["failure_first"], feats["regrasp_first"]
        for g in cfg["groups"]:
            eps = sorted(e for e in ff if tg.get(e) == g and e in rg)
            for n in GLOBALS:
                full = float(np.nanmean([ff[e][n] - rg[e][n] for e in eps]))
                drops = [
                    float(np.nanmean([ff[e][n] - rg[e][n] for e in eps if e != x])) for x in eps
                ]
                loo.append(
                    {
                        "type": g,
                        "feature": n,
                        "difference_full": full,
                        "difference_min": min(drops),
                        "difference_max": max(drops),
                        "sign_changes": int(sum(np.sign(d) != np.sign(full) for d in drops)),
                    }
                )
        descriptive = real_descriptive(feats, codes)
        # type group graphs
        groups_r = {}
        for g in cfg["groups"]:
            rs = [r for e, r in res["failure_first"]["r"].items() if tg.get(e) == g]
            groups_r[f"real_{g}_failure_first"] = (group_r(rs), len(rs))
        groups_r["real_regrasp_first"] = (
            group_r(list(res["regrasp_first"]["r"].values())),
            len(res["regrasp_first"]["r"]),
        )
        groups_r["real_normal"] = (
            group_r(list(res["normal"]["r"].values())),
            len(res["normal"]["r"]),
        )
        blocks = [(f"실측 {r['type']}: 실패 - 재파지 (짝 {r['n_units']})", [r]) for r in r1]
        blocks = _merge_blocks(blocks)
        if r2:
            blocks.append(("실측 유형 차이: NO_REACH - CONTACT\n(실패 - 재파지 차이끼리)", r2))
        blocks += _merge_blocks(
            [(f"실측 {r['contrast'].split(' ')[0]} 실패 - 정상 (보조)", [r]) for r in r4]
        )
        structure_panels = [
            (
                "실측 실패 구간 (NO_REACH/CONTACT)",
                r3["R3 failure windows"]["s"],
                r3["R3 failure windows"]["types"],
                None,
                r3["R3 failure windows"],
            ),
            (
                "대조: 같은 에피소드의 재파지 구간",
                r3["R3c regrasp"]["s"],
                r3["R3c regrasp"]["types"],
                None,
                r3["R3c regrasp"],
            ),
        ]
        data_note = (
            "실측 유형 = 첫 실패 시도의 영상 판정 manner. 실패 구간이 항상 재파지보다 먼저 옴. "
            "정상 대비는 세션 차이가 섞인 보조 비교"
        )
        primary_tables = {"R1": r1, "R2": r2}
        secondary_tables = {"R4": r4}
        structure = {
            k: {kk: v[kk] for kk in ("difference", "p", "n_windows")} for k, v in r3.items()
        }
        summary |= {
            "type_counts_failure_windows": {
                g: sum(1 for e in feats["failure_first"] if tg.get(e) == g) for g in cfg["groups"]
            },
            "type_counts_paired": {
                g: sum(1 for e in ff if tg.get(e) == g and e in rg) for g in cfg["groups"]
            },
        }
        tests.append(
            ("closure anchors equal those of failure-apply v2", anchors_match, "cross-check")
        )
        tests.append(
            (
                "every grouped type has >= min paired episodes",
                all(
                    v >= cfg["min_paired_episodes"] for v in summary["type_counts_paired"].values()
                ),
                json.dumps(summary["type_counts_paired"]),
            )
        )
        ctx_main = ctx
    else:
        ctx, errors, _, eligible, _, _ = sfr.prepare(base, paths, gc)
        cfg = config["sim_types"]
        feats, res, kinds, s1, used, s2 = sim_analysis(ctx, {}, cfg, st, gc, min_pairs)
        nominal_ok = {
            r.run_id: feats[r.run_id]
            for r in ctx.runs
            if r.run_id in feats
            and r.label == ctx.success
            and r.family == base["sim"]["reference_family"]
        }
        s3 = []
        for kind in kinds:
            fa = {
                r.run_id: feats[r.run_id] for r in ctx.runs if r.run_id in feats and r.label == kind
            }
            s3 += gfa.two_sample_rows(fa, nominal_ok, f"{kind} - nominal SUCCESS", GLOBALS, st, gc)
        for name, variant in _variants(base, dataset):
            _, _, _, v1, _, v2 = sim_analysis(ctx, variant, cfg, st, gc, min_pairs)
            sens += _sens_rows(name, v1, {"S2 type structure": v2})
        all_fams = sorted({f for fs in used.values() for f in fs} | set(s2["families"]))
        for drop in all_fams:
            keep = [f for f in sorted({r.family for r in ctx.runs}) if f != drop]
            _, _, _, v1, _, v2 = sim_analysis(
                ctx, {}, cfg, st, gc, min_pairs, families_override=keep
            )
            sens += _sens_rows(f"leave_out_family_{drop}", v1, {"S2 type structure": v2})
        descriptive = [
            {
                "label": k,
                "n_runs": sum(1 for r in ctx.runs if r.label == k),
                "within_family_contrast_families": ", ".join(used.get(k, []))
                or "none (secondary only)",
            }
            for k in kinds
        ]
        groups_r = {}
        for k in [ctx.success, *kinds]:
            rs = [res["r"][r.run_id] for r in ctx.runs if r.run_id in res["r"] and r.label == k]
            groups_r[f"sim_{k}"] = (group_r(rs), len(rs))
        blocks = _merge_blocks(
            [(f"시뮬 {r['type']} - 성공 (계열 안: {r['families']})", [r]) for r in s1]
        )
        blocks += _merge_blocks(
            [(f"시뮬 {r['contrast'].split(' ')[0]} - nominal 성공 (보조)", [r]) for r in s3]
        )
        structure_panels = (
            [
                (
                    "시뮬 실패 run (계열 안, " + ", ".join(s2["families"]) + ")",
                    s2["s"],
                    s2["types"],
                    s2["strata"],
                    s2,
                )
            ]
            if "s" in s2
            else []
        )
        data_note = (
            "합성 데이터(SIM_FAILURE/SIM_SUCCESS), 팔은 스크립트 IK. "
            "유형이 섭동 계열과 묶여 있어 계열 안 비교만 주 결과"
        )
        primary_tables = {"S1": s1}
        secondary_tables = {"S3": s3}
        structure = {
            "S2 type structure": {k: s2[k] for k in ("difference", "p", "n_runs") if k in s2}
            | {"families": s2["families"]}
        }
        summary |= {"within_family_families": used}
        tests.append(("no simulation run with an error", not errors, f"{len(errors)} errors"))
        tests.append(
            ("at least one type with a within-family contrast", bool(used), ", ".join(used))
        )
        ctx_main = ctx

        # correspondence with the real type group graphs (descriptive; not pooled)
        rpin, rbase, rpaths = _load(config, "real")
        rgc = fr.load_graph_core(rbase["graph_core"])
        rctx, _, _, _ = fr.prepare(rbase, rpaths, rgc)
        rres = fr.compute_variant(rctx, {})
        rtg = type_groups(
            real_types(rctx, config["real_types"]["axis"]), config["real_types"]["groups"]
        )
        real_groups = {}
        for g in config["real_types"]["groups"]:
            rs = [r for e, r in rres["failure_first"]["r"].items() if rtg.get(e) == g]
            real_groups[f"실측 {g} 실패"] = group_r(rs)
        real_groups["실측 재파지"] = group_r(list(rres["regrasp_first"]["r"].values()))
        real_groups["실측 정상"] = group_r(list(rres["normal"]["r"].values()))
        assert list(rctx.joint_ids) == list(ctx.joint_ids), "joint order differs"
        cols = list(groups_r)
        mat = np.zeros((len(real_groups), len(cols)))
        pm = np.zeros_like(mat)
        corr_rows = []
        for i, (rn, ra) in enumerate(real_groups.items()):
            for j, cn in enumerate(cols):
                rho, p = sfr.mantel(
                    ra,
                    groups_r[cn][0],
                    config["correspondence"]["mantel_permutations"],
                    st["seed"] + 31 * i + j,
                )
                mat[i, j], pm[i, j] = rho, p
                corr_rows.append(
                    {"real_group": rn, "sim_group": cn, "spearman": rho, "mantel_p": p}
                )
        q = np.asarray(gc["stats"].benjamini_hochberg(pm.ravel().tolist())).reshape(pm.shape)
        for row, qq in zip(corr_rows, q.ravel(), strict=True):
            row["q_bh"] = float(qq)
        fr.write_csv(out / "real_sim_correspondence.csv", corr_rows)
        fig_correspondence(
            out,
            mat,
            q,
            list(real_groups),
            [c.removeprefix("sim_") for c in cols],
            [
                f"{COMMON_NOTE}. 두 데이터는 섞지 않고 집단 그래프만 비교. 대응 칸 수 "
                f"{mat.size}. 원인은 미확정"
            ],
            written,
        )
        extra_inputs = [
            {"source": rpin["path"], "version": "real_base_config", "sha256": rpin["sha256"]}
        ]
        extra_inputs += [
            {"source": v["path"], "version": f"real_{k}", "sha256": v["sha256"]}
            for k, v in rbase["inputs"].items()
        ]
        summary["correspondence"] = corr_rows

    # group graph GEXF and the type-graph figure
    gexf_paths, titles = [], []
    for name, (r, n) in groups_r.items():
        path = out / "gexf" / f"{name}.gexf"
        gfa.group_graph_gexf(
            path, f"{name}: |r| group graph (EXPLORATORY)", ctx_main, r, 0.0, radius
        )
        gexf_paths.append(path)
        titles.append(f"{name.removeprefix('real_').removeprefix('sim_')} (구간 {n})")
    notes = [f"{COMMON_NOTE}. {data_note}. 원인은 미확정"]
    w_max = fig_type_graphs(out, gexf_paths, titles, notes, written)
    fig_contrast_heatmap(out, blocks, notes, written, "실패 유형별 전체 그래프 지표 차이")
    if structure_panels:
        fig_type_similarity(out, structure_panels, notes, written)

    def flat(tables):
        return [r for rows in tables.values() for r in rows]

    fr.write_csv(out / "primary.csv", flat(primary_tables))
    fr.write_csv(out / "secondary.csv", flat(secondary_tables))
    fr.write_csv(
        out / "type_structure.csv",
        [
            {"test": k}
            | {kk: (json.dumps(vv) if isinstance(vv, dict) else vv) for kk, vv in v.items()}
            for k, v in structure.items()
        ],
    )
    fr.write_csv(out / "sensitivity.csv", sens)
    fr.write_csv(out / "leave_one_out.csv", loo)
    fr.write_csv(out / "descriptive_types.csv", descriptive)
    import networkx as nx

    n_ok = sum(nx.read_gexf(p).number_of_nodes() == len(ctx_main.joint_ids) for p in gexf_paths)
    tests.append(
        ("GEXF files parse with every joint", n_ok == len(gexf_paths), f"{n_ok}/{len(gexf_paths)}")
    )
    alpha = st["alpha"]
    prim = flat(primary_tables)
    summary |= {
        "primary_holm_below_alpha": [
            f"{r['contrast']}: {r['feature']}" for r in prim if r.get("p_holm", 1) < alpha
        ],
        "secondary_holm_below_alpha": [
            f"{r['contrast']}: {r['feature']}"
            for r in flat(secondary_tables)
            if r.get("p_holm", 1) < alpha
        ],
        "type_structure": structure,
        "group_graph_max_abs_r": w_max,
        "comparisons": {
            "primary": len(prim),
            "secondary": len(flat(secondary_tables)),
            "type_structure": len(structure),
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
            {"source": v["path"], "version": k, "sha256": v["sha256"]}
            for k, v in base["inputs"].items()
        ]
        + extra_inputs,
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
            f"{dataset} failure-type graphs: {len(summary['primary_holm_below_alpha'])} primary "
            "rows below Holm alpha; type structure "
            + "; ".join(f"{k} p {v.get('p', float('nan')):.4f}" for k, v in structure.items()),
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


def _merge_blocks(blocks):
    """Merge (label, [row]) pairs sharing a label into one block, keeping first-seen order."""
    merged = {}
    for label, rows in blocks:
        merged.setdefault(label, []).extend(rows)
    return list(merged.items())
