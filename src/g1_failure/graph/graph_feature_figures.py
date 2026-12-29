"""Figures for the A04 exploratory graph-feature runs (visualisation only)."""

from pathlib import Path

import numpy as np

from g1_failure.graph import failure_relation_figures as base
from g1_failure.graph import graph_features as gf

plt = base.plt
FEATURE_KO = {
    "strength": "강도",
    "betweenness": "매개 중심성",
    "participation": "참여 계수",
    "clustering": "군집 계수",
}
GLOBAL_KO = {
    "mean_clustering": "평균 군집 계수",
    "global_efficiency": "전역 효율",
    "detected_modularity": "탐지 모듈성 Q",
    "n_modules": "탐지 모듈 수",
    "ari_vs_regions": "모듈-부위 일치(ARI)",
    "template_distance": "기준 그래프와의 거리",
}
GROUP_KO = {
    "real_normal": "실측 정상 참조",
    "real_failure_first": "실측 실패 첫 시도",
    "real_regrasp_first": "실측 첫 재파지",
    "sim_success": "시뮬 성공",
    "sim_failure": "시뮬 실패",
}
MODULE_COLORS = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860", "#da8bc3"]


def _ordered(ctx):
    return [j for reg in ctx.region_order for j in ctx.joint_ids if ctx.regions[j] == reg]


def draw_all(out, dataset, ctx, primary, feats, groups, comm_rows, edge_t, nbs, eligible):
    base._font()
    out = Path(out)
    tag = "실측" if dataset == "real" else "시뮬(합성)"
    contrast = (
        "실패 첫 시도 - 첫 재파지 (같은 에피소드)"
        if dataset == "real"
        else "실패 - 성공 (같은 섭동 계열 안)"
    )
    by = {r["feature"]: r for r in primary}

    # 1. node features: t of the primary contrast, joints grouped by region
    joints = _ordered(ctx)
    mat = np.array([[by[f"{f}:{j}"]["t"] for f in gf.NODE_FEATURES] for j in joints])
    fig, ax = plt.subplots(figsize=(6.5, 10))
    lim = max(3.0, float(np.nanmax(np.abs(mat))))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for a, j in enumerate(joints):
        for b, f in enumerate(gf.NODE_FEATURES):
            row = by[f"{f}:{j}"]
            mark = "*" if row.get("p_holm", 1) < 0.05 else "+" if row.get("q_bh", 1) < 0.05 else ""
            ax.text(b, a, f"{mat[a, b]:+.1f}{mark}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(gf.NODE_FEATURES)), [FEATURE_KO[f] for f in gf.NODE_FEATURES])
    ax.set_yticks(range(len(joints)), [base._short(j) for j in joints], fontsize=7)
    for k, j in enumerate(joints):
        ax.get_yticklabels()[k].set_color(base.REGION_COLOR[ctx.regions[j]])
    fig.colorbar(im, ax=ax, shrink=0.6, label="t (양수: 실패에서 큼)")
    ax.set_title(
        f"{tag} 노드 지표 차이: {contrast}\n* Holm p<0.05, + BH q<0.05 (탐색적)", fontsize=9
    )
    fig.tight_layout()
    fig.savefig(out / "fig1_node_features.png", dpi=160)
    plt.close(fig)

    # 2. global features per unit
    names = list(gf.GLOBAL_FEATURES)
    fig, axes = plt.subplots(1, len(names), figsize=(3.3 * len(names), 4.4))
    for ax, n in zip(axes, names, strict=True):
        rng = np.random.default_rng(0)
        if dataset == "real":
            cols = [("normal", "정상", "#7f7f7f"), ("failure_first", "실패 첫 시도", "#d62728")]
            cols += [("regrasp_first", "첫 재파지", "#2ca02c")]
            for k, (g, _, color) in enumerate(cols):
                vals = [m[n] for m in feats[g].values()]
                ax.scatter(k + rng.uniform(-0.12, 0.12, len(vals)), vals, s=10, alpha=0.6, c=color)
                ax.hlines(np.nanmean(vals), k - 0.25, k + 0.25, color="black", lw=2)
            fa, rg = feats["failure_first"], feats["regrasp_first"]
            for e in sorted(set(fa) & set(rg)):
                ax.plot([1, 2], [fa[e][n], rg[e][n]], color="black", alpha=0.15, lw=0.8)
            ax.set_xticks(range(3), [c[1] for c in cols], fontsize=7)
        else:
            runs = [r for r in ctx.runs if r.family in eligible]
            for k, (ok, _label, color) in enumerate(
                ((True, "성공", "#2ca02c"), (False, "실패", "#d62728"))
            ):
                vals = [feats[r.run_id][n] for r in runs if (r.label == ctx.success) == ok]
                ax.scatter(k + rng.uniform(-0.15, 0.15, len(vals)), vals, s=6, alpha=0.4, c=color)
                ax.hlines(np.nanmean(vals), k - 0.3, k + 0.3, color="black", lw=2)
            ax.set_xticks(range(2), ["성공", "실패"], fontsize=8)
        row = by[n]
        ax.set_title(
            f"{GLOBAL_KO[n]}\n차 {row['difference']:+.3f}, Holm p {row.get('p_holm', np.nan):.3f}",
            fontsize=8,
        )
    fig.suptitle(f"{tag} 전체 그래프 지표 (주 비교: {contrast}; 탐색적)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "fig2_global_features.png", dpi=160)
    plt.close(fig)

    # 3. detected communities of the group graphs (node colour = module, ring = region order)
    fig, axes = plt.subplots(1, len(groups), figsize=(5.4 * len(groups), 5.6))
    axes = np.atleast_1d(axes)
    pos = base._positions(ctx.joint_ids, ctx.regions, ctx.region_order)
    for ax, (g, r) in zip(axes, groups.items(), strict=True):
        module = {c["joint"]: c["module"] for c in comm_rows if c["group"] == g}
        w = gf.weights(r)
        iu = np.triu_indices(len(ctx.joint_ids), k=1)
        cutoff = np.sort(w[iu])[-max(1, int(0.15 * len(iu[0])))]
        for i, j in zip(*iu, strict=True):
            if w[i, j] >= cutoff:
                a, b = pos[ctx.joint_ids[i]], pos[ctx.joint_ids[j]]
                ax.plot(
                    [a[0], b[0]],
                    [a[1], b[1]],
                    color="#999999",
                    lw=0.4 + 2.5 * w[i, j],
                    alpha=0.5,
                    zorder=1,
                )
        for j in ctx.joint_ids:
            x, y = pos[j]
            ax.scatter(
                [x],
                [y],
                s=90,
                c=MODULE_COLORS[module[j] % len(MODULE_COLORS)],
                edgecolor=base.REGION_COLOR[ctx.regions[j]],
                lw=2.0,
                zorder=2,
            )
            ax.text(x * 1.14, y * 1.14, base._short(j), fontsize=5.5, ha="center", va="center")
        labels = [ctx.regions[j] for j in ctx.joint_ids]
        mods = [module[j] for j in ctx.joint_ids]
        ax.set_title(
            f"{GROUP_KO[g]}: 모듈 {max(mods) + 1}개,"
            f" ARI(부위) {gf.adjusted_rand(mods, labels):.2f}",
            fontsize=9,
        )
        ax.set_xlim(-1.35, 1.35)
        ax.set_ylim(-1.35, 1.35)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle(
        "집단 그래프의 데이터 기반 모듈 (채움색: 탐지 모듈, 테두리색: 해부 부위; 상위 15% 연결)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "fig3_communities.png", dpi=160)
    plt.close(fig)

    # 4. NBS: supra-threshold edges of the primary contrast, components highlighted
    fig, ax = plt.subplots(figsize=(7, 7))
    iu = np.triu_indices(len(ctx.joint_ids), k=1)
    in_comp = {tuple(e): k for k, c in enumerate(nbs["components"]) for e in c["edges"]}
    for k, (i, j) in enumerate(zip(*iu, strict=True)):
        if abs(edge_t[k]) <= nbs["threshold"]:
            continue
        a, b = pos[ctx.joint_ids[i]], pos[ctx.joint_ids[j]]
        comp = in_comp.get((int(i), int(j)), -1)
        big = comp == 0 and nbs["components"][0]["size"] > 1
        ax.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            color="#b2182b" if edge_t[k] > 0 else "#2166ac",
            lw=3 if big else 1.2,
            alpha=0.9 if big else 0.5,
        )
    for j in ctx.joint_ids:
        x, y = pos[j]
        ax.scatter(
            [x],
            [y],
            s=60,
            color=base.REGION_COLOR[ctx.regions[j]],
            edgecolor="black",
            lw=0.4,
            zorder=2,
        )
        ax.text(x * 1.13, y * 1.13, base._short(j), fontsize=6, ha="center", va="center")
    comps = ", ".join(f"{c['size']}개 p={c['p_fwer']:.3f}" for c in nbs["components"][:3]) or "없음"
    ax.set_title(
        f"{tag} NBS: |t| > {nbs['threshold']} 연결 (빨강: 실패에서 강함)\n"
        f"성분 크기·FWER p: {comps}",
        fontsize=9,
    )
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "fig4_nbs.png", dpi=160)
    plt.close(fig)
