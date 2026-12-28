"""Figures for the A04 exploratory failure-relation run (visualisation only, no statistics)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REGION_COLOR = {
    "left_leg": "#1f77b4",
    "right_leg": "#17becf",
    "waist": "#7f7f7f",
    "left_arm": "#d62728",
    "right_arm": "#ff7f0e",
}
REGION_KO = {
    "left_leg": "왼다리",
    "right_leg": "오른다리",
    "waist": "허리",
    "left_arm": "왼팔",
    "right_arm": "오른팔",
}
GROUP_KO = {"normal": "정상 참조", "failure_first": "실패 첫 시도", "regrasp_first": "첫 재파지"}
GLOBAL_KO = {
    "global_strength": "전체 연결 강도",
    "modularity": "모듈성(부위 분할)",
    "left_arm_trunk": "왼팔–몸통 강도",
}


def _font():
    for name in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "Noto Sans KR"):
        if any(name in f.name for f in matplotlib.font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def _positions(joint_ids, regions, order):
    """Joints on a circle, grouped by region in the fixed order (fixed layout)."""
    ordered = [j for reg in order for j in joint_ids if regions[j] == reg]
    angle = {j: 2 * np.pi * k / len(ordered) for k, j in enumerate(ordered)}
    return {j: (np.cos(angle[j]), np.sin(angle[j])) for j in joint_ids}


def _short(joint):
    return (
        joint.replace("_joint", "").replace("left_", "L ").replace("right_", "R ").replace("_", " ")
    )


def draw_graph(ax, joint_ids, regions, order, r, density, title):
    pos = _positions(joint_ids, regions, order)
    iu = np.triu_indices(len(joint_ids), k=1)
    values = r[iu]
    finite = np.isfinite(values)
    k = max(1, int(round(density * finite.sum())))
    cutoff = np.sort(np.abs(values[finite]))[-k]
    for (i, j), v in zip(zip(*iu, strict=True), values, strict=True):
        if not np.isfinite(v) or abs(v) < cutoff:
            continue
        a, b = pos[joint_ids[i]], pos[joint_ids[j]]
        ax.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            color="#b2182b" if v > 0 else "#2166ac",
            lw=0.5 + 3.5 * abs(v),
            alpha=0.35 + 0.5 * abs(v),
            zorder=1,
        )
    for j in joint_ids:
        x, y = pos[j]
        ax.scatter(
            [x], [y], s=60, color=REGION_COLOR[regions[j]], edgecolor="black", lw=0.4, zorder=2
        )
        ax.text(x * 1.13, y * 1.13, _short(j), fontsize=5.5, ha="center", va="center")
    ax.set_title(title, fontsize=10)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")


def region_mean(metrics, order):
    size = len(order)
    out = np.full((size, size), np.nan)
    for a in range(size):
        for b in range(a, size):
            key = f"cell:{order[a]}|{order[b]}"
            vals = [m[key] for m in metrics.values() if key in m and np.isfinite(m[key])]
            out[a, b] = out[b, a] = np.mean(vals) if vals else np.nan
    return out


def draw_all(out, ctx, primary, group_r, paired, density):
    _font()
    out = Path(out)
    order, regions, joints = ctx.region_order, ctx.regions, ctx.joint_ids

    # 1. group graphs
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8))
    for ax, group in zip(axes, ("normal", "failure_first", "regrasp_first"), strict=True):
        n = len(primary[group]["metrics"])
        draw_graph(
            ax, joints, regions, order, group_r[group], density, f"{GROUP_KO[group]} (에피소드 {n})"
        )
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=c, label=REGION_KO[k])
        for k, c in REGION_COLOR.items()
    ]
    handles += [
        plt.Line2D([], [], color="#b2182b", label="양의 상관"),
        plt.Line2D([], [], color="#2166ac", label="음의 상관"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=8, frameon=False)
    fig.suptitle(
        f"관절 관계 그래프: 추종 편차, 닫힘 -1~+3 s 창, 상위 {int(density * 100)}% 연결만 표시"
        " (탐색적, 프로필 합의 전)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(out / "fig1_group_graphs.png", dpi=160)
    plt.close(fig)

    # 2. region matrices (mean of per-episode cells) and paired difference
    mats = {
        g: region_mean(primary[g]["metrics"], order)
        for g in ("normal", "failure_first", "regrasp_first")
    }
    diff = np.full((len(order), len(order)), np.nan)
    holm = {r["metric"]: r for r in paired}
    for a in range(len(order)):
        for b in range(a, len(order)):
            row = holm.get(f"cell:{order[a]}|{order[b]}")
            if row is not None:
                diff[a, b] = diff[b, a] = row["difference"]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.8))
    labels = [REGION_KO[r] for r in order]
    vmax = np.nanmax([np.nanmax(m) for m in mats.values()])
    for ax, (group, mat) in zip(axes[:3], mats.items(), strict=True):
        im = ax.imshow(mat, vmin=0, vmax=vmax, cmap="viridis")
        for a in range(len(order)):
            for b in range(len(order)):
                ax.text(
                    b, a, f"{mat[a, b]:.2f}", ha="center", va="center", fontsize=7, color="white"
                )
        ax.set_title(f"{GROUP_KO[group]}: 부위 평균 |r|", fontsize=10)
        ax.set_xticks(range(len(order)), labels, fontsize=8)
        ax.set_yticks(range(len(order)), labels, fontsize=8)
    fig.colorbar(im, ax=axes[:3], shrink=0.75)
    lim = np.nanmax(np.abs(diff))
    im2 = axes[3].imshow(diff, vmin=-lim, vmax=lim, cmap="RdBu_r")
    for a in range(len(order)):
        for b in range(len(order)):
            row = holm.get(f"cell:{order[min(a, b)]}|{order[max(a, b)]}")
            mark = "*" if row is not None and row.get("p_holm", 1) < 0.05 else ""
            axes[3].text(b, a, f"{diff[a, b]:+.2f}{mark}", ha="center", va="center", fontsize=7)
    axes[3].set_title("실패 첫 시도 - 첫 재파지 (같은 에피소드)\n* Holm p < 0.05", fontsize=10)
    axes[3].set_xticks(range(len(order)), labels, fontsize=8)
    axes[3].set_yticks(range(len(order)), labels, fontsize=8)
    fig.colorbar(im2, ax=axes[3], shrink=0.75)
    fig.savefig(out / "fig2_region_matrices.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. per-episode global metrics, paired lines for failure vs regrasp
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    groups = ("normal", "failure_first", "regrasp_first")
    for ax, name in zip(axes, GLOBAL_KO, strict=True):
        rng = np.random.default_rng(0)
        for k, g in enumerate(groups):
            vals = [m[name] for m in primary[g]["metrics"].values()]
            ax.scatter(
                k + rng.uniform(-0.12, 0.12, len(vals)),
                vals,
                s=14,
                alpha=0.6,
                color=("#7f7f7f", "#d62728", "#2ca02c")[k],
            )
            ax.hlines(np.nanmedian(vals), k - 0.25, k + 0.25, color="black", lw=2)
        fa, rg = primary["failure_first"]["metrics"], primary["regrasp_first"]["metrics"]
        for e in sorted(set(fa) & set(rg)):
            ax.plot([1, 2], [fa[e][name], rg[e][name]], color="black", alpha=0.15, lw=0.8)
        row = holm.get(name, {})
        ax.set_title(
            f"{GLOBAL_KO[name]}\n실패-재파지 차 {row.get('difference', float('nan')):+.3f},"
            f" Holm p {row.get('p_holm', float('nan')):.3f}",
            fontsize=9,
        )
        ax.set_xticks(range(3), [GROUP_KO[g] for g in groups], fontsize=8)
    fig.suptitle("에피소드별 전체 지표 (선: 같은 에피소드의 실패 첫 시도와 첫 재파지)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / "fig3_global_metrics.png", dpi=160)
    plt.close(fig)
