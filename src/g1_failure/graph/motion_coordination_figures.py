"""Figures of the A07 stage-1 run (visualisation only; numbers come from the run)."""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

from g1_failure.graph import failure_relation_figures as base
from g1_failure.graph import readable_figures as rf

plt = base.plt
WHAT = "실제 관절 속도(측정 위치의 시간 미분)끼리의 상관이며, 추종 오차(목표 - 실제)가 아님"
SIGN = (
    "'같은 방향'은 관절 각도 부호(URDF) 기준. 좌우 거울 관절의 옆·돌림 축은 부호가 같아도 "
    "몸 기준으로는 반대일 수 있음"
)
NOTE = "탐색 결과(공통 프로필 합의 전). 정상 64 에피소드 평균. 관측된 패턴이며 원인은 미확정"
TRI_FILL = {"+++": "#f4b6ae", "+--": "#c9b8e8", "++-": "#f3d27a", "---": "#f3d27a"}


def _graph(ctx, r):
    pos = base._positions(ctx["joint_ids"], ctx["regions"], ctx["region_order"])
    nodes = [
        {"id": j, "label": j, "xy": pos[j], "color": base.REGION_COLOR[ctx["regions"][j]]}
        for j in ctx["joint_ids"]
    ]
    edges = []
    k = len(ctx["joint_ids"])
    for i in range(k):
        for j in range(i + 1, k):
            if np.isfinite(r[i, j]):
                edges.append(
                    {
                        "s": ctx["joint_ids"][i],
                        "t": ctx["joint_ids"][j],
                        "w": float(abs(r[i, j])),
                        "sign": "+" if r[i, j] > 0 else "-",
                    }
                )
    return {"nodes": nodes, "edges": edges}


def _legend(fig, ctx, extra=(), y=0.0):
    handles = [
        Line2D([], [], color=rf.POS, lw=4, label="빨강: 두 관절이 같은 방향으로 함께 움직임"),
        Line2D([], [], color=rf.NEG, lw=4, label="파랑: 반대 방향으로 움직임"),
        *extra,
    ]
    handles += [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            markersize=10,
            markeredgecolor="black",
            markerfacecolor=base.REGION_COLOR[r],
            label=rf.REGION_KO.get(r, r),
        )
        for r in ctx["region_order"]
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        fontsize=11,
        frameon=False,
        bbox_to_anchor=(0.5, y),
    )


def _save(fig, out, name, written):
    path = out / f"{name}.png"
    if path.exists():
        raise FileExistsError(path)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    written.append(path)


def coordination_graphs(out, ctx, graphs, written):
    base._font()
    keys = ctx["keys"]
    fig, axes = plt.subplots(2, 3, figsize=(24, 16))
    for ax, p in zip(axes.flat, keys, strict=False):
        shown, total = rf.draw_joint_graph(ax, _graph(ctx, graphs[p]), top=ctx["top"], label_size=9)
        ax.set_title(f"{ctx['labels'][p]} 단계", fontsize=17)
    axes.flat[-1].axis("off")
    fig.suptitle("단계별 관절 협응 그래프: 가장 강한 25쌍 (선 굵기 = |r|)", fontsize=20, y=0.99)
    _legend(fig, ctx, y=0.04)
    fig.text(
        0.5,
        0.0,
        f"{WHAT}\n{SIGN}\n406쌍 중 가장 강한 {ctx['top']}쌍만 표시. 패널마다 "
        f"고른 쌍이 다름\n{NOTE}",
        ha="center",
        fontsize=11.5,
        color="#444444",
    )
    _save(fig, out, "fig1_coordination_graphs", written)


def stable_triangle_figure(out, ctx, graphs, stable, written, top=10):
    base._font()
    keys = ctx["keys"]
    pos = base._positions(ctx["joint_ids"], ctx["regions"], ctx["region_order"])
    xy = np.array([pos[j] for j in ctx["joint_ids"]], dtype=float)
    xy = (xy - xy.mean(axis=0)) / np.abs(xy - xy.mean(axis=0)).max()
    fig, axes = plt.subplots(2, 3, figsize=(24, 16))
    for ax, p in zip(axes.flat, keys, strict=False):
        tri, codes, st_edges = stable[p]
        r = graphs[p]
        strength = [np.mean([abs(r[a, b]), abs(r[b, c]), abs(r[a, c])]) for a, b, c in tri]
        order = np.argsort(strength)[::-1][:top]
        k = len(ctx["joint_ids"])
        for i in range(k):
            for j in range(i + 1, k):
                if st_edges[i, j] != 0:
                    ax.plot(*xy[[i, j]].T, color="#cccccc", lw=0.8, zorder=1)
        used = set()
        for n in order[::-1]:
            a, b, c = tri[n]
            t = ("+++", "+--", "++-", "---")[codes[n]]
            ax.add_patch(
                Polygon(xy[[a, b, c]], closed=True, color=TRI_FILL[t], alpha=0.35, zorder=1.5)
            )
            for u, v in ((a, b), (b, c), (a, c)):
                ax.plot(
                    *xy[[u, v]].T,
                    color=rf.POS if r[u, v] > 0 else rf.NEG,
                    lw=1.0 + 4.0 * abs(r[u, v]),
                    alpha=0.85,
                    zorder=2,
                )
            used |= {a, b, c}
        for i, j in enumerate(ctx["joint_ids"]):
            ax.scatter(
                *xy[i],
                s=110 if i in used else 35,
                color=base.REGION_COLOR[ctx["regions"][j]],
                edgecolor="black",
                linewidth=0.5,
                zorder=3,
            )
            ang = np.arctan2(xy[i, 1], xy[i, 0])
            q = xy[i] * 1.1
            ax.text(
                *q,
                rf.joint_ko(j),
                fontsize=9,
                ha="left" if np.cos(ang) > 0.15 else ("right" if np.cos(ang) < -0.15 else "center"),
                va="center",
                color="black" if i in used else "#999999",
            )
        ax.set_xlim(-1.75, 1.75)
        ax.set_ylim(-1.22, 1.22)
        ax.set_aspect("equal")
        ax.axis("off")
        n_st = len(tri)
        shown = min(top, n_st)
        ax.set_title(
            f"{ctx['labels'][p]} 단계: 안정 삼각형 {n_st}개 (강한 {shown}개 강조)", fontsize=15
        )
    axes.flat[-1].axis("off")
    extra = [
        Line2D([], [], color="#cccccc", lw=2, label="회색: 두 반쪽에서 같은 부호로 재현된 쌍"),
        Patch(color=TRI_FILL["+++"], alpha=0.6, label="셋 다 같이 움직임(+++, 균형)"),
        Patch(color=TRI_FILL["+--"], alpha=0.6, label="둘은 같이, 하나는 반대(+−−, 균형)"),
        Patch(color=TRI_FILL["++-"], alpha=0.6, label="어긋남(++− 또는 −−−, 불균형)"),
    ]
    fig.suptitle(
        f"단계별 안정 삼각형 (|r| ≥ {ctx['tau']}, 에피소드를 반으로 나눈 두 집단에서 "
        "모두 같은 부호)",
        fontsize=19,
        y=0.99,
    )
    _legend(fig, ctx, extra, y=0.04)
    fig.text(0.5, 0.0, f"{WHAT}\n{SIGN}\n{NOTE}", ha="center", fontsize=11.5, color="#444444")
    _save(fig, out, "fig2_stable_triangles", written)


def balance_figure(out, ctx, null_plot, verdicts, written):
    base._font()
    keys, taus = ctx["keys"], ctx["taus"]
    taus_sorted = sorted(taus)
    fig, axes = plt.subplots(
        1,
        len(taus_sorted) + 1,
        figsize=(6 * (len(taus_sorted) + 1), 7),
        gridspec_kw={"width_ratios": [1] * len(taus_sorted) + [1.1]},
    )
    ys = np.arange(len(keys))[::-1]
    for ax, t in zip(axes, taus_sorted, strict=False):
        for y, p in zip(ys, keys, strict=True):
            full = null_plot[p][t]["full"]
            if full["rotation_lo"] is not None:
                ax.plot(
                    [full["rotation_lo"], full["rotation_hi"]],
                    [y, y],
                    color="#888888",
                    lw=9,
                    alpha=0.55,
                    solid_capstyle="butt",
                )
            if full.get("sign_shuffle_lo") is not None:
                ax.plot(
                    [full["sign_shuffle_lo"], full["sign_shuffle_hi"]],
                    [y - 0.22, y - 0.22],
                    color="#e0a050",
                    lw=5,
                    alpha=0.7,
                    solid_capstyle="butt",
                )
            if full.get("surrogate_balance_lo") is not None:
                ax.plot(
                    [full["surrogate_balance_lo"], full["surrogate_balance_hi"]],
                    [y + 0.22, y + 0.22],
                    color="#4caf50",
                    lw=5,
                    alpha=0.7,
                    solid_capstyle="butt",
                )
            for s, mk in (("half1", "^"), ("half2", "v")):
                h = null_plot[p][t][s]
                if h["balance"] is not None:
                    ax.scatter(
                        h["balance"],
                        y,
                        marker=mk,
                        s=60,
                        facecolor="white",
                        edgecolor="black",
                        zorder=3,
                    )
            if full["balance"] is not None:
                ax.scatter(full["balance"], y, s=90, color="black", zorder=4)
            ax.text(
                1.02,
                y,
                f"{full['total']}개",
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=10,
            )
        ax.set_yticks(ys, [ctx["labels"][p] for p in keys], fontsize=13)
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("균형 비율 (균형 삼각형 / 전체 삼각형)", fontsize=12)
        ax.set_title(
            f"약한 선 빼는 기준 |r| ≥ {t}" + (" (주 기준)" if t == ctx["tau"] else ""), fontsize=14
        )
        ax.grid(axis="x", alpha=0.3)
    ax = axes[-1]
    for y, p in zip(ys, keys, strict=True):
        full = null_plot[p][ctx["tau"]]["full"]
        ax.barh(y, full["total"], color="black", height=0.4)
        ax.barh(y - 0.35, full["surrogate_total_q95"] or 0, color="#4caf50", height=0.25)
        v = verdicts[p]["verdict_ko"]
        ax.text(1.02, y, v, transform=ax.get_yaxis_transform(), va="center", fontsize=11)
    ax.set_yticks(ys, [ctx["labels"][p] for p in keys], fontsize=13)
    ax.set_xlabel(f"삼각형 수 (|r| ≥ {ctx['tau']})", fontsize=12)
    ax.set_title("실제 삼각형 수 vs 위상 무작위 대리 신호 95%", fontsize=14)
    handles = [
        Line2D([], [], marker="o", ls="", color="black", markersize=9, label="실제(정상 64)"),
        Line2D(
            [],
            [],
            marker="^",
            ls="",
            markerfacecolor="white",
            markeredgecolor="black",
            markersize=8,
            label="반쪽 1 / 반쪽 2(▼)",
        ),
        Line2D(
            [],
            [],
            color="#888888",
            lw=8,
            alpha=0.55,
            label="같은 고유값 무작위 회전 95% 범위 (판정 기준)",
        ),
        Line2D([], [], color="#e0a050", lw=5, label="부호만 섞기 95% 범위 (참고)"),
        Line2D(
            [], [], color="#4caf50", lw=5, label="위상 무작위 대리 신호 95% (삼각형이 생길 때만)"
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        fontsize=11,
        frameon=False,
        bbox_to_anchor=(0.5, -0.1),
    )
    fig.suptitle("단계별 균형 비율과 우연 기준", fontsize=18, y=1.02)
    fig.text(
        0.5,
        -0.2,
        f"{WHAT}\n오른쪽 숫자 = 실제 삼각형 수. 상관 행렬 특성상 강한 삼각형은 "
        f"대부분 균형이 되므로 무작위 회전 기준과 비교함\n{NOTE}",
        ha="center",
        fontsize=11,
        color="#444444",
    )
    _save(fig, out, "fig3_balance_vs_null", written)
