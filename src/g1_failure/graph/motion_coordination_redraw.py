# ruff: noqa: E501  (Korean captions are kept on one line each)
"""Redraw of the A07 figures from finished run files (visualisation only, no new statistics).

Reads the stage-1 run (group_r.npz, triangles.csv, stable_triangles.csv, stable_pairs.csv,
summary.json) and the stage-1b run (structure_classes.csv, structure_test.csv,
homologous_pairs.csv, fidelity_episodes.csv, fidelity_thresholds.csv) and writes
figures 1-3 into <stage-1 run>/figures_v2/ and figures 4-5 into <stage-1b run>/figures_v2/,
each with manifest.json (input and output SHA-256, git commit). Existing files are never
overwritten; the first figures/ folders stay as they are.

Usage: python -m g1_failure.graph.motion_coordination_redraw [--draft <folder>] <stage-1 run> <stage-1b run>
(--draft writes to a new folder outside the run folders, for layout checks)
"""

import csv
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

from g1_failure.graph import failure_relation_figures as base
from g1_failure.graph import readable_figures as rf

plt = base.plt
OUT = "figures_v2"
WT = Path(__file__).resolve().parents[3]
FROZEN = WT / "configs/t1_1_envelope_v4_frozen.json"
WHAT = "실제 관절 속도의 상관, 추종 오차 아님 (측정 위치의 시간 미분끼리의 상관이며 목표 - 실제 차이가 아님)"
SIGN = "'같은 방향'은 관절 각도 부호(URDF) 기준. 좌우 거울 관절의 옆·돌림 축은 부호가 같아도 몸 기준으로는 반대일 수 있음"
NOTE = "탐색 결과(공통 프로필 합의 전). 정상 64 에피소드. 관측된 패턴이며 원인은 미확정"
TYPES = ("+++", "+--", "++-", "---")
TRI_FILL = {"+++": "#f4b6ae", "+--": "#c9b8e8", "++-": "#f3d27a", "---": "#f3d27a"}
CLASS_KO = {
    "neighbour": "같은 팔다리·가까운 관절(1–2칸)",
    "same_limb": "같은 팔다리·먼 관절(3칸+)",
    "cross_limb": "다른 부위끼리",
}
CLASS_COLOR = {"neighbour": "#c0392b", "same_limb": "#e8a0a0", "cross_limb": "#999999"}
FONT = 12


def rows(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _f(x):
    return None if x in (None, "") else float(x)


class Ctx:
    pass


def _save(fig, ctx, folder, name):
    path = folder / f"{name}.png"
    if path.exists():
        raise FileExistsError(path)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    ctx.written.setdefault(folder, []).append(path)


def _caption(fig, lines, y):
    fig.text(
        0.5,
        y,
        "\n".join(lines),
        ha="center",
        va="top",
        fontsize=FONT,
        color="#333333",
        linespacing=1.55,
    )


def _use(ctx, folder, path):
    ctx.inputs.setdefault(folder, {})[str(path)] = rf.sha256(path)
    return path


def _layout(ctx):
    pos = base._positions(ctx.joints, ctx.regions, ctx.order)
    xy = np.array([pos[j] for j in ctx.joints], dtype=float)
    return (xy - xy.mean(axis=0)) / np.abs(xy - xy.mean(axis=0)).max()


def _nodes(ax, ctx, xy, used, size=9):
    for i, j in enumerate(ctx.joints):
        ax.scatter(
            *xy[i],
            s=110 if i in used else 35,
            color=base.REGION_COLOR[ctx.regions[j]],
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
        )
        ang = np.arctan2(xy[i, 1], xy[i, 0])
        ha = "left" if np.cos(ang) > 0.15 else ("right" if np.cos(ang) < -0.15 else "center")
        ax.text(
            *(xy[i] * 1.1),
            rf.joint_ko(j),
            fontsize=size,
            ha=ha,
            va="center",
            color="black" if i in used else "#999999",
            zorder=4,
        )
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")


def _legend(fig, ctx, extra=(), y=0.0, ncol=4):
    handles = [
        Line2D([], [], color=rf.POS, lw=4, label="빨강: 두 관절이 같은 방향으로 함께 움직임"),
        Line2D([], [], color=rf.NEG, lw=4, label="파랑: 반대 방향으로 움직임"),
        *extra,
    ] + [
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
        for r in ctx.order
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=ncol,
        fontsize=FONT,
        frameon=False,
        bbox_to_anchor=(0.5, y),
    )


def fig1(ctx):
    fig, axes = plt.subplots(2, 3, figsize=(22, 14.5))
    fig.subplots_adjust(hspace=0.12, wspace=0.05, top=0.93, bottom=0.08)
    for ax, p in zip(axes.flat, ctx.keys, strict=False):
        r = ctx.graphs[p]
        g = {
            "nodes": [
                {"id": j, "label": j, "xy": xy, "color": base.REGION_COLOR[ctx.regions[j]]}
                for j, xy in zip(ctx.joints, ctx.xy, strict=True)
            ],
            "edges": [
                {
                    "s": ctx.joints[i],
                    "t": ctx.joints[j],
                    "w": float(abs(r[i, j])),
                    "sign": "+" if r[i, j] > 0 else "-",
                }
                for i in range(len(ctx.joints))
                for j in range(i + 1, len(ctx.joints))
                if np.isfinite(r[i, j])
            ],
        }
        rf.draw_joint_graph(ax, g, top=25, label_size=9)
        ax.set_title(f"{ctx.labels[p]} 단계", fontsize=17)
    axes.flat[-1].axis("off")
    fig.suptitle("단계별 관절 협응 그래프: 가장 강한 25쌍 (선 굵기 = |r|)", fontsize=20)
    _legend(fig, ctx, y=0.07)
    _caption(
        fig,
        [
            WHAT,
            SIGN,
            "406쌍 중 가장 강한 25쌍만 표시. 패널마다 고른 쌍이 다르므로 선의 유무를 패널끼리 비교하지 않음",
            NOTE,
        ],
        0.015,
    )
    _save(fig, ctx, ctx.out1, "fig1_coordination_graphs")


def fig2(ctx, top=10):
    fig, axes = plt.subplots(2, 3, figsize=(22, 14.5))
    fig.subplots_adjust(hspace=0.15, wspace=0.05, top=0.93, bottom=0.08)
    for ax, p in zip(axes.flat, ctx.keys, strict=False):
        r = ctx.graphs[p]
        for i, j in ctx.stable_pairs[p]:
            ax.plot(*ctx.xy[[i, j]].T, color="#cccccc", lw=0.8, zorder=1)
        tris = ctx.stable_tris[p]
        order = sorted(
            tris,
            key=lambda t: -np.mean([abs(r[t[0], t[1]]), abs(r[t[1], t[2]]), abs(r[t[0], t[2]])]),
        )[:top]
        used = set()
        for a, b, c, ty in reversed(order):
            ax.add_patch(
                Polygon(ctx.xy[[a, b, c]], closed=True, color=TRI_FILL[ty], alpha=0.35, zorder=1.5)
            )
            for u, v in ((a, b), (b, c), (a, c)):
                ax.plot(
                    *ctx.xy[[u, v]].T,
                    color=rf.POS if r[u, v] > 0 else rf.NEG,
                    lw=1.0 + 4.0 * abs(r[u, v]),
                    alpha=0.85,
                    zorder=2,
                )
            used |= {a, b, c}
        _nodes(ax, ctx, ctx.xy, used)
        ax.set_title(
            f"{ctx.labels[p]} 단계: 안정 삼각형 {len(tris)}개 (강한 {min(top, len(tris))}개 강조)",
            fontsize=15,
        )
    axes.flat[-1].axis("off")
    extra = [
        Line2D([], [], color="#cccccc", lw=2, label="회색: 두 반쪽에서 같은 부호로 재현된 쌍"),
        Patch(color=TRI_FILL["+++"], alpha=0.6, label="셋 다 같이 움직임(+++)"),
        Patch(color=TRI_FILL["+--"], alpha=0.6, label="둘은 같이, 하나는 반대(+--)"),
        Patch(color=TRI_FILL["++-"], alpha=0.6, label="어긋남(++-, ---)"),
    ]
    fig.suptitle(
        f"단계별 안정 삼각형 (|r| ≥ {ctx.tau}, 에피소드를 반으로 나눈 두 집단에서 모두 같은 부호)",
        fontsize=19,
    )
    _legend(fig, ctx, extra, y=0.075)
    _caption(
        fig,
        ["안정 삼각형은 통계적 구조 주장이 아니라 단계별 협응 패턴의 기술", WHAT, SIGN, NOTE],
        0.01,
    )
    _save(fig, ctx, ctx.out1, "fig2_stable_triangles")


def fig3(ctx):
    taus = sorted(ctx.taus)
    fig, axes = plt.subplots(
        1,
        len(taus) + 1,
        figsize=(6.2 * (len(taus) + 1), 7.5),
        sharey=True,
        gridspec_kw={"width_ratios": [1] * len(taus) + [1.15], "wspace": 0.12},
    )
    ys = np.arange(len(ctx.keys))[::-1]
    for ax, t in zip(axes, taus, strict=False):
        for y, p in zip(ys, ctx.keys, strict=True):
            f = ctx.tri[p, t, "full"]
            if f["rotation_lo"] is not None:
                ax.plot(
                    [f["rotation_lo"], f["rotation_hi"]],
                    [y, y],
                    color="#888888",
                    lw=10,
                    alpha=0.5,
                    solid_capstyle="butt",
                )
            if f["sign_shuffle_lo"] is not None:
                ax.plot(
                    [f["sign_shuffle_lo"], f["sign_shuffle_hi"]],
                    [y - 0.25] * 2,
                    color="#e0a050",
                    lw=5,
                    alpha=0.75,
                    solid_capstyle="butt",
                )
            for s, mk in (("half1", "^"), ("half2", "v")):
                h = ctx.tri[p, t, s]
                if h["balance"] is not None:
                    ax.scatter(
                        h["balance"],
                        y,
                        marker=mk,
                        s=55,
                        facecolor="white",
                        edgecolor="black",
                        zorder=3,
                    )
            if f["balance"] is not None:
                ax.scatter(f["balance"], y, s=90, color="black", zorder=4)
                ax.text(
                    f["balance"] - 0.03,
                    y + 0.22,
                    f"삼각형 {int(f['total'])}개",
                    ha="right",
                    va="bottom",
                    fontsize=10,
                )
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("균형 비율 (균형 삼각형 ÷ 전체 삼각형)", fontsize=FONT)
        ax.set_title(
            f"약한 선 빼는 기준 |r| ≥ {t}" + (" (주 기준)" if t == ctx.tau else ""), fontsize=14
        )
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(ys, [ctx.labels[p] for p in ctx.keys], fontsize=13)
    axes[0].set_ylim(-0.6, len(ctx.keys) - 0.2)
    ax = axes[-1]
    for y, p in zip(ys, ctx.keys, strict=True):
        f = ctx.tri[p, ctx.tau, "full"]
        ax.barh(y + 0.12, f["total"], color="black", height=0.3)
        ax.barh(y - 0.2, f["surrogate_total_q95"], color="#4caf50", height=0.2)
        ax.text(f["total"] + 2, y + 0.12, f"{int(f['total'])}", va="center", fontsize=10)
        ax.text(
            2,
            y - 0.2,
            f"대리 신호 95%: {f['surrogate_total_q95']:.0f}",
            va="center",
            fontsize=9,
            color="#2e7d32",
        )
        ax.text(
            0.98,
            y + 0.42,
            ctx.verdicts[p],
            transform=ax.get_yaxis_transform(),
            ha="right",
            fontsize=10,
            color="#444444",
        )
    ax.set_xlabel(f"삼각형 수 (|r| ≥ {ctx.tau})", fontsize=FONT)
    ax.set_title(
        "실제 삼각형 수 vs 위상 무작위 대리 신호 95%\n(오른쪽 위: 미리 정한 규칙의 판정)",
        fontsize=13,
    )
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
            label="반쪽 1 (▲) / 반쪽 2 (▼)",
        ),
        Line2D(
            [],
            [],
            color="#888888",
            lw=8,
            alpha=0.5,
            label="같은 세기의 무작위 상관 행렬(고유값 유지 회전) 95% 범위 = 판정 기준",
        ),
        Line2D(
            [],
            [],
            color="#e0a050",
            lw=5,
            label="부호만 섞기 95% 범위 (참고, 상관 행렬 성질을 무시함)",
        ),
        Line2D([], [], color="#4caf50", lw=5, label="위상 무작위 대리 신호 삼각형 수 95%"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        fontsize=FONT,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle("단계별 균형 비율과 우연 기준", fontsize=18, y=1.02)
    _caption(
        fig,
        [
            "상관 행렬의 수학적 성질 때문에 강한 선의 삼각형은 저절로 균형이 됨. 같은 세기의 무작위 행렬도 1.00이라 균형 비율로는 구조를 말할 수 없음",
            "위상 무작위 대리 신호에서는 삼각형이 0개라, 관절 움직임 사이의 관계 자체는 우연이 아님",
            WHAT,
            NOTE,
        ],
        -0.2,
    )
    _save(fig, ctx, ctx.out1, "fig3_balance_vs_null")


def fig4(ctx):
    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(21, 8.5), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.28}
    )
    x = np.arange(len(ctx.keys))
    w = 0.26
    for n, c in enumerate(CLASS_KO):
        vals = [ctx.classes[p, c] for p in ctx.keys]
        a1.bar(x + (n - 1) * w, vals, w, color=CLASS_COLOR[c], label=CLASS_KO[c])
    ticks = []
    for p in ctx.keys:
        t = ctx.struct[p]
        short = "사슬을 따름(잠정)" if t["verdict"].startswith("관절 사슬") else "관련 약함"
        ticks.append(
            f"{ctx.labels[p]}\nρ {float(t['rho']):+.2f} · p {float(t['p_holm']):.3f}\n{short}"
        )
    a1.set_xticks(x, ticks, fontsize=11.5)
    a1.set_ylabel("평균 |r| (집단 그래프)", fontsize=FONT)
    a1.set_title("URDF에서 가까운 관절일수록 더 같이 움직이는가", fontsize=15)
    a1.legend(fontsize=11, frameon=False, loc="upper right")
    joints = list(dict.fromkeys(r["joint"] for r in ctx.homo))
    names = [next(r["name"] for r in ctx.homo if r["joint"] == j) for j in joints]
    mat = np.full((len(joints), len(ctx.keys)), np.nan)
    for r in ctx.homo:
        if r["r_group"]:
            s = 1 if r["body_direction"] == "거울 대칭으로 같이" else -1
            mat[joints.index(r["joint"]), ctx.keys.index(r["phase"])] = s * abs(float(r["r_group"]))
    im = a2.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for i in range(len(joints)):
        for j in range(len(ctx.keys)):
            if np.isfinite(mat[i, j]):
                a2.text(
                    j,
                    i,
                    f"{mat[i, j]:+.2f}",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    color="white" if abs(mat[i, j]) > 0.6 else "black",
                )
    a2.set_xticks(range(len(ctx.keys)), [ctx.labels[p] for p in ctx.keys], fontsize=12)
    a2.set_yticks(range(len(joints)), names, fontsize=11)
    a2.set_title(
        "왼쪽–오른쪽 같은 관절: 몸 기준 방향\n(빨강 = 거울 대칭으로 같이, 파랑 = 엇갈림)",
        fontsize=14,
    )
    fig.colorbar(im, ax=a2, fraction=0.04, pad=0.02, label="몸 기준 부호 × |r|")
    _caption(
        fig,
        [
            "ρ: 관절 쌍 406개의 |z|와 URDF 사슬 거리(두 관절 사이 관절 수)의 순위 상관, 관절 이름 섞기 10000회 대조. 음수 = 가까울수록 강함. p는 5단계 Holm 보정",
            "몸 기준 방향: G1 URDF의 좌우 축 벡터가 같아 오른쪽 옆·돌림 관절은 부호를 뒤집어 읽음",
            WHAT,
            NOTE,
        ],
        -0.12,
    )
    _save(fig, ctx, ctx.out2, "fig4_urdf_structure")


def fig5(ctx):
    fig, ax = plt.subplots(figsize=(15, 7.5))
    for i, p in enumerate(ctx.keys):
        d = ctx.fid[p]
        jitter = np.random.default_rng(i).uniform(-0.15, 0.15, len(d))
        ax.scatter(np.full(len(d), i) + jitter, d, s=20, color="#555555", alpha=0.7)
        t = ctx.thr[p]
        q = float(t["D_threshold_q95"])
        ax.plot([i - 0.3, i + 0.3], [q, q], color="#c0392b", lw=3)
        ax.text(i + 0.33, q, f"{q:.2f}", va="center", fontsize=10.5, color="#c0392b")
    ax.set_xticks(
        range(len(ctx.keys)),
        [f"{ctx.labels[p]}\n(관련 쌍 {ctx.thr[p]['n_related_pairs']}개)" for p in ctx.keys],
        fontsize=12.5,
    )
    ax.set_ylabel("협응 이탈 D (RMS)", fontsize=FONT)
    ax.set_title("에피소드별 협응 이탈 점수와 패널티 기준 후보 (빨간 선: 정상 95%)", fontsize=15)
    ax.grid(axis="y", alpha=0.3)
    _caption(
        fig,
        [
            "기준선은 정상 오경보 5%로 정한 값이며, 실패 검출 여부는 아직 확인 안 됨. 창이 짧을수록 D가 큼",
            "D = 관련 쌍의 Fisher z와 정상 평균(자기 에피소드를 뺀 값)의 차이의 RMS. 관련 쌍 = 1단계 안정 쌍 중 URDF상 같은 팔다리에서 3칸 이내",
            WHAT,
            NOTE,
        ],
        -0.08,
    )
    _save(fig, ctx, ctx.out2, "fig5_fidelity_scores")


def load(stage1, stage1b, draft=None):
    ctx = Ctx()
    ctx.inputs, ctx.written = {}, {}
    if draft is None:
        ctx.out1, ctx.out2 = stage1 / OUT, stage1b / OUT
    else:  # layout drafts outside the run folders
        ctx.out1, ctx.out2 = Path(draft) / "stage1", Path(draft) / "stage1b"
    for folder in (ctx.out1, ctx.out2):
        folder.mkdir(parents=True, exist_ok=False)
    rec1 = json.loads(_use(ctx, ctx.out1, stage1 / "run.json").read_text(encoding="utf-8"))
    cfg_path = WT / rec1["config"]["path"]
    if rf.sha256(cfg_path) != rec1["config"]["sha256"]:
        raise ValueError("stage-1 config differs from the one the run used")
    tau = json.loads(_use(ctx, ctx.out1, cfg_path).read_text(encoding="utf-8"))["triangles"][
        "tau_primary"
    ]
    frozen = json.loads(_use(ctx, ctx.out1, FROZEN).read_text(encoding="utf-8"))
    ctx.order = list(frozen["parts"])
    ctx.regions = {j: part for part, joints in frozen["parts"].items() for j in joints}
    npz = np.load(_use(ctx, ctx.out1, stage1 / "group_r.npz"))
    ctx.joints = [str(j) for j in npz["joints"]]
    summary = json.loads(_use(ctx, ctx.out1, stage1 / "summary.json").read_text(encoding="utf-8"))
    ctx.keys = [r["phase"] for r in summary["phases"]]
    ctx.labels = {r["phase"]: r["phase_ko"] for r in summary["phases"]}
    ctx.verdicts = {p: v["verdict_ko"] for p, v in summary["verdicts"].items()}
    ctx.graphs = {p: npz[p] for p in ctx.keys}
    tri = rows(_use(ctx, ctx.out1, stage1 / "triangles.csv"))
    ctx.taus = sorted({float(r["tau"]) for r in tri})
    ctx.tau = float(tau)
    ctx.tri = {}
    for r in tri:
        ctx.tri[r["phase"], float(r["tau"]), r["scope"]] = {
            k: _f(r.get(k))
            for k in (
                "total",
                "balance",
                "rotation_lo",
                "rotation_hi",
                "sign_shuffle_lo",
                "sign_shuffle_hi",
                "surrogate_total_q95",
            )
        }
    idx = {j: n for n, j in enumerate(ctx.joints)}
    ctx.stable_tris = {p: [] for p in ctx.keys}
    for r in rows(_use(ctx, ctx.out1, stage1 / "stable_triangles.csv")):
        if r.get("phase") and float(r["tau"]) == ctx.tau:
            ctx.stable_tris[r["phase"]].append(
                (idx[r["joint_a"]], idx[r["joint_b"]], idx[r["joint_c"]], r["type"])
            )
    ctx.stable_pairs = {p: [] for p in ctx.keys}
    for r in rows(_use(ctx, ctx.out1, stage1 / "stable_pairs.csv")):
        if r.get("phase") and float(r["tau"]) == ctx.tau:
            ctx.stable_pairs[r["phase"]].append((idx[r["joint_a"]], idx[r["joint_b"]]))
    ctx.classes = {
        (r["phase"], r["class"]): float(r["mean_abs_r"])
        for r in rows(_use(ctx, ctx.out2, stage1b / "structure_classes.csv"))
    }
    ctx.struct = {r["phase"]: r for r in rows(_use(ctx, ctx.out2, stage1b / "structure_test.csv"))}
    ctx.homo = rows(_use(ctx, ctx.out2, stage1b / "homologous_pairs.csv"))
    ctx.fid = {p: [] for p in ctx.keys}
    for r in rows(_use(ctx, ctx.out2, stage1b / "fidelity_episodes.csv")):
        if r["D"]:
            ctx.fid[r["phase"]].append(float(r["D"]))
    ctx.thr = {
        r["phase"]: r for r in rows(_use(ctx, ctx.out2, stage1b / "fidelity_thresholds.csv"))
    }
    ctx.xy = _layout(ctx)
    return ctx


def run(stage1, stage1b, draft=None):
    stage1, stage1b = Path(stage1), Path(stage1b)
    rec = json.loads((stage1b / "run.json").read_text(encoding="utf-8"))
    if not any(stage1.name in i["version"] for i in rec["inputs"]):
        raise ValueError("the stage-1b run was not made from this stage-1 run")
    ctx = load(stage1, stage1b, draft)
    base._font()
    for f in (fig1, fig2, fig3, fig4, fig5):
        f(ctx)
    sha, dirty = rf.git_commit()
    for folder in (ctx.out1, ctx.out2):
        manifest = {
            "status": "EXPLORATORY_BEFORE_PROFILE_AGREEMENT",
            "created_at": datetime.now(UTC).isoformat(),
            "git_commit": sha,
            "git_dirty": dirty,
            "script": "src/g1_failure/graph/motion_coordination_redraw.py",
            "new_statistics": "none (redraw of run files)",
            "inputs": [
                {"path": p, "sha256": s} for p, s in sorted(ctx.inputs.get(folder, {}).items())
            ],
            "outputs": [
                {"path": p.name, "sha256": rf.sha256(p)} for p in ctx.written.get(folder, [])
            ],
        }
        (folder / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return ctx.out1, ctx.out2


if __name__ == "__main__":
    args = sys.argv[1:]
    draft = None
    if "--draft" in args:
        k = args.index("--draft")
        draft = args[k + 1]
        del args[k : k + 2]
    if len(args) != 2:
        print(__doc__)
        sys.exit(2)
    for folder in run(args[0], args[1], draft):
        print(folder)
