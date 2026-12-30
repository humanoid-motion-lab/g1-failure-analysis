"""Figures of the A07 stage-1b run (visualisation only; numbers come from the run)."""

import numpy as np

from g1_failure.graph import failure_relation_figures as base

plt = base.plt
WHAT = "실제 관절 속도(측정 위치의 시간 미분)끼리의 상관이며, 추종 오차가 아님"
NOTE = "탐색 결과(공통 프로필 합의 전). 정상 64. 관측된 패턴이며 원인은 미확정"
CLASS_KO = {
    "neighbour": "같은 팔다리·가까운 관절(1–2칸)",
    "same_limb": "같은 팔다리·먼 관절(3칸+)",
    "cross_limb": "다른 부위끼리",
}
CLASS_COLOR = {"neighbour": "#c0392b", "same_limb": "#e8a0a0", "cross_limb": "#999999"}


def _save(fig, out, name, written):
    path = out / f"{name}.png"
    if path.exists():
        raise FileExistsError(path)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    written.append(path)


def structure_figure(out, keys, labels, class_rows, test_rows, homo_rows, written):
    base._font()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(20, 8), gridspec_kw={"width_ratios": [1.2, 1]})
    x = np.arange(len(keys))
    w = 0.26
    for n, c in enumerate(CLASS_KO):
        vals = [
            next(r["mean_abs_r"] for r in class_rows if r["phase"] == p and r["class"] == c) or 0
            for p in keys
        ]
        a1.bar(x + (n - 1) * w, vals, w, color=CLASS_COLOR[c], label=CLASS_KO[c])
    for i, p in enumerate(keys):
        t = next(r for r in test_rows if r["phase"] == p)
        a1.annotate(
            f"ρ {t['rho']:+.2f}\np(Holm) {t['p_holm']:.3f}\n{t['verdict']}",
            (i, 0),
            xytext=(0, -62),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=10,
        )
    a1.set_xticks(x, [labels[p] for p in keys], fontsize=13)
    a1.set_ylabel("평균 |r| (집단 그래프)", fontsize=12)
    a1.set_title("URDF에서 가까운 관절일수록 더 같이 움직이는가", fontsize=15)
    a1.legend(fontsize=11, frameon=False)
    joints = sorted(
        {r["joint"] for r in homo_rows}, key=lambda j: [r["joint"] for r in homo_rows].index(j)
    )
    names = [next(r["name"] for r in homo_rows if r["joint"] == j) for j in joints]
    mat = np.full((len(joints), len(keys)), np.nan)
    for r in homo_rows:
        if r["r_group"] is not None:
            sign = 1 if r["body_direction"] == "거울 대칭으로 같이" else -1
            mat[joints.index(r["joint"]), keys.index(r["phase"])] = sign * abs(r["r_group"])
    im = a2.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for i in range(len(joints)):
        for j in range(len(keys)):
            if np.isfinite(mat[i, j]):
                a2.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=9)
    a2.set_xticks(range(len(keys)), [labels[p] for p in keys], fontsize=12)
    a2.set_yticks(range(len(joints)), names, fontsize=11)
    a2.set_title(
        "왼쪽–오른쪽 같은 관절: 몸 기준 방향\n(빨강 = 거울 대칭으로 같이, 파랑 = 엇갈림)",
        fontsize=14,
    )
    fig.colorbar(im, ax=a2, fraction=0.04, label="몸 기준 부호 × |r|")
    fig.text(
        0.5,
        -0.12,
        f"{WHAT}\n몸 기준 방향: 좌우 URDF 축이 같아 오른쪽 옆·돌림 관절은 부호를 "
        f"뒤집어 읽음\nρ: 관절 쌍 406개의 |z|와 URDF 사슬 거리의 순위 상관(관절 이름 "
        f"섞기 10000회 대조). 음수 = 가까울수록 강함\n{NOTE}",
        ha="center",
        fontsize=11,
        color="#444444",
    )
    _save(fig, out, "fig4_urdf_structure", written)


def fidelity_figure(out, keys, labels, fid_rows, thr_rows, written):
    base._font()
    fig, ax = plt.subplots(figsize=(14, 7))
    for i, p in enumerate(keys):
        d = [r["D"] for r in fid_rows if r["phase"] == p and r["D"] is not None]
        if d:
            jitter = np.random.default_rng(i).uniform(-0.15, 0.15, len(d))
            ax.scatter(np.full(len(d), i) + jitter, d, s=18, color="#555555", alpha=0.7)
        t = next(r for r in thr_rows if r["phase"] == p)
        if t["D_threshold_q95"] is not None:
            ax.plot([i - 0.3, i + 0.3], [t["D_threshold_q95"]] * 2, color="#c0392b", lw=3)
            ax.text(
                i + 0.32,
                t["D_threshold_q95"],
                f"{t['D_threshold_q95']:.2f}",
                va="center",
                fontsize=10,
                color="#c0392b",
            )
        ax.text(
            i,
            -0.05,
            f"관련 쌍 {t['n_related_pairs']}개",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=10,
        )
    ax.set_xticks(range(len(keys)), [labels[p] for p in keys], fontsize=13)
    ax.tick_params(axis="x", pad=22)
    ax.set_ylabel("협응 이탈 D (관련 쌍 Fisher z의 정상 평균과의 차이, RMS)", fontsize=12)
    ax.set_title("에피소드별 협응 이탈 점수와 패널티 기준 후보(빨간 선: 정상 95%)", fontsize=15)
    fig.text(
        0.5,
        -0.1,
        f"{WHAT}\n관련 쌍 = 1단계 안정 쌍 중 URDF상 같은 팔다리에서 3칸 이내. 정상 "
        f"평균은 자기 에피소드를 뺀 값\n기준선은 정상 오경보 5%가 되도록 정한 후보. 실패 "
        f"검출력은 아직 모름(2단계)\n{NOTE}",
        ha="center",
        fontsize=11,
        color="#444444",
    )
    _save(fig, out, "fig5_fidelity_scores", written)
