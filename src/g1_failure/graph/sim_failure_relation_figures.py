"""Figures for the A04 exploratory synthetic-failure relation run (visualisation only)."""

from pathlib import Path

import numpy as np

from g1_failure.graph import failure_relation_figures as base

plt = base.plt
LABEL_KO = {
    "SUCCESS": "성공",
    "LIFT_SLIP": "들다 미끄러짐",
    "DROP": "떨어뜨림",
    "NO_CONTACT": "접촉 없음",
    "ONE_HAND": "한 손",
    "FALL": "넘어짐",
    "TOPPLE": "쓰러뜨림",
    "OTHER_FAIL": "기타 실패",
}
METRIC_KO = {
    "global_strength": "전체 연결 강도",
    "modularity": "모듈성(부위 분할)",
    "cell:left_arm|right_arm": "왼팔–오른팔 강도",
    "left_arm_trunk": "왼팔–몸통 강도",
}


def draw_all(out, ctx, primary, sim_r, real, sim_real, p1, density):
    base._font()
    out = Path(out)
    joints, regions, order = ctx.joint_ids, ctx.regions, ctx.region_order
    n_fail = sum(1 for r in ctx.runs if r.label != ctx.success)
    n_ok = len(ctx.runs) - n_fail

    sub = "팔 " if len(joints) == 14 else "몸통 "
    # 1. graphs: simulation and the Trash run restricted to the arm joints
    panels = [
        (sim_r["success"], f"시뮬 성공 (run {n_ok})"),
        (sim_r["failure"], f"시뮬 실패 (run {n_fail})"),
        (real["normal"], f"실측 정상 참조 ({sub}{len(joints)}관절)"),
        (real["failure_first"], f"실측 실패 첫 시도 ({sub}{len(joints)}관절)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(19, 5.4))
    for ax, (r, title) in zip(axes, panels, strict=True):
        base.draw_graph(ax, joints, regions, order, r, density, title)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=base.REGION_COLOR[k], label=base.REGION_KO[k])
        for k in order
    ]
    handles += [
        plt.Line2D([], [], color="#b2182b", label="양의 상관"),
        plt.Line2D([], [], color="#2166ac", label="음의 상관"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False)
    fig.suptitle(
        f"{sub}관절 관계 그래프: 추종 편차, 조이기(닫힘) -1~+3 s 창,"
        f" 상위 {int(density * 100)}% 연결만 표시 (시뮬 합성 데이터와 실측은 따로 계산, 탐색적)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(out / "fig1_arm_graphs_sim_and_real.png", dpi=160)
    plt.close(fig)

    # 2. per-run metrics by label (nominal success separated)
    groups = [("SUCCESS(nominal)", lambda r: r.label == "SUCCESS" and r.family == "nominal")]
    groups += [("SUCCESS(기타 계열)", lambda r: r.label == "SUCCESS" and r.family != "nominal")]
    labels = sorted({r.label for r in ctx.runs if r.label != ctx.success})
    groups += [(lab, lambda r, lab=lab: r.label == lab) for lab in labels]
    holm = {r["metric"]: r for r in p1}
    names_m = [m for m in METRIC_KO if m in next(iter(primary["metrics"].values()))]
    fig, axes = plt.subplots(1, len(names_m), figsize=(5.7 * len(names_m), 4.8))
    for ax, name in zip(axes, names_m, strict=True):
        rng = np.random.default_rng(0)
        for k, (gname, pick) in enumerate(groups):
            vals = [primary["metrics"][r.run_id][name] for r in ctx.runs if pick(r)]
            color = "#2ca02c" if gname.startswith("SUCCESS") else "#d62728"
            ax.scatter(k + rng.uniform(-0.15, 0.15, len(vals)), vals, s=9, alpha=0.5, color=color)
            if vals:
                ax.hlines(np.nanmean(vals), k - 0.3, k + 0.3, color="black", lw=2)
        names = [
            LABEL_KO.get(g.split("(")[0], g) + ("\n" + g.split("(")[1][:-1] if "(" in g else "")
            for g, _ in groups
        ]
        ax.set_xticks(range(len(groups)), names, fontsize=7, rotation=30)
        row = holm.get(name, {})
        ax.set_title(
            f"{METRIC_KO[name]}\n같은 계열 안 실패-성공 차"
            f" {row.get('difference', float('nan')):+.3f},"
            f" Holm p {row.get('p_holm', float('nan')):.3f}",
            fontsize=9,
        )
    fig.suptitle("시뮬 run별 지표 (검은 선: 평균; 결과 라벨별)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / "fig2_sim_metrics_by_label.png", dpi=160)
    plt.close(fig)

    # 3. sim vs real, joint pairs
    iu = np.triu_indices(len(joints), k=1)
    sim_by = {r["comparison"]: r for r in sim_real}
    pairs = [
        (sim_r["success"], real["normal"], "sim success vs real normal", "시뮬 성공", "실측 정상"),
        (
            sim_r["failure"],
            real["failure_first"],
            "sim failure vs real failure_first",
            "시뮬 실패",
            "실측 실패 첫 시도",
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, (a, b, key, xa, xb) in zip(axes, pairs, strict=True):
        ax.scatter(a[iu], b[iu], s=12, alpha=0.6, color="#4c72b0")
        ax.axhline(0, color="grey", lw=0.5)
        ax.axvline(0, color="grey", lw=0.5)
        row = sim_by[key]
        ax.set_xlabel(f"{xa}: 관절 쌍 r", fontsize=9)
        ax.set_ylabel(f"{xb}: 관절 쌍 r", fontsize=9)
        ax.set_title(
            f"{xa} 대 {xb} (관절 쌍 {row['n_pairs']}개)\n"
            f"Spearman {row['spearman_over_pairs']:+.2f},"
            f" Mantel p {row['mantel_p']:.3f}",
            fontsize=9,
        )
    fig.suptitle(f"시뮬과 실측의 {sub}관계 구조 유사도 (기술 결과, 과제가 다름)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / "fig3_sim_real_similarity.png", dpi=160)
    plt.close(fig)
