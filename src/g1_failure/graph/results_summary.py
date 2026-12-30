# ruff: noqa: E501  (Korean figure captions and HTML text are kept on one line each)
"""A04 results summary: five overview figures and one HTML page from existing run files.

Usage: python -m g1_failure.graph.results_summary [--outputs <outputs root>] [--a07-outputs <root>]
       [--stage1-outputs <root of the real-action replay runs, A06>]

No new statistics: every number comes from an existing run file listed in SOURCES (plus the
episode signals for the drawn tracking-error traces of figure 2, and episodes.jsonl phase
boundaries for the time since pick start). No judging sheet is read; failure types come from
the run results. Writes a new folder outputs/A04/<time>-a04-results-summary-<id>/ with
PNG (300 dpi) and SVG per figure, A04_RESULTS_SUMMARY.html and manifest.json.

A07 section (2026-12-30): joint-VELOCITY coordination (a different signal from the A04 tracking
deviation). Its figures are the figures_v2 redraws of the A07 runs in A07_SOURCES (copied, SHA
checked against their manifests); the stated numbers are checked against the run files.
"""

import csv
import html
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.graph import failure_relations as fr
from g1_failure.graph import p1_order_checks as po
from g1_failure.graph import readable_figures as rf
from g1_failure.graph import stage1_replay_summary as s1s
from g1_failure.reference import data

plt = rf.plt
WT = Path(__file__).resolve().parents[3]
REAL_BASE = WT / "configs/a04_failure_relations_exploratory.json"
SOURCES = {
    "graph_features": "A04/20261228T115406Z-a04-graph-features-exploratory-v2-real-cb9edb22",
    "window_similarity": "A04/20261229T002428Z-a04-window-similarity-exploratory-real-45138fdf",
    "failure_types": "A04/20261229T004307Z-a04-failure-type-graphs-exploratory-real-043b99e7",
    "null_checks": "A04/20261229T012314Z-a04-graph-null-checks-exploratory-real-a498abc3",
    "p1_order": "A04/20261229T050121Z-a04-p1-order-checks-exploratory-real-345ceaad",
    "success_graphs": "A04/20261229T051058Z-success-graphs-n64-B-3f5d5022",
    "envelope_v4": "A03/20261218T073936Z-t1-1-envelope-calibration-v4-b50632df",
    "joint_offset": "A04/20261229T054521Z-a04-joint-offset-check-811fcbe0",
    "interaction": "A04/20261229T062542Z-a04-interaction-exploratory-v2-real-414aad73",
    "sim_graph_features": "A04/20261228T115437Z-a04-graph-features-exploratory-v2-sim-9e7ffa14",
    "sim_window_similarity": "A04/20261229T002447Z-a04-window-similarity-exploratory-sim-0895ba89",
    "sim_failure_types": "A04/20261229T004337Z-a04-failure-type-graphs-exploratory-sim-f5557158",
}
A07_SOURCES = {
    "a07_stage1": "A07/20261230T013036Z-a07-motion-coordination-stage1-a0ce796a",
    "a07_stage1b": "A07/20261230T014614Z-a07-urdf-coordination-stage1b-4a31f2bc",
}
A07_STAGE2 = "A07/20261230T023107Z-a07-motion-coordination-stage2-aabb72d2"
A07_STAGE2_CONFIG_SHA = "ea149a1377df4962e3867d83635c20a97b99a78955226fa09187325fd0ca4e28"
A07_FIGS = [
    ("a07_stage1", "fig1_coordination_graphs", "A07-1. 단계별 관절 협응 그래프"),
    ("a07_stage1", "fig2_stable_triangles", "A07-2. 단계별 안정 삼각형 (패턴 기술)"),
    ("a07_stage1", "fig3_balance_vs_null", "A07-3. 균형 비율과 우연 기준"),
    ("a07_stage1b", "fig4_urdf_structure", "A07-4. URDF 관절 구조와 협응"),
    ("a07_stage1b", "fig5_fidelity_scores", "A07-5. 협응 이탈 점수 D와 패널티 기준 후보"),
]
A07_MEANING = {
    "fig1_coordination_graphs": "단계마다 같이 움직이는 관절이 다르다. 다가가기에서는 양팔(어깨) 흔들기, 집기와 투입에서는 양 엉덩이가 같이 접히고 무릎이 반대로 움직이는 쪼그려 앉기 패턴, 돌기에서는 엉덩이 돌림, 운반에서는 좌우 엉덩이가 엇갈리는 걸음 패턴이 가장 강하다.",
    "fig2_stable_triangles": "에피소드를 반으로 나눈 두 집단에서 같은 부호로 나온 관절 세 개 묶음이다. 대부분 '둘은 같이, 하나는 반대(+--)' 형태다. 이 그림은 단계별 협응 패턴을 보여 주는 기술이며, 통계적 구조가 있다는 주장이 아니다.",
    "fig3_balance_vs_null": "관절 움직임의 관계 자체는 진짜다(위상 무작위 대리 신호에서는 삼각형이 0개). 하지만 균형 비율은 실제도 1.00, 같은 세기의 무작위 상관 행렬도 1.00이다. 상관 행렬의 수학적 성질 때문에 강한 선의 삼각형은 저절로 균형이 되므로, 균형 비율로는 협응 구조를 말할 수 없다.",
    "fig4_urdf_structure": "URDF에서 가까운 관절일수록 더 같이 움직인다(운반 제외 4단계, 미리 정한 크기 기준 통과). 다만 가장 강한 관계는 오히려 왼쪽과 오른쪽의 같은 관절(양 엉덩이·양 어깨) 사이에 있다. 몸 기준으로 보면 집기·투입은 거울 대칭으로 같이, 다가가기·운반의 엉덩이는 엇갈린다.",
    "fig5_fidelity_scores": "관련 관절 쌍이 정상처럼 함께 움직였는지를 재는 점수 D의 정상 분포와 패널티 기준 후보(정상 95%)다. 기준선은 정상 오경보 5%가 되도록 정한 값이다. 실패를 잡아내는지는 2단계(A07-6)에서 확인했고, 유도 실패와 정상의 차이는 확인되지 않았다. 창이 짧을수록 D가 크므로 보상에 쓰려면 창 길이를 고정하거나 길이별 기준이 필요하다.",
}
SIM_TAG = "시뮬 합성 실패(SIM_FAILURE) - 실제 로봇 실패가 아님"
SIM_LABEL_KO = {
    "SUCCESS": "성공",
    "NO_CONTACT": "닿지 못함",
    "LIFT_SLIP": "드는 중 미끄러짐",
    "DROP": "떨어뜨림",
    "ONE_HAND": "한 손 이탈",
    "FALL": "넘어짐(균형)",
    "TOPPLE": "상자 넘어짐",
    "OTHER_FAIL": "기타 실패",
}
SIM_LABEL_COLOR = {
    "SUCCESS": "#2c6fbb",
    "NO_CONTACT": "#7f3c8d",
    "LIFT_SLIP": "#e67e22",
    "DROP": "#c0392b",
    "ONE_HAND": "#d4a017",
    "FALL": "#555555",
    "TOPPLE": "#8c564b",
    "OTHER_FAIL": "#aaaaaa",
}
FAMILY_KO = {
    "nominal": "기본(섭동 없음)",
    "heavy": "무거운 상자",
    "low_friction": "낮은 마찰",
    "weak_squeeze": "약하게 쥠",
    "early_release": "일찍 놓음",
    "push": "밀기",
    "carry_walk": "들고 걷기",
    "box_pos_error": "상자 위치 오차",
    "one_hand_offset": "한 손 위치 오차",
}


def metric_ko(feature, sim=False):
    if feature == "template_distance":
        return "기준 평균과 다른 정도 (" + (
            "시뮬 기본 성공 평균 기준)" if sim else "정상 평균 기준)"
        )
    return rf.METRIC_KO.get(feature, feature).replace("\n", " ")


CLASS_KO = {
    "SESSION_WIDE": "세션 전체의 일정한 어긋남으로 보임",
    "FAILURE_ONLY": "실패 구간에 국한됨",
    "NEITHER": "세션 전체 어긋남도, 실패 구간 국한도 아님",
}
SEGMENTS = Path(
    "~/humanoid-wt-causes/outputs/A03/20261222T051624Z-failure-application-v2-c047c3dc/segments.csv"
).expanduser()
MANNER_KO = {
    "NO_REACH": "손이 닿지 못함",
    "EMPTY_CLOSE": "닿았지만 빈손으로 쥠",
    "SLIP_OR_DROP": "잡았다가 미끄러짐·떨어뜨림",
    "INDUCED_RELEASE": "일부러 놓음(유도)",
}
MANNERS = list(MANNER_KO)
INTERPRETABLE = ["mean_clustering", "global_efficiency", "mean_abs_r"]
DESCRIPTIVE = ["detected_modularity", "n_modules", "ari_vs_regions", "template_distance"]
STATE_COLOR = {"failure_first": "#c0392b", "regrasp_first": "#e67e22", "normal": "#2c6fbb"}
STATE_CMAP = {"failure_first": "Reds", "regrasp_first": "Oranges", "normal": "Blues"}
BAND_K = 2.0  # band = reference median +- 2 x robust SD (1.4826 MAD + floor)
TOP_JOINTS = 4


def rows(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class Ctx:
    pass


def _save(fig, ctx, name):
    for ext, kw in (("png", {"dpi": 300}), ("svg", {})):
        path = ctx.out / f"{name}.{ext}"
        if path.exists():
            raise FileExistsError(path)
        fig.savefig(path, bbox_inches="tight", facecolor="white", **kw)
        ctx.written.append(path)
    plt.close(fig)


def _caption(fig, lines, source, y=-0.02):
    fig.text(
        0.5,
        y,
        "\n".join(lines),
        ha="center",
        va="top",
        fontsize=11,
        color="#333333",
        linespacing=1.5,
    )
    fig.text(
        0.99,
        y - 0.035 * (len(lines) + 1),
        f"출처: {source}",
        ha="right",
        va="top",
        fontsize=8,
        color="#777777",
    )


def use(ctx, path):
    path = Path(path)
    ctx.inputs[str(path)] = rf.sha256(path)
    return path


def check(ctx, name, ok, evidence):
    ctx.checks.append({"check": name, "ok": bool(ok), "evidence": evidence})


# ---- shared facts ----------------------------------------------------------------------------
def paired_types(ctx):
    """{episode: manner} of the 17 paired episodes (first attempt with both windows)."""
    win = rows(use(ctx, ctx.src["null_checks"] / "windows.csv"))
    f = {int(r["episode"]) for r in win if r["group"] == "failure_first"}
    g = {int(r["episode"]) for r in win if r["group"] == "regrasp_first"}
    seg = [r for r in rows(use(ctx, SEGMENTS)) if r["criterion"] == "B" and r["anchor_frame"]]
    first = {
        int(r["episode"]): r
        for r in seg
        if r["kind"] == "failure_attempt" and r["attempt"] and float(r["attempt"]) == 1
    }
    return {e: first[e]["manner"] for e in sorted(f & g)}, first, seg


# ---- figure 1 --------------------------------------------------------------------------------
def fig1(ctx):
    types, _, _ = paired_types(ctx)
    desc = {
        r["manner"]: int(r["n_paired"])
        for r in rows(use(ctx, ctx.src["failure_types"] / "descriptive_types.csv"))
    }
    counts = {m: sum(1 for v in types.values() if v == m) for m in MANNERS}
    check(
        ctx,
        "fig1 type counts equal failure-type run descriptive_types n_paired",
        counts == {m: desc.get(m, 0) for m in MANNERS},
        json.dumps(counts),
    )
    check(ctx, "fig1 paired episodes = 17", len(types) == 17, str(len(types)))
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.5, 1]})
    names = [MANNER_KO[m] for m in MANNERS]
    vals = [counts[m] for m in MANNERS]
    bars = a.barh(names[::-1], vals[::-1], color="#c0392b")
    for bar, v in zip(bars, vals[::-1], strict=True):
        a.text(v + 0.15, bar.get_y() + bar.get_height() / 2, f"{v}개", va="center", fontsize=12)
    a.set_xlim(0, max(vals) + 2)
    a.set_xlabel("에피소드 수")
    a.set_title(
        f"일부러 만든 실패(유도 실패) {len(types)}개 에피소드:\n첫 실패가 어떤 모양이었나",
        fontsize=13,
    )
    a.spines[["top", "right"]].set_visible(False)
    b.axis("off")
    b.set_title("정상 데이터 안에서 따로 발견된 경우", fontsize=13)
    items = [
        (
            "자연 실패 (판정 기록 있음)",
            "6, 7, 36",
            "#8e44ad",
            "유형별 집계는 run 결과에 없어 여기서는 나누지 않음",
        ),
        (
            "자연 실패 (유형 미판정)",
            "24, 53, 73, 76",
            "#bbbbbb",
            "12-21 전수 검수에서 실패로 확정, 실패 구간·유형 판정 없음",
        ),
        ("회복 시연", "56", "#16a085", "실패 뒤 회복을 보여 주는 시연"),
    ]
    for k, (label, eps, color, note) in enumerate(items):
        y = 0.82 - k * 0.3
        b.add_patch(
            plt.Rectangle(
                (0.0, y - 0.09), 0.06, 0.18, color=color, transform=b.transAxes, clip_on=False
            )
        )
        b.text(0.09, y + 0.04, f"{label}: {eps}", fontsize=12.5, transform=b.transAxes, va="center")
        b.text(
            0.09, y - 0.06, note, fontsize=10, color="#555555", transform=b.transAxes, va="center"
        )
    _caption(
        fig,
        [
            "왼쪽: 유도 실패 짝 에피소드(실패 첫 시도와 첫 재파지가 모두 있는 17개)의 첫 실패 유형. "
            "판정자 1인 영상 판정(taxonomy v1).",
            "오른쪽: 정상 72개 중 실패가 섞여 정상 집단(64개)에서 뺀 8개.",
        ],
        f"{SOURCES['failure_types']}, {SOURCES['null_checks']}, failure-apply v2 segments",
    )
    _save(fig, ctx, "fig1_failure_types")
    ctx.facts["types"] = counts


# ---- figure 2 --------------------------------------------------------------------------------
def ankle_facts(ctx):
    """Right ankle roll by segment from the joint-offset-check run (no new statistics)."""
    jo = ctx.src["joint_offset"]
    summ = {
        r["segment"]: r
        for r in rows(use(ctx, jo / "summary.csv"))
        if r["joint"] == "right_ankle_roll_joint"
    }
    ranked = rows(use(ctx, jo / "joints_ranked.csv"))
    per = [
        r for r in rows(use(ctx, jo / "per_episode.csv")) if r["joint"] == "right_ankle_roll_joint"
    ]
    low = {
        g: (
            sum(
                float(r["mean_error_rad"]) < -0.15
                for r in per
                if r["group"] == g and r["segment"] == s
            ),
            sum(r["group"] == g and r["segment"] == s for r in per),
        )
        for g, s in (("induced", "failure"), ("normal", "normal_B"))
    }
    ra = next(r for r in ranked if r["joint"] == "right_ankle_roll_joint")
    shifts = [abs(float(summ[s]["shift"])) for s in ("failure", "regrasp", "post_pick")]
    f = {
        "segments": {
            s: {
                k: summ[s][k]
                for k in (
                    "induced_mean_rad",
                    "normal_mean_rad",
                    "induced_frac_outside",
                    "normal_frac_outside",
                    "shift",
                )
            }
            for s in summ
        },
        "class": ra["class"],
        "shift_range": [min(shifts), max(shifts)],
        "below_minus_0.15": low,
        "session_wide_joints": [r["joint"] for r in ranked if r["class"] == "SESSION_WIDE"],
        "failure_only_joints": [r["joint"] for r in ranked if r["class"] == "FAILURE_ONLY"],
    }
    check(
        ctx,
        "fig2 ankle line: no joint is SESSION_WIDE and right ankle roll is NEITHER in the offset run",
        not f["session_wide_joints"] and ra["class"] == "NEITHER",
        f"SESSION_WIDE {f['session_wide_joints']}, right ankle roll {ra['class']}",
    )
    ext = {
        s: {
            int(r["episode"])
            for r in per
            if r["group"] == "induced" and r["segment"] == s and float(r["mean_error_rad"]) < -0.15
        }
        for s in ("failure", "regrasp")
    }
    seg_rows = [r for r in rows(use(ctx, SEGMENTS)) if r["criterion"] == "B"]
    dep = {}
    for s, name in (("failure", "attempt1"), ("regrasp", "regrasp1")):
        rr = [r for r in seg_rows if r["segment"] == name]
        hit = [r for r in rr if r["right_leg_departed"] == "True"]
        dep[s] = {
            "n": len(rr),
            "right_leg_departed": len(hit),
            "departed_with_large_ankle_offset": sorted(
                int(r["episode"]) for r in hit if int(r["episode"]) in ext[s]
            ),
            "departure_s": sorted(float(r["right_leg_departure_s"]) for r in hit),
        }
    f["envelope_right_leg"] = dep
    allsum = rows(use(ctx, jo / "summary.csv"))
    shifted = {}
    for r in allsum:
        if r["shifted"] == "True":
            shifted.setdefault(r["segment"], []).append(r["joint"])
    left = [
        j
        for j in {r["joint"] for r in allsum}
        if j.startswith(("left_shoulder", "left_elbow", "left_wrist", "left_hand"))
    ]
    f["shifted_by_segment"] = shifted
    f["left_arm_hand_shifted"] = {
        sg: sorted(j for j in js if j in left) for sg, js in shifted.items()
    }
    times = dep["failure"]["departure_s"] + dep["regrasp"]["departure_s"]
    f["departure_s_range"] = [min(times), max(times)]
    check(
        ctx,
        "HTML ankle box statements match the offset run",
        f["failure_only_joints"] == ["left_hand_thumb_1_joint", "left_hand_index_0_joint"]
        and len(shifted.get("post_pick", [])) == 15
        and not shifted.get("pre_pick")
        and f["left_arm_hand_shifted"].get("post_pick")
        == ["left_elbow_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"]
        and f["left_arm_hand_shifted"].get("failure")
        == ["left_hand_index_0_joint", "left_hand_thumb_1_joint"]
        and not f["left_arm_hand_shifted"].get("regrasp")
        and min(times) > -1.0,
        f"failure-only {f['failure_only_joints']}, post-pick shifted {len(shifted.get('post_pick', []))}, left arm/hand {f['left_arm_hand_shifted']}, departures {times}",
    )
    ctx.facts["right_ankle_roll"] = f
    return f


def fig2(ctx):
    types, first, seg = paired_types(ctx)
    ak = ankle_facts(ctx)
    reps = {}
    for m in MANNERS:
        eps = sorted(e for e, v in types.items() if v == m)
        if eps:
            reps[m] = eps[0]  # rule fixed before looking: smallest episode number in the type
    base = json.loads(REAL_BASE.read_text(encoding="utf-8"))
    paths = {k: fr.pinned(v, k) for k, v in base["inputs"].items() if k != "judgements"}
    frozen = json.loads(paths["frozen_config"].read_text(encoding="utf-8"))
    fa = json.loads(paths["failure_application_config"].read_text(encoding="utf-8"))
    fps = frozen["fps"]
    floor = frozen["tracking"]["mad_floor_rad"]
    debounce = frozen["criteria"][fa["roles"]["closure"]]["debounce_frames"]
    finputs = {k: fr.expand(v["path"]) for k, v in frozen["inputs"].items()}
    meta = data.read_meta(finputs["episodes_jsonl"])
    eps = data.load_episodes(
        finputs["a02_parquet"],
        finputs["frame_channels"],
        meta,
        sorted(reps.values()),
        frozen["joints"],
        fps,
        (),
        fa["channel_exclusions"]["hand_command_elements"],
    )
    ref = rows(
        use(ctx, ctx.src["envelope_v4"] / "criterion_B-nobase/preserved/tracking_reference.csv")
    )
    stats = {}
    for r in ref:
        stats.setdefault(r["joint"], {})[int(r["bin"])] = (
            float(r["median_rad"]),
            float(r["mad_rad"]),
        )
    bin_frames, t0 = 10, -1.0
    fig, axes = plt.subplots(len(reps), TOP_JOINTS, figsize=(18, 3.4 * len(reps)), squeeze=False)
    for row, (m, e) in enumerate(reps.items()):
        ep = eps[e]
        anchor = int(float(first[e]["anchor_frame"]))
        spans = po.closure_spans(ep.hand_closed, ep.frame, debounce)
        release = po.release_after(spans, anchor)
        rel = (ep.frame - anchor) / fps
        sel = (rel >= t0) & (rel < 3.0)
        b = np.floor((rel[sel] - t0) * fps / bin_frames).astype(int)
        err = ep.target - ep.position
        scores = {}
        for j, med in stats.items():
            col = frozen["joints"].index(j)
            m_ = np.array([med.get(k, (np.nan, np.nan))[0] for k in b])
            s_ = np.array([1.4826 * med.get(k, (np.nan, np.nan))[1] + floor for k in b])
            out = np.abs(err[sel, col] - m_) > BAND_K * s_
            scores[j] = (float(np.nanmean(out)), m_, s_, err[sel, col])
        top = sorted(scores, key=lambda j: -scores[j][0])[:TOP_JOINTS]
        x = rel[sel]
        a0 = (int(float(first[e]["first_frame"])) - anchor) / fps
        a1 = (int(float(first[e]["last_frame"])) - anchor) / fps
        for k, j in enumerate(top):
            ax = axes[row, k]
            frac, m_, s_, y = scores[j]
            ax.axvspan(max(a0, t0), min(a1, 3.0), color="#999999", alpha=0.10, lw=0)
            ax.fill_between(
                x,
                m_ - BAND_K * s_,
                m_ + BAND_K * s_,
                color="#2c6fbb",
                alpha=0.18,
                lw=0,
                label="정상 범위",
            )
            ax.plot(x, m_, color="#2c6fbb", lw=0.8, alpha=0.6)
            ax.plot(x, y, color="#c0392b", lw=1.8, label="이 에피소드")
            ax.axvline(0, color="black", lw=1.2, ls="--")
            if release is not None and (release - anchor) / fps < 3.0:
                ax.axvline((release - anchor) / fps, color="black", lw=1, ls=":")
            ax.set_xlim(t0, 3.0)
            ax.set_title(f"{rf.joint_ko(j)} (범위 밖 {frac * 100:.0f}%)", fontsize=10.5)
            ax.tick_params(labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            if k == 0:
                ax.set_ylabel(f"에피소드 {e}\n추종 오차 (rad)", fontsize=10)
                ax.text(
                    0.0,
                    1.2,
                    f"{MANNER_KO[m]} (에피소드 {e})",
                    transform=ax.transAxes,
                    fontsize=12.5,
                    fontweight="bold",
                    ha="left",
                )
            if row == len(reps) - 1:
                ax.set_xlabel("손 닫힘 기준 시각 (초)", fontsize=9.5)
    axes[0, 0].legend(fontsize=9, frameon=False, loc="upper left")
    fig.tight_layout(h_pad=3.2)
    _caption(
        fig,
        [
            "대표 에피소드 규칙(그리기 전 고정): 유형마다 짝 에피소드 중 번호가 가장 작은 것. "
            "관절: 창 안에서 정상 범위 밖 프레임 비율이 높은 4개.",
            f"파란 띠 = 정상 참조(envelope v4, 72개)의 같은 시점 중앙값 ± {BAND_K:g}×(1.4826×MAD + 0.001) "
            "(약 95%). 점선 = 손 닫힘, 점 = 닫힘 풀림, 회색 = 실패 시도 구간.",
            f"오른 발목·옆 점검: pick 전 차이 없음, 실패 창·재파지 창·pick 후에 같은 방향으로 약하게 어긋남(정상 퍼짐의 {ak['shift_range'][0]:.1f}-{ak['shift_range'][1]:.1f}배) "
            f"→ {CLASS_KO[ak['class']]}. 대표 3개는 극단값(-0.15 rad 아래: 유도 {ak['below_minus_0.15']['induced'][0]}/{ak['below_minus_0.15']['induced'][1]}, "
            f"정상 {ak['below_minus_0.15']['normal'][0]}/{ak['below_minus_0.15']['normal'][1]}).",
        ],
        f"{SOURCES['envelope_v4']} (tracking_reference), {SOURCES['joint_offset']}, failure-apply v2 segments",
    )
    _save(fig, ctx, "fig2_failure_traces")
    ctx.facts["representatives"] = reps


# ---- figure 3 --------------------------------------------------------------------------------
def fig3(ctx):
    g = ctx.src["graph_features"]
    fig = plt.figure(figsize=(16, 7.5))
    a = fig.add_axes([0.0, 0.05, 0.42, 0.85])
    a.axis("off")
    # viz_gephi_png/real_normal.png shows every edge with English labels, so the top-25 view
    # is drawn from the same GEXF with the same fixed circular layout
    gx = rf.read_gexf(use(ctx, g / "gexf/real_normal.gexf"))
    rf.draw_joint_graph(a, gx, label_size=9, used_labels_only=True)
    a.set_aspect("equal")
    left_src = "gexf/real_normal.gexf"
    a.set_title("정상 파지 64개의 관절 관계\n(가장 강한 25쌍)", fontsize=13)
    nc = ctx.src["null_checks"]
    obs = {
        r["metric"]: r
        for r in rows(use(ctx, nc / "criterion2a_groups.csv"))
        if r["group"] == "normal"
    }
    summ = json.loads(use(ctx, nc / "summary.json").read_text(encoding="utf-8"))
    verdict = {v["metric"]: v["verdict"] for v in summ["feature_verdicts"]}
    metrics = INTERPRETABLE + DESCRIPTIVE
    for k, mtr in enumerate(metrics):
        ax = fig.add_axes([0.6, 0.86 - k * 0.12, 0.33, 0.07])
        r = obs[mtr]
        o, mu, sd = float(r["observed_mean"]), float(r["null_mean"]), float(r["null_sd"])
        good = mtr in INTERPRETABLE
        col = "#1e8449" if good else "#7f8c8d"
        ax.plot(
            [mu - 1.96 * sd, mu + 1.96 * sd], [0, 0], color="#bbbbbb", lw=9, solid_capstyle="butt"
        )
        ax.plot(o, 0, "o", color=col, markersize=11)
        lo, hi = min(o, mu - 1.96 * sd), max(o, mu + 1.96 * sd)
        pad = (hi - lo) * 0.25 or 0.01
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.text(
            -0.04,
            0,
            metric_ko(mtr),
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=10.5,
        )
        tag = "관계로 해석 가능(잠정)" if good else "기술적 요약으로만"
        ax.text(
            1.03,
            0,
            tag,
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=10,
            color=col,
            fontweight="bold",
        )
        check(
            ctx,
            f"fig3 verdict {mtr} matches null-check summary",
            ("해석 가능" in verdict[mtr]) == good,
            verdict[mtr],
        )
    fig.text(
        0.76, 0.97, "섞은 신호(대리 신호)로 만든 그래프와 비교: 정상 64", ha="center", fontsize=12.5
    )
    fig.text(
        0.76,
        0.935,
        "점 = 실제 값, 회색 막대 = 대리 신호 1000세트의 평균 ± 1.96 표준편차(약 95%)",
        ha="center",
        fontsize=9.5,
        color="#555555",
    )
    _caption(
        fig,
        [
            "빨강 선 = 두 관절 추종 오차가 같은 방향, 파랑 = 반대 방향. 초록 지표는 관절 신호를 섞어 관계를 없앤 대리 신호와 재배선 그래프보다 뚜렷이 다르고 민감도에서도 유지됨"
            "(9-4절). 회색 지표는 그렇지 않아 요약값으로만 씀.",
            "'관계'는 관절 사이 추종 오차의 공변까지만 뜻함(제어기 입력 공변일 수 있음).",
        ],
        f"{SOURCES['graph_features']} ({left_src}), {SOURCES['null_checks']}",
        y=0.0,
    )
    _save(fig, ctx, "fig3_relations_are_real")


# ---- figure 4 --------------------------------------------------------------------------------
def fig4(ctx):
    g = ctx.src["graph_features"]
    ga = rf.read_gexf(use(ctx, g / "gexf/real_failure_first.gexf"))
    gb = rf.read_gexf(use(ctx, g / "gexf/real_regrasp_first.gexf"))
    top = max(sorted((e["w"] for e in x["edges"]), reverse=True)[0] for x in (ga, gb))
    fig = plt.figure(figsize=(15, 12))
    for k, (gx, title) in enumerate(((ga, "실패한 첫 시도"), (gb, "다시 잡기(첫 재파지)"))):
        ax = fig.add_axes([0.02 + k * 0.5, 0.45, 0.46, 0.52])
        rf.draw_joint_graph(ax, gx, scale=top, label_size=8.5, used_labels_only=True)
        ax.set_title(f"{title} (가장 강한 25쌍)", fontsize=13)
        ax.set_aspect("equal")
        ax.axis("off")
    pg = [r for r in rows(use(ctx, g / "primary_global.csv")) if r["family"] == "global"]
    from scipy import stats as sps

    ax = fig.add_axes([0.25, 0.1, 0.5, 0.24])
    names, diffs, halfs = [], [], []
    for r in pg:
        n = int(r["n_units"])
        d, t = float(r["difference"]), float(r["t"])
        half = abs(d / t) * sps.t.ppf(0.975, n - 1) if t != 0 else float("nan")
        names.append(metric_ko(r["feature"]))
        diffs.append(d)
        halfs.append(half)
    y = np.arange(len(names))[::-1]
    ax.errorbar(
        diffs,
        y,
        xerr=[0 if not np.isfinite(h) else h for h in halfs],
        fmt="o",
        color="#333333",
        capsize=4,
    )
    ax.axvline(0, color="#999999", lw=1)
    ax.set_yticks(y, names, fontsize=10)
    ax.set_xlabel("실패 - 다시 잡기 (같은 에피소드 17개의 평균 차이, 막대 = 95% 신뢰구간)")
    ax.spines[["top", "right"]].set_visible(False)
    holm_min = min(float(r["p_holm"]) for r in pg)
    ax.set_title(f"그래프 지표 6개 모두 차이 없음 (보정 p 최소 {holm_min:.2f})", fontsize=12.5)
    check(
        ctx,
        "fig4 all six Holm p >= 0.05",
        all(float(r["p_holm"]) >= 0.05 for r in pg),
        f"min Holm {holm_min:.4f}",
    )
    nbs = json.loads(use(ctx, g / "nbs.json").read_text(encoding="utf-8"))["3.0"]
    comp = max(nbs["components"], key=lambda c: c["size"])
    nc = ctx.src["null_checks"]
    cov = json.loads(use(ctx, nc / "summary.json").read_text(encoding="utf-8"))["nbs"][
        "mean_abs_r_covariate"
    ]
    s2 = next(
        r
        for r in rows(use(ctx, nc / "sensitivity_contrasts.csv"))
        if r["variant"] == "truncate_2s" and r["test"] == "nbs"
    )
    loo = [int(float(r["nbs_covariate_largest"])) for r in rows(use(ctx, nc / "leave_one_out.csv"))]
    p2 = float(s2["mean_abs_r_covariate_p_fwer"])
    check(
        ctx,
        "fig4 NBS line equals 9-4 (covariate largest 12, p 0.0024; 2 s p >= 0.05; leave-one-out 6-19)",
        (cov["largest"], round(cov["p_fwer"], 4), p2 >= 0.05, min(loo), max(loo))
        == (12, 0.0024, True, 6, 19),
        f"largest {cov['largest']}, p {cov['p_fwer']:.4f}; 2 s p {p2:.3f}; LOO {min(loo)}-{max(loo)}",
    )
    fig.text(
        0.5,
        0.415,
        f"보조 결과(NBS, |t| > 3): 차이가 큰 관절 쌍 묶음 {comp['size']}쌍, 보정 p {comp['p_fwer']:.4f}. "
        "관절 쌍 중 어딘가에 차이가 있다는 근거일 뿐, 어느 쌍인지는 해석하지 않음.\n"
        f"평균 |r| 통제 후 최대 성분 {cov['largest']}(p {cov['p_fwer']:.4f}), 2초 창에서 유지 안 됨(p {p2:.3f}), "
        f"에피소드 제외 시 성분 크기 {min(loo)}-{max(loo)}. 보조 결과.",
        ha="center",
        va="center",
        fontsize=9.5,
        linespacing=1.7,
        color="#555555",
    )
    fig.text(
        0.5,
        0.02,
        "빨강 선 = 두 관절 추종 오차가 같은 방향, 파랑 = 반대 방향. 두 그래프는 같은 원형 좌표와 같은 선 굵기 범위. 신뢰구간은 run의 짝 t값에서 계산"
        "(n-1 자유도). 덩어리 수는 차이와 t가 0이라 구간 없음.",
        ha="center",
        fontsize=10,
        color="#333333",
    )
    _caption(
        fig,
        ["실패는 항상 재파지보다 먼저 오므로 순서 효과가 섞여 있음(9-4절)."],
        SOURCES["graph_features"],
        y=0.0,
    )
    _save(fig, ctx, "fig4_failure_vs_regrasp")
    ctx.facts["nbs"] = {"size": comp["size"], "p_fwer": comp["p_fwer"]}


# ---- figure 5 --------------------------------------------------------------------------------
def _gexf_positions(path):
    gx = rf.read_gexf(path)
    out = {}
    for n in gx["nodes"]:
        out[n["id"]] = n["xy"]
    return out


def fig5(ctx):
    w = ctx.src["window_similarity"]
    pos = _gexf_positions(use(ctx, w / "gexf/window_graph.gexf"))
    base = json.loads(REAL_BASE.read_text(encoding="utf-8"))
    frozen = json.loads(fr.pinned(base["inputs"]["frozen_config"], "frozen").read_text("utf-8"))
    fps = frozen["fps"]
    meta = data.read_meta(fr.expand(frozen["inputs"]["episodes_jsonl"]["path"]))
    pick0 = {e: round(m["phase_boundaries_s"][0] * fps) / fps for e, m in meta.items()}
    p1 = rows(use(ctx, ctx.src["p1_order"] / "windows.csv"))
    since = {}
    for r in p1:
        role = r["role"]
        if (
            role in ("failure_first", "regrasp_first", "normal")
            and r["n_frames"]
            and int(r["n_frames"]) >= 100
        ):
            e = int(r["episode"])
            since[(role, e)] = round(float(r["start_s"]) - pick0[e], 4)
    sg = {
        int(r["episode"]): float(r["start_since_pick_s"])
        for r in rows(use(ctx, ctx.src["success_graphs"] / "windows.csv"))
    }
    same = all(abs(since[("normal", e)] - v) < 1e-6 for e, v in sg.items())
    check(
        ctx,
        "fig5 time since pick equals success-graphs windows.csv for the 64 normals",
        same,
        f"{len(sg)} normal windows",
    )
    f_s = [v for (g, _), v in since.items() if g == "failure_first"]
    r_s = [v for (g, _), v in since.items() if g == "regrasp_first"]
    check(
        ctx,
        "fig5 failure range 1.46-4.82 s",
        (min(f_s), max(f_s)) == (1.46, 4.82),
        f"{min(f_s)}-{max(f_s)}",
    )
    fig = plt.figure(figsize=(17, 8))
    ax = fig.add_axes([0.0, 0.08, 0.5, 0.85])
    vmax = max(since.values())
    for g in ("normal", "regrasp_first", "failure_first"):
        pts = [
            (pos[f"{g}:{e}"], v) for (gg, e), v in since.items() if gg == g and f"{g}:{e}" in pos
        ]
        xy = np.array([p for p, _ in pts])
        c = np.array([v for _, v in pts]) / vmax
        cmap = plt.get_cmap(STATE_CMAP[g])
        ax.scatter(
            xy[:, 0],
            xy[:, 1],
            s=70,
            c=cmap(0.35 + 0.65 * c),
            edgecolors=STATE_COLOR[g],
            linewidths=1.2,
            label=rf.GROUP_KO[g],
            zorder=3,
        )
    if "natural:36" in pos:
        x36 = pos["natural:36"]
        ax.scatter(
            [x36[0]],
            [x36[1]],
            marker="*",
            s=420,
            c="#8e44ad",
            edgecolors="black",
            zorder=4,
            label="자연 실패 36(별도)",
        )
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="lower left", fontsize=10.5, frameon=False)
    ax.set_title(
        "행동 구간 지도: 점 하나 = 구간 하나, 가까울수록 관절 관계가 닮음\n"
        "색 = 상태, 진할수록 pick 시작 뒤 늦게 시작한 구간",
        fontsize=12.5,
    )
    b = fig.add_axes([0.57, 0.55, 0.4, 0.33])
    for k, (g, vals) in enumerate(
        (("failure_first", f_s), ("regrasp_first", r_s), ("normal", list(sg.values())))
    ):
        jit = np.random.default_rng(k).uniform(-0.15, 0.15, len(vals))
        b.scatter(vals, k + jit, s=22, color=STATE_COLOR[g], alpha=0.8)
    b.axvspan(1.46, 4.82, color="#c0392b", alpha=0.08)
    b.set_yticks([0, 1, 2], [rf.GROUP_KO[g] for g in ("failure_first", "regrasp_first", "normal")])
    b.set_xlabel("pick 시작 뒤 구간 시작 시각 (초)")
    b.spines[["top", "right"]].set_visible(False)
    b.set_title(
        "실패 구간은 늘 앞쪽(1.46–4.82초), 재파지는 뒤쪽:\n실패 효과와 시점을 분리할 수 없음",
        fontsize=11.5,
    )
    nat = [r for r in rows(use(ctx, ctx.src["p1_order"] / "natural_windows.csv"))]
    c = fig.add_axes([0.57, 0.08, 0.4, 0.33])
    show = [r for r in nat if r["variant"] == "sensitivity"]
    labels = [f"{r['episode']}{'*' if int(r['n_frames']) >= 100 else ''}" for r in show]
    xk = np.arange(len(show))
    for k, (g, col) in enumerate(
        (
            ("failure_first", STATE_COLOR["failure_first"]),
            ("regrasp_first", STATE_COLOR["regrasp_first"]),
            ("normal", STATE_COLOR["normal"]),
        )
    ):
        c.bar(
            xk + (k - 1) * 0.27,
            [float(r[f"mean_sim_{g}"]) for r in show],
            0.27,
            color=col,
            label=f"{rf.GROUP_KO[g]}과 평균 유사도",
        )
    c.set_xticks(xk, labels)
    c.set_xlabel("자연 실패 에피소드 (* = 100프레임 이상, 주 기준)")
    c.legend(fontsize=8.5, frameon=False, ncol=3, loc="upper left")
    c.spines[["top", "right"]].set_visible(False)
    summ = json.loads(use(ctx, ctx.src["p1_order"] / "summary.json").read_text("utf-8"))
    nm, ns = summ["natural"]["main"], summ["natural"]["sensitivity"]
    c.set_title(
        f"자연 실패 창은 유도 실패 쪽으로 모이지 않음: 유도 실패에 가장 가까운 창 "
        f"주 {nm['closer_to_failure_first']}/{nm['n_windows']}, "
        f"50프레임 기준 {ns['closer_to_failure_first']}/{ns['n_windows']}",
        fontsize=11,
    )
    _caption(
        fig,
        [
            "지도의 자연 실패 창은 36번만 표시(닫힘이 하나라 지도 run의 창과 같음). 나머지 자연 실패 창은 "
            "첫 닫힘 규칙이라 지도에 없고 오른쪽 아래에 평균 유사도로 표시.",
            "자연 실패도 pick 앞쪽에 놓여 순서 교란은 풀지 못하고, 세션이 다름.",
        ],
        f"{SOURCES['window_similarity']}, {SOURCES['p1_order']}, {SOURCES['success_graphs']}",
        y=0.02,
    )
    _save(fig, ctx, "fig5_p1_and_timing")
    ctx.facts["timing"] = {"failure": [min(f_s), max(f_s)], "regrasp": [min(r_s), max(r_s)]}
    ctx.facts["natural"] = {"main": nm, "sensitivity": ns}


# ---- page ------------------------------------------------------------------------------------
# ---- simulation section (SIM_FAILURE, kept apart from the real results) ----------------------
def fig6(ctx):
    w = rows(use(ctx, ctx.src["sim_window_similarity"] / "windows.csv"))
    types = {
        r["label"]: int(r["n_runs"])
        for r in rows(use(ctx, ctx.src["sim_failure_types"] / "descriptive_types.csv"))
    }
    fams = list(FAMILY_KO)
    labels = list(SIM_LABEL_KO)
    count = {
        (f, lb): sum(r["family"] == f and r["label"] == lb for r in w)
        for f in fams
        for lb in labels
    }
    tot = {lb: sum(count[(f, lb)] for f in fams) for lb in labels}
    check(
        ctx,
        "fig6 sim label totals equal failure-type sim run descriptive_types; 360 runs, 119 success",
        all(tot[k] == v for k, v in types.items()) and len(w) == 360 and tot["SUCCESS"] == 119,
        f"{tot}",
    )
    fig, ax = plt.subplots(figsize=(13, 6.2))
    y = np.arange(len(fams))[::-1]
    left = np.zeros(len(fams))
    for lb in labels:
        v = np.array([count[(f, lb)] for f in fams])
        ax.barh(
            y,
            v,
            left=left,
            color=SIM_LABEL_COLOR[lb],
            label=f"{SIM_LABEL_KO[lb]} ({tot[lb]})",
            edgecolor="white",
            lw=0.6,
        )
        for yy, l0, vv in zip(y, left, v, strict=True):
            if vv >= 4:
                ax.text(
                    l0 + vv / 2, yy, str(vv), ha="center", va="center", fontsize=8.5, color="white"
                )
        left += v
    ax.set_yticks(y, [FAMILY_KO[f] for f in fams], fontsize=10.5)
    ax.set_xlabel("run 수 (계열마다 40회)")
    ax.set_title(f"시뮬 상자 쥐기 360회: 섭동 계열별 결과 라벨\n[{SIM_TAG}]", fontsize=13)
    ax.legend(frameon=False, fontsize=9.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _caption(
        fig,
        [
            "MuJoCo 상자 하나, 하체는 GR00T 정책, 팔은 스크립트. 건수는 섭동을 어떻게 걸었는지의 결과이며 실제 실패 빈도가 아님.",
            "라벨이 섭동 계열과 묶여 있어(예: 약하게 쥠 → 닿지 못함) 같은 계열 안 비교만 주 결과로 봄.",
        ],
        SOURCES["sim_window_similarity"] + ", " + SOURCES["sim_failure_types"],
    )
    _save(fig, ctx, "fig6_sim_composition")
    ctx.facts["sim_labels"] = tot
    sim_family_table(ctx, w)


# ---- table 6: what each perturbation family changed (from the generation config) -------------
SIM_CONFIG = WT / "configs/sim_box_squeeze.json"
# What the family changes, read from simfail/scenario.py: squeeze depth, left-hand offset and
# early release change the scripted operator's arm/hand commands; walk_vx is the lower-body walk
# command during hold; pos_err moves the real box while the operator aims at the nominal spot;
# push is a 0.2 s force on torso_link during hold.
SIM_FAMILY_KIND = {
    "nominal": "없음",
    "weak_squeeze": "동작 (팔 명령)",
    "one_hand_offset": "동작 (팔 명령)",
    "early_release": "동작 (팔·손 명령)",
    "carry_walk": "동작 (보행 명령)",
    "box_pos_error": "환경 (상자 실제 위치)",
    "heavy": "환경 (상자 무게)",
    "low_friction": "환경 (마찰)",
    "push": "외력",
}


def _rng(spec, scale=1.0, unit="", nd=2):
    def f(x):
        s = f"{x * scale:.{nd}f}"
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return s.replace("-", "−")

    if isinstance(spec, dict) and "uniform" in spec:
        lo, hi = spec["uniform"]
        if lo == -hi:
            return f"±{f(hi)}{unit}"
        return f"{f(lo)}–{f(hi)}{unit}"
    if isinstance(spec, dict) and "signed_uniform" in spec:
        lo, hi = spec["signed_uniform"]
        return f"±({f(lo)}–{f(hi)}){unit}"
    return f"{f(spec)}{unit}"


def sim_family_desc(fam, cfg):
    t, j, s = cfg["task"], cfg["jitter"], cfg["families"][fam]
    if fam == "nominal":
        return (
            f"섭동 없음. 모든 군 공통의 작은 흔들림: 무게 {_rng(j['mass'], unit=' kg')}, "
            f"마찰 {_rng(j['mu'])}, 상자 위치 x {_rng(j['pos_err'][0], 100, ' cm')}·y {_rng(j['pos_err'][1], 100, ' cm')}"
        )
    if fam == "heavy":
        return f"상자 무게 {_rng(s['mass'], unit=' kg')} (기본 {_rng(t['mass'], unit=' kg')})"
    if fam == "low_friction":
        return f"마찰계수 {_rng(s['mu'])} (기본 {_rng(t['mu'])})"
    if fam == "weak_squeeze":
        return (
            f"양손이 상자 면을 눌러 들어가는 깊이 {_rng(s['squeeze'], 100, ' cm')} (기본 {_rng(t['squeeze'], 100, ' cm')}). "
            "음수면 손이 상자 면 앞에서 멈춘다"
        )
    if fam == "box_pos_error":
        x, y = s["pos_err"][0], s["pos_err"][1]
        return (
            f"상자의 실제 위치를 x {_rng(x, 100, ' cm')}·y {_rng(y, 100, ' cm')} 옮김. "
            "조작 스크립트는 원래 위치를 겨냥한다(위치 인식 오차)"
        )
    if fam == "one_hand_offset":
        x, y, z = s["left_off"]
        return f"왼손 목표 위치만 x {_rng(x, 100, ' cm')}·y {_rng(y, 100, ' cm')}·z {_rng(z, 100, ' cm')} 어긋나게 함"
    if fam == "early_release":
        ph, frac, side = s["early_release"]
        ph_ko = {"lift": "들기", "hold": "유지"}
        side_ko = {"left": "왼손", "right": "오른손", "both": "양손"}
        return (
            f"{'·'.join(ph_ko[p] for p in ph['choice'])} 단계 진행 {_rng(frac, 100, '%', 0)} 시점에 "
            f"{'·'.join(side_ko[x] for x in side['choice'])} 중 하나를 펴서 놓음"
        )
    if fam == "push":
        return (
            f"유지 단계 {_rng(s['push_t'], unit=' s')} 시점에 몸통을 수평 무작위 방향으로 "
            f"{_rng(s['push_N'], nd=0, unit=' N')}의 힘으로 0.2 s 밂"
        )
    if fam == "carry_walk":
        return f"상자를 든 채(유지 단계) 앞뒤로 {_rng(s['walk_vx'], unit=' m/s')} 걷기 명령"
    raise KeyError(fam)


def sim_family_table(ctx, w):
    cfg_text = use(ctx, SIM_CONFIG).read_text(encoding="utf-8")
    cfg = json.loads(cfg_text)
    sim_inputs = json.loads(
        use(ctx, ctx.src["sim_window_similarity"] / "run.json").read_text(encoding="utf-8")
    )["inputs"]
    sim_run = next(i["source"] for i in sim_inputs if i["version"] == "sim_run")
    gen_run = json.loads(use(ctx, Path(sim_run).expanduser()).read_text(encoding="utf-8"))
    cfg_sha = rf.sha256(SIM_CONFIG)
    check(
        ctx,
        "table 6: the sim generation run used this exact config (SHA-256)",
        gen_run["config"]["sha256"] == cfg_sha,
        f"run {gen_run['config']['sha256'][:12]}, file {cfg_sha[:12]}",
    )
    per = {f: [r for r in w if r["family"] == f] for f in FAMILY_KO}
    check(
        ctx,
        "table 6: config families = figure families = windows.csv families, runs_per_family each",
        set(cfg["families"]) == set(FAMILY_KO) == {r["family"] for r in w}
        and all(len(v) == cfg["runs_per_family"] for v in per.values()),
        f"{ {f: len(v) for f, v in per.items()} }, runs_per_family {cfg['runs_per_family']}",
    )
    rows_out = []
    for f in FAMILY_KO:
        labs = [r["label"] for r in per[f]]
        fails = sorted({lb for lb in labs if lb != "SUCCESS"}, key=lambda lb: (-labs.count(lb), lb))
        rows_out.append(
            {
                "family": f,
                "name": FAMILY_KO[f],
                "kind": SIM_FAMILY_KIND[f],
                "changed": sim_family_desc(f, cfg),
                "n": len(labs),
                "success": labs.count("SUCCESS"),
                "top_failures": [(SIM_LABEL_KO[lb], labs.count(lb)) for lb in fails[:2]],
            }
        )
    ctx.facts["sim_families"] = {"config_sha256": cfg_sha, "rows": rows_out}


def _sim_family_html(ctx):
    sf = ctx.facts["sim_families"]
    head = "<tr><th>섭동 군</th><th>바꾼 것</th><th style='text-align:left'>바꾼 조건 (생성 config 값)</th><th>성공</th><th style='text-align:left'>많이 나온 실패</th></tr>"
    body = "".join(
        f"<tr><td>{html.escape(r['name'])}</td><td style='text-align:left'>{html.escape(r['kind'])}</td>"
        f"<td style='text-align:left'>{html.escape(r['changed'])}</td><td>{r['success']}/{r['n']}</td>"
        f"<td style='text-align:left'>{html.escape(', '.join(f'{a} {b}' for a, b in r['top_failures']) or '—')}</td></tr>"
        for r in sf["rows"]
    )
    n_act = sum(r["kind"].startswith("동작") for r in sf["rows"])
    return (
        "<h3>섭동 9개 군: 무엇을 바꿨나</h3>"
        f"<table>{head}{body}</table>"
        f"<p class='small'>동작을 바꾼 군 {n_act}개(조작 스크립트의 팔·손 명령 또는 보행 명령), 환경·외력을 바꾼 군 "
        f"{len(sf['rows']) - n_act - 1}개, 기본 1개. 값은 군마다 이 범위에서 균등하게 뽑았다(군당 40회). "
        "'바꾼 것' 분류는 시뮬 생성 코드(simfail/scenario.py)를 읽고 정했다. 실측 데이터(action.wbc)를 고쳐 재생한 실험은 아니다. "
        f"생성 config sim_box_squeeze.json(SHA-256 {sf['config_sha256'][:12]}…, 생성 run과 같은 파일).</p>"
    )


def fig7(ctx):
    g = ctx.src["sim_graph_features"]
    ga = rf.read_gexf(use(ctx, g / "gexf/sim_success.gexf"))
    gb = rf.read_gexf(use(ctx, g / "gexf/sim_failure.gexf"))
    top = max(sorted((e["w"] for e in x["edges"]), reverse=True)[0] for x in (ga, gb))
    fig = plt.figure(figsize=(15, 12))
    for k, (gx, title) in enumerate(((ga, "시뮬 성공"), (gb, "시뮬 실패(모든 라벨)"))):
        ax = fig.add_axes([0.02 + k * 0.5, 0.45, 0.46, 0.5])
        rf.draw_joint_graph(ax, gx, scale=top, label_size=8.5, used_labels_only=True)
        ax.set_title(f"{title} (가장 강한 25쌍)", fontsize=13)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.text(0.5, 0.975, f"[{SIM_TAG}]", ha="center", fontsize=11, color="#7f3c8d")
    pg = [r for r in rows(use(ctx, g / "primary_global.csv")) if r["family"] == "global"]
    ax = fig.add_axes([0.3, 0.1, 0.45, 0.24])
    names = [metric_ko(r["feature"], sim=True) for r in pg]
    diffs = [float(r["t"]) for r in pg]
    y = np.arange(len(names))[::-1]
    ax.scatter(diffs, y, color="#333333", zorder=3)
    ax.set_xlim(-3.5, 3.5)
    for yy, r, d in zip(y, pg, diffs, strict=True):
        ax.text(
            d,
            yy + 0.28,
            f"보정 p {float(r['p_holm']):.2f}",
            ha="center",
            fontsize=8.5,
            color="#555555",
        )
    ax.axvline(0, color="#999999", lw=1)
    ax.set_yticks(y, names, fontsize=10)
    ax.set_ylim(-0.6, len(names) - 0.3)
    ax.set_xlabel(
        "실패 - 성공의 t값 (같은 섭동 계열 안, 실패 121 · 성공 79 run; 지표마다 단위가 달라 t로 표시)"
    )
    ax.spines[["top", "right"]].set_visible(False)
    holm_min = min(float(r["p_holm"]) for r in pg)
    ax.set_title(f"그래프 지표 6개 모두 차이 없음 (보정 p 최소 {holm_min:.2f})", fontsize=12.5)
    nbs = json.loads(use(ctx, g / "nbs.json").read_text(encoding="utf-8"))["3.0"]
    comp = max(nbs["components"], key=lambda c: len(c["edges"]))
    sn = {r["variant"]: r for r in rows(use(ctx, g / "sensitivity_nbs.csv"))}
    loo = sn["leave_out_family_one_hand_offset"]
    nodes = [r for r in rows(use(ctx, g / "primary_nodes.csv")) if float(r["p_holm"]) < 0.05]
    check(
        ctx,
        "fig7 sim: six global Holm p >= 0.05; 8 node features pass Holm; NBS 15 edges p 0.022, without one_hand_offset p >= 0.05",
        all(float(r["p_holm"]) >= 0.05 for r in pg)
        and len(nodes) == 8
        and len(comp["edges"]) == 15
        and round(comp["p_fwer"], 3) == 0.022
        and float(loo["p_fwer_largest"]) >= 0.05,
        f"min Holm {holm_min:.3f}, nodes {len(nodes)}, NBS {len(comp['edges'])} p {comp['p_fwer']:.4f}, without one_hand_offset p {float(loo['p_fwer_largest']):.3f}",
    )
    fig.text(
        0.5,
        0.40,
        f"보조 결과: 노드 지표 {len(nodes)}개(허리 pitch 강도 등)와 NBS {len(comp['edges'])}쌍(보정 p {comp['p_fwer']:.3f})이 기준을 넘었지만,\n"
        f"'한 손 위치 오차' 계열 하나를 빼면 모두 사라짐(NBS p {float(loo['p_fwer_largest']):.3f}). 그 계열에 기댄 결과.",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#555555",
        linespacing=1.7,
    )
    _caption(
        fig,
        [
            "빨강 선 = 두 관절 추종 오차가 같은 방향, 파랑 = 반대 방향. 두 그래프는 같은 원형 좌표와 같은 선 굵기 범위. 섭동 계열 안에서 라벨을 섞는 순열 검정.",
            "시뮬 팔 궤적은 스크립트라 사람 조작과 다름. 실측 해석에 쓰지 않음.",
        ],
        SOURCES["sim_graph_features"],
        y=0.0,
    )
    _save(fig, ctx, "fig7_sim_failure_vs_success")
    ctx.facts["sim_global_min_holm"] = holm_min


def fig8(ctx):
    t = ctx.src["sim_failure_types"]
    ts = rows(use(ctx, t / "type_structure.csv"))[0]
    sens = {
        r["variant"]: r
        for r in rows(use(ctx, t / "sensitivity.csv"))
        if r["test"] == "S2 type structure"
    }
    wsum = json.loads(
        use(ctx, ctx.src["sim_window_similarity"] / "summary.json").read_text(encoding="utf-8")
    )
    p1 = next(r for r in wsum["primary"] if r["test"].startswith("P1"))
    p2 = next(r for r in wsum["primary"] if r["test"].startswith("P2"))
    s1 = rows(use(ctx, t / "primary.csv"))
    corr = rows(use(ctx, t / "real_sim_correspondence.csv"))
    s1_min = min(float(r["p_holm"]) for r in s1)
    s2_2s = float(sens["truncate_2s"]["p"])
    fig = plt.figure(figsize=(16, 7.6))
    ax = fig.add_axes([0.02, 0.12, 0.36, 0.72])
    ax.axis("off")
    items = [
        (
            "같은 결과 라벨의 창끼리 더 닮는가 (구간 유사도 P1)",
            f"+{float(p1['value']):.3f}, 보정 p {float(p1['p_holm']):.2f}",
            "차이 없음",
        ),
        (
            "같은 섭동 계열끼리 더 닮는가 (구간 유사도 P2)",
            f"+{float(p2['value']):.3f}, 보정 p {float(p2['p_holm']):.4f}",
            "있음: 섭동 조건이 관절 관계를 바꿈",
        ),
        ("유형별 실패 대 성공 (S1, 6유형 x 6지표)", f"보정 p 최소 {s1_min:.2f}", "차이 없음"),
        (
            "같은 유형끼리 더 닮는가 (S2, 계열 안)",
            f"+{float(ts['difference']):.3f}, p {float(ts['p']):.4f}",
            f"있음, 단 창 앞 2초만 쓰면 p {s2_2s:.2f}로 사라짐",
        ),
    ]
    for k, (q, v, m) in enumerate(items):
        yy = 0.93 - k * 0.25
        ax.text(0.0, yy, q, fontsize=11, va="top", fontweight="bold")
        ax.text(0.02, yy - 0.075, v, fontsize=10.5, va="top", color="#333333")
        ax.text(
            0.02,
            yy - 0.135,
            m,
            fontsize=10.5,
            va="top",
            color="#c0392b" if m.startswith("있음") else "#555555",
        )
    ax.set_title("시뮬 안에서의 비교", fontsize=13, loc="left")
    real_rows = ["실측 NO_REACH 실패", "실측 CONTACT 실패", "실측 재파지", "실측 정상"]
    sim_cols = [
        "sim_SUCCESS",
        "sim_NO_CONTACT",
        "sim_LIFT_SLIP",
        "sim_DROP",
        "sim_ONE_HAND",
        "sim_FALL",
        "sim_TOPPLE",
        "sim_OTHER_FAIL",
    ]
    cell = {(r["real_group"], r["sim_group"]): r for r in corr}
    M = np.array([[float(cell[(a, b)]["spearman"]) for b in sim_cols] for a in real_rows])
    ax2 = fig.add_axes([0.47, 0.2, 0.42, 0.6])
    im = ax2.imshow(M, cmap="Purples", vmin=0, vmax=max(0.25, float(M.max())))
    for i, a in enumerate(real_rows):
        for j, b in enumerate(sim_cols):
            q = float(cell[(a, b)]["q_bh"])
            ax2.text(
                j,
                i,
                f"{M[i, j]:.2f}" + ("*" if q < 0.05 else ""),
                ha="center",
                va="center",
                fontsize=9.5,
                color="white" if M[i, j] > 0.15 else "#222222",
            )
    ax2.set_xticks(
        range(len(sim_cols)),
        [SIM_LABEL_KO[c[4:]] for c in sim_cols],
        rotation=35,
        ha="right",
        fontsize=10,
    )
    ax2.set_yticks(
        range(len(real_rows)), [r.replace("실측 ", "실측 · ") for r in real_rows], fontsize=10.5
    )
    ax2.set_title(
        "실측 그래프와 시뮬 그래프는 얼마나 닮았나 (Spearman, * = BH q < 0.05)", fontsize=12
    )
    fig.colorbar(im, ax=ax2, fraction=0.03)
    fail_rows = real_rows[:3]
    sig_fail = all(float(cell[(a, b)]["q_bh"]) < 0.05 for a in fail_rows for b in sim_cols)
    normal_ns = all(float(cell[("실측 정상", b)]["q_bh"]) >= 0.05 for b in sim_cols)
    check(
        ctx,
        "fig8 sim: P1 n.s., P2 Holm < 0.05, S1 none pass, S2 p < 0.05 but 2 s p >= 0.05; real failure/regrasp vs all sim labels q < 0.05, real normal none",
        float(p1["p_holm"]) >= 0.05
        and float(p2["p_holm"]) < 0.05
        and s1_min >= 0.05
        and float(ts["p"]) < 0.05
        and s2_2s >= 0.05
        and sig_fail
        and normal_ns,
        f"P1 {float(p1['p_holm']):.3f}, P2 {float(p2['p_holm']):.4f}, S1 min {s1_min:.3f}, S2 {float(ts['p']):.4f} / 2 s {s2_2s:.3f}, failure rows all q<0.05 {sig_fail}, normal none {normal_ns}",
    )
    fig.text(0.5, 0.965, f"[{SIM_TAG}]", ha="center", fontsize=11, color="#7f3c8d")
    _caption(
        fig,
        [
            "실측 실패·재파지 그래프는 시뮬 성공을 포함한 모든 라벨과 비슷하게 약하게 닮음(0.1-0.2). 유형끼리 맞는 짝은 없어 실패 유형의 대응 근거가 아님.",
            "시뮬 S2는 쥔 뒤 들기 단계에서만 나타나며, 그 단계의 사건으로 라벨을 정했으므로 같은 사건을 두 번 잰 것일 수 있음.",
        ],
        SOURCES["sim_failure_types"] + ", " + SOURCES["sim_window_similarity"],
    )
    _save(fig, ctx, "fig8_sim_types_and_correspondence")


PART_KO = {
    "left_leg": "왼다리",
    "right_leg": "오른다리",
    "waist": "허리",
    "left_arm": "왼팔",
    "right_arm": "오른팔",
}
INTERACTION_CONFIG = WT / "configs/a04_interaction_exploratory_v2.json"


def _feature_ko(f):
    if f.startswith("cell:"):
        a, b = f[5:].split("|")
        return f"{PART_KO[a]}–{PART_KO[b]}"
    return metric_ko(f)


def fig9(ctx):
    d = ctx.src["interaction"]
    run = json.loads(use(ctx, d / "run.json").read_text(encoding="utf-8"))
    summ = json.loads(use(ctx, d / "summary.json").read_text(encoding="utf-8"))
    m1 = rows(use(ctx, d / "m1_primary.csv"))
    m1c = {r["feature"]: r for r in rows(use(ctx, d / "m1c_session_control.csv"))}
    ver = rows(use(ctx, d / "verdict.csv"))
    sens = rows(use(ctx, d / "sensitivity.csv"))
    loo = rows(use(ctx, d / "leave_one_out.csv"))
    vm1 = {r["item"]: r for r in ver if r["test"] == "M1"}
    vm2 = next(r for r in ver if r["test"] == "M2")
    cfg_sha = rf.sha256(INTERACTION_CONFIG)
    check(
        ctx,
        "fig9 interaction run PASS, all run tests PASS, config is v2 (5f15c8e) by SHA-256",
        run["results"]["status"] == "PASS"
        and all(t["status"] == "PASS" for t in run["tests"])
        and run["config"]["sha256"] == cfg_sha
        and run["git_commit_sha"].startswith("5f15c8e"),
        f"status {run['results']['status']}, commit {run['git_commit_sha'][:7]}, config sha {cfg_sha[:12]}",
    )
    yes = sorted(f for f, r in vm1.items() if r["verdict"] == "차이 있음(잠정)")
    unstable = sorted(f for f, r in vm1.items() if r["verdict"] == "차이 불안정")
    check(
        ctx,
        "fig9 M1 verdicts: difference (provisional) only right_leg|right_arm; unstable mean_clustering and left_leg|right_arm; M2 not shown",
        yes == ["cell:right_leg|right_arm"]
        and unstable == ["cell:left_leg|right_arm", "mean_clustering"]
        and vm2["verdict"] == "관련 확인 안 됨",
        f"yes {yes}, unstable {unstable}, M2 {vm2['verdict']}",
    )
    corr = summ["m1c_design"]["corr_label_since"]
    check(ctx, "fig9 M1c label-time correlation 0.915", round(corr, 3) == 0.915, f"{corr:.4f}")
    names = [r["feature"] for r in m1]
    coef = {r["feature"]: float(r["coef_failure"]) for r in m1}
    rng = {}
    for f in names:
        v = [float(r["coef_failure"]) for r in sens if r["test"] == "M1" and r["feature"] == f]
        v += [float(r[f"m1_coef:{f}"]) for r in loo]
        rng[f] = (min(v), max(v))
    n_neg = sum(coef[f] < 0 for f in names)
    ctx.facts["interaction"] = {
        "m1_negative": n_neg,
        "m1_positive": len(names) - n_neg,
        "mean_abs_r_coef": coef["mean_abs_r"],
        "mean_abs_r_holm": float(vm1["mean_abs_r"]["p_holm"]),
        "m2_spearman": float(vm2["coef_failure"]),
        "m2_p": float(vm2["p_holm"]),
        "m1c_corr_label_since": corr,
        "n_matched_normal": summ["n_matched_normal_seconds"],
    }
    fig = plt.figure(figsize=(15, 11.5))
    y = np.arange(len(names))[::-1]
    ax = fig.add_axes([0.17, 0.16, 0.42, 0.74])
    for yi, f in zip(y, names, strict=True):
        v = vm1[f]["verdict"]
        col = {"차이 있음(잠정)": "#c0392b", "차이 불안정": "#e67e22"}.get(v, "#555555")
        lo, hi = rng[f]
        ax.plot([lo, hi], [yi, yi], color=col, lw=2.2, alpha=0.55, solid_capstyle="round")
        ax.plot([coef[f]], [yi], "o", color=col, ms=7)
        label = {
            "차이 있음(잠정)": "약한 후보, 크기 불안정",
            "차이 불안정": "차이 불안정",
        }.get(v, "차이 확인 안 됨")
        q = float(vm1[f]["p_holm"])
        ax.text(
            1.02,
            yi,
            f"{label}  (q {q:.3f})",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=9.5,
            color=col,
            fontweight="bold" if v != "차이 확인 안 됨" else "normal",
        )
    ax.axvline(0, color="#999999", lw=1)
    ax.set_yticks(y, [_feature_ko(f) for f in names], fontsize=10)
    ax.set_xlabel(
        "M1 실패 계수 (점 = 주 분석, 막대 = 민감도 8개와 에피소드 하나씩 제외의 범위)", fontsize=10
    )
    ax.set_title(
        f"M1: 유도 실패 18창 대 시점을 맞춘 정상 {summ['n_matched_normal_seconds']}창", fontsize=13
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax2 = fig.add_axes([0.80, 0.16, 0.17, 0.74], sharey=ax)
    cc = [float(m1c[f]["coef_failure"]) for f in names]
    ax2.plot(cc, y, "o", color="#bbbbbb", ms=6)
    ax2.axvline(0, color="#cccccc", lw=1)
    ax2.tick_params(axis="y", labelleft=False)
    ax2.tick_params(colors="#999999")
    ax2.set_title(
        "M1c (재파지 대 정상 64)\n시각과 겹쳐 해석하지 않음", fontsize=11, color="#888888"
    )
    ax2.set_xlabel(f"재파지 계수 (재파지 여부–시각 상관 {corr:.3f})", fontsize=9, color="#888888")
    ax2.spines[["top", "right"]].set_visible(False)
    for sp in ax2.spines.values():
        sp.set_color("#cccccc")
    fig.text(
        0.5,
        0.085,
        f"M2: 성공 그래프의 강한 관계와 실패–정상 차이의 관련 확인 안 됨 "
        f"(Spearman {float(vm2['coef_failure']):+.3f}, Mantel p {float(vm2['p_holm']):.2f}).",
        ha="center",
        fontsize=11.5,
    )
    _caption(
        fig,
        [
            "막대는 신뢰구간이 아니라 미리 정한 민감도에서 계수가 움직인 범위다(새 통계 없음). "
            "판정 규칙은 부호 유지만 보았다.",
            f"계수 부호: 18개 중 음수 {n_neg}, 양수 {len(names) - n_neg} (검정 아님). "
            "오른다리가 걸린 칸은 발목 자세 어긋남(그림 2 아래 표)과 겹쳐 볼 여지가 있다.",
        ],
        SOURCES["interaction"],
        y=0.06,
    )
    _save(fig, ctx, "fig9_timing_matched_success")


FIGS = [
    ("fig1_failure_types", "1. 어떤 실패가 있나", ("failure_types", "null_checks")),
    ("fig2_failure_traces", "2. 실패는 어떻게 보이나", ("envelope_v4",)),
    ("fig3_relations_are_real", "3. 관절 관계는 실제로 있다", ("graph_features", "null_checks")),
    (
        "fig4_failure_vs_regrasp",
        "4. 실패와 재파지: 그래프 지표로는 구분되지 않음",
        ("graph_features",),
    ),
    (
        "fig5_p1_and_timing",
        "5. 구간 유사도(P1)와 시점 교란",
        ("window_similarity", "p1_order", "success_graphs"),
    ),
    (
        "fig9_timing_matched_success",
        "9. 시점을 맞춘 성공 비교 (M1·M1c·M2)",
        ("interaction", "joint_offset"),
    ),
]
SIM_FIGS = [
    (
        "fig6_sim_composition",
        "6. 시뮬: 어떤 실패를 만들었나",
        ("sim_window_similarity", "sim_failure_types"),
    ),
    ("fig7_sim_failure_vs_success", "7. 시뮬: 실패와 성공의 관절 관계", ("sim_graph_features",)),
    (
        "fig8_sim_types_and_correspondence",
        "8. 시뮬: 유형 구조와 실측과의 대응",
        ("sim_failure_types", "sim_window_similarity"),
    ),
]


MEANING = {
    "fig9_timing_matched_success": "실패 창을 같은 시점(pick 시작 뒤 1.46–4.82초)의 정상 파지 창과 비교해도 튼튼한 차이는 없다. 미리 정한 규칙을 통과한 것은 18개 지표 중 오른다리–오른팔 한 칸뿐이고, 그마저 창 길이나 추세 처리를 바꾸면 크기가 거의 0까지 줄어 약한 후보로만 둔다. 실패 창의 관절 묶임이 정상보다 약간 약한 쪽으로 기우는 경향은 보이지만 검정으로 확인된 것은 아니다. 재파지 창과의 대조(M1c)는 시각과 겹쳐 해석하지 않고, 유도 세션은 잡는 동안 자세가 정상과 조금 다르므로 세션 차이도 남는다.",
    "fig1_failure_types": "유도 실패 대부분(17개 중 10개)은 손이 봉투에 닿기 전에 끝난 실패다. 봉투를 쥔 뒤의 실패(미끄러짐·떨어뜨림)는 2개뿐이라, 쥔 뒤 실패에 대해서는 이 자료로 결론을 내기 어렵다.",
    "fig2_failure_traces": "실패 시도 동안 몇몇 관절의 추종 오차(목표 각도와 실제 각도의 차이)가 정상 범위를 벗어난다. 하지만 어느 관절이 벗어나는지는 에피소드마다 다르고, 창 내내 일정하게 벗어난 관절은 실패 순간의 변화가 아니라 그 에피소드의 자세 차이일 수 있다. 이 그림만으로 실패 원인을 말할 수는 없다.",
    "fig3_relations_are_real": "관절들의 추종 오차는 따로따로 흔들리지 않고 서로 묶여 움직인다. 신호를 섞어 관계를 없앤 대리 신호보다 묶임이 뚜렷하게 강하다. 그래서 관절 관계 그래프를 그려 볼 의미가 있다. 다만 '덩어리(모듈)'를 몇 개로 나누는지는 대리 신호와 구분되지 않으니 해석하지 않는다.",
    "fig4_failure_vs_regrasp": "같은 에피소드 안에서 실패한 시도와 다시 잡은 시도를 비교하면, 그래프 전체 모양을 나타내는 지표 6개에는 차이가 없다. 일부 관절 쌍에 차이가 있다는 신호(NBS)는 있지만 조건을 바꾸면 흔들린다. 게다가 실패가 늘 먼저 오므로 '실패라서' 다른지 '앞 시점이라서' 다른지 가를 수 없다. 지금 그래프 지표로는 실패를 알아낼 수 없다는 뜻이다.",
    "fig6_sim_composition": "시뮬에서는 상자 쥐기를 360번 돌리면서 9가지 방법으로 방해(섭동)를 걸어 실패를 만들었다. 어떤 실패가 나오는지는 거의 어떤 방해를 걸었는지로 정해진다(예: 약하게 쥐면 닿지 못함, 무거우면 미끄러짐). 그래서 '실패 유형'과 '방해 조건'이 섞여 있고, 같은 조건 안에서만 실패와 성공을 비교한다.",
    "fig7_sim_failure_vs_success": "같은 방해 조건 안에서 시뮬 실패와 성공을 비교해도 그래프 전체 지표 6개에는 차이가 없다. 실측(실패 대 재파지)과 같은 결론이다. 일부 관절 지표의 차이는 방해 조건 하나(한 손 위치 오차)를 빼면 사라지므로 일반적인 실패 신호로 보지 않는다.",
    "fig8_sim_types_and_correspondence": "시뮬에서 관절 관계를 가장 크게 바꾸는 것은 실패 여부가 아니라 방해 조건이다(같은 조건끼리 더 닮음). 같은 유형끼리 닮는 현상은 들기 단계에서만 보이고, 실측 그래프는 시뮬의 성공·실패를 가리지 않고 고르게 약하게 닮는다. 즉 시뮬 결과로 실측 실패 유형을 설명하거나 확인할 수는 없다. 시뮬은 '같은 방법을 다른 자료에 적용했을 때도 실패와 성공이 그래프 지표로 갈리지 않는다'는 대조로만 쓴다.",
    "fig5_p1_and_timing": "실패 구간끼리 서로 닮아 보이는 현상(P1)은 실패 구간이 모두 pick 초반에 있어서 생겼을 수 있다. 이 자료에서는 실패와 시점이 완전히 겹쳐 둘을 떼어 볼 수 없다. 정상 데이터 속 자연 실패도 유도 실패와 닮지 않았으므로, P1을 '실패의 공통 패턴'으로 일반화하지 않는다.",
}
GLOSSARY = [
    (
        "추종 오차",
        "제어기가 보낸 목표 관절 각도(action.wbc)에서 실제 측정 각도(observation.state)를 뺀 값. 힘이나 토크가 아니다.",
    ),
    (
        "정상 범위",
        "정상 파지 에피소드에서 같은 시점·같은 관절 값의 중앙값 ± 2 × 강건 표준편차(약 95%).",
    ),
    (
        "관절 관계(그래프)",
        "두 관절의 추종 오차가 함께 변하는 정도(상관 r). 빨강은 같은 방향, 파랑은 반대 방향.",
    ),
    (
        "대리 신호",
        "관절마다 시간 순서를 섞어 관절 사이 관계만 없앤 가짜 신호. 실제 관계가 우연보다 강한지 견주는 기준.",
    ),
    (
        "NBS",
        "관절 쌍 수백 개 중 '어딘가에 차이가 몰려 있는지'를 묶음 크기로 보는 보조 검정. 어느 쌍인지는 말해 주지 않는다.",
    ),
    (
        "유도 실패 / 자연 실패",
        "유도 실패는 조작자가 일부러 낸 실제 로봇 실패(81–117번 세션). 자연 실패는 정상 세션 안에서 우연히 생긴 실패.",
    ),
    (
        "섭동 계열",
        "시뮬에서 실패를 만들려고 건 방해 조건(무거운 상자, 낮은 마찰, 밀기 등). 계열마다 40회씩 돌렸다.",
    ),
    ("pick / 재파지", "pick은 걷기를 마친 뒤 봉투를 집는 단계. 재파지는 실패한 뒤 다시 잡은 시도."),
]


def _a07_rows(ctx, key, name):
    return rows(use(ctx, ctx.a07[key] / name))


def a07_stage2(ctx):
    """A07 stage 2 (failure vs matched normal, session control): numbers and the figure, read
    from the run files; the joint reading and the D rule come from the run itself."""
    import shutil

    d = ctx.a07["a07_stage2"]
    rec = json.loads(use(ctx, d / "run.json").read_text(encoding="utf-8"))
    summ = json.loads(use(ctx, d / "summary.json").read_text(encoding="utf-8"))
    comp = _a07_rows(ctx, "a07_stage2", "comparisons.csv")
    joint = _a07_rows(ctx, "a07_stage2", "joint_reading.csv")
    check(
        ctx,
        "A07 stage 2 run PASS with its frozen config",
        rec["results"]["status"] == "PASS" and rec["config"]["sha256"] == A07_STAGE2_CONFIG_SHA,
        rec["run_id"],
    )
    jd = next(r for r in joint if r["metric"] == "D")
    check(
        ctx,
        "A07 stage 2: D joint reading is no difference and the rule keeps D as style reward only",
        jd["joint_reading"] == "no difference confirmed"
        and summ["D_decision"] == "STYLE_REWARD_ONLY",
        f"{jd['joint_reading']} / {summ['D_decision']}",
    )
    fig = d / "figures" / "fig1_stage2_D.png"
    dst = ctx.out / "a07_fig6_stage2_D.png"
    shutil.copyfile(use(ctx, fig), dst)
    ctx.written.append(dst)
    keep = (
        "comparison",
        "metric",
        "n_a",
        "n_b",
        "mean_a",
        "mean_b",
        "diff",
        "p_holm",
        "verdict_ko",
        "checks_failed",
    )
    return {
        "run": A07_STAGE2,
        "config_sha256": rec["config"]["sha256"],
        "comparisons": [{k: r[k] for k in keep} for r in comp if r["family"] == "family1"],
        "joint": [
            {
                k: r[k]
                for k in (
                    "metric",
                    "name",
                    "family",
                    "joint_reading_ko",
                    "primary_verdict",
                    "session_verdict",
                )
            }
            for r in joint
        ],
        "D_decision_ko": summ["D_decision_ko"],
        "describe": summ["describe"],
        "n": summ["n"],
    }


def a07(ctx):
    """A07 section: copies the figures_v2 redraws (SHA checked against their manifests) and
    collects the numbers the page states from the run files."""
    import shutil

    for key in A07_SOURCES:
        folder = ctx.a07[key] / "figures_v2"
        man = json.loads(use(ctx, folder / "manifest.json").read_text(encoding="utf-8"))
        bad = [o["path"] for o in man["outputs"] if rf.sha256(folder / o["path"]) != o["sha256"]]
        check(ctx, f"A07 {key} figures_v2 match their manifest", not bad, f"mismatch {bad}")
        stale = [
            i["path"]
            for i in man["inputs"]
            if Path(i["path"]).is_file() and rf.sha256(i["path"]) != i["sha256"]
        ]
        check(
            ctx,
            f"A07 {key} figures_v2 inputs unchanged since the redraw",
            not stale,
            f"changed {stale}",
        )
    for key, stem, _ in A07_FIGS:
        src = use(ctx, ctx.a07[key] / "figures_v2" / f"{stem}.png")
        dst = ctx.out / f"a07_{stem}.png"
        if dst.exists():
            raise FileExistsError(dst)
        shutil.copyfile(src, dst)
        ctx.written.append(dst)
    summary = json.loads(
        use(ctx, ctx.a07["a07_stage1"] / "summary.json").read_text(encoding="utf-8")
    )
    rec = json.loads(use(ctx, ctx.a07["a07_stage1"] / "run.json").read_text(encoding="utf-8"))
    cfg = json.loads(use(ctx, WT / rec["config"]["path"]).read_text(encoding="utf-8"))
    tau = cfg["triangles"]["tau_primary"]
    phases = [(r["phase"], r["phase_ko"]) for r in summary["phases"]]
    tri = {
        r["phase"]: r
        for r in _a07_rows(ctx, "a07_stage1", "triangles.csv")
        if r["scope"] == "full" and float(r["tau"]) == tau
    }
    surr0 = all(float(tri[p]["surrogate_total_q95"]) == 0 for p, _ in phases)
    check(
        ctx,
        "A07 claim 1: phase surrogates give 0 triangles in every phase",
        surr0,
        {p: tri[p]["surrogate_total_q95"] for p, _ in phases},
    )
    same = all(tri[p]["balance"] == tri[p]["rotation_median"] for p, _ in phases)
    verdicts = {p: summary["verdicts"][p]["verdict"] for p, _ in phases}
    check(
        ctx,
        "A07 claim 2: balance equals the rotation-null median and no phase is 'structure'",
        same and "COORDINATION_STRUCTURE_TENTATIVE" not in verdicts.values(),
        {p: (tri[p]["balance"], tri[p]["rotation_median"], verdicts[p]) for p, _ in phases},
    )
    st = {r["phase"]: r for r in _a07_rows(ctx, "a07_stage1b", "structure_test.csv")}
    follows = [p for p, _ in phases if st[p]["verdict"].startswith("관절 사슬을 따름")]
    check(
        ctx,
        "A07 claim 3: chain structure in every phase but carry",
        sorted(follows) == sorted(p for p, _ in phases if p != "carry"),
        {p: (st[p]["rho"], st[p]["p_holm"]) for p, _ in phases},
    )
    top = _a07_rows(ctx, "a07_stage1", "top_pairs.csv")
    lr = []
    for p, _ in phases:
        best = max((r for r in top if r["phase"] == p), key=lambda r: abs(float(r["r_group"])))
        lr.append(best["joint_a"].replace("left_", "") == best["joint_b"].replace("right_", ""))
    check(
        ctx,
        "A07 claim 3b: the strongest pair is a left-right homologous pair in most phases",
        sum(lr) >= 3,
        f"{sum(lr)} of {len(lr)} phases",
    )
    thr = {r["phase"]: r for r in _a07_rows(ctx, "a07_stage1b", "fidelity_thresholds.csv")}
    check(
        ctx,
        "A07 claim 4: a D threshold candidate exists for every phase",
        all(thr[p]["D_threshold_q95"] for p, _ in phases),
        {p: thr[p]["D_threshold_q95"] for p, _ in phases},
    )
    s2 = a07_stage2(ctx)
    ctx.facts["a07"] = {
        "stage2": s2,
        "runs": A07_SOURCES,
        "config_sha256": rec["config"]["sha256"],
        "tau_primary": tau,
        "phases": phases,
        "triangles": {p: int(tri[p]["total"]) for p, _ in phases},
        "verdicts": verdicts,
        "rho": {p: float(st[p]["rho"]) for p, _ in phases},
        "p_holm": {p: float(st[p]["p_holm"]) for p, _ in phases},
        "strongest_pair_left_right": sum(lr),
        "D_threshold_q95": {p: float(thr[p]["D_threshold_q95"]) for p, _ in phases},
        "D_vs_window_length_spearman": {
            p: float(thr[p]["D_vs_window_length_spearman"]) for p, _ in phases
        },
        "top_pairs": [
            {k: r[k] for k in ("phase", "phase_ko", "kind", "rank", "name_a", "name_b", "r_group")}
            for r in top
            if int(r["rank"]) <= 3
        ],
    }


def _a07_html(ctx, embed):
    import base64

    f = ctx.facts["a07"]
    out = [
        "<h1 style='margin-top:2.5em'>A07 관절 움직임 협응 (별도 절)</h1>",
        "<div class='box'><b>다른 신호입니다:</b> A04는 추종 오차(목표 − 실제)의 관계, A07은 실제 관절 움직임(속도)의 관계. 서로 다른 신호다. "
        "A07은 실측 Trash 정상 64개 에피소드만 썼고(유도 실패 없음), 데이터셋 단계(다가가기·집기·돌기·운반·투입)별로 따로 계산했다.</div>",
        "<ol class='sum'>",
        "<li>관절 움직임의 관계는 진짜다: 위상 무작위 대리 신호에서는 어느 단계에서도 삼각형이 0개였다.</li>",
        "<li>삼각형 균형 비율은 상관 행렬의 수학적 성질로 설명되어 구조 판정을 할 수 없다(실제와 같은 세기의 무작위 행렬 모두 1.00). 안정 삼각형은 패턴 기술로만 쓴다.</li>",
        "<li>URDF상 가까운 관절일수록 더 같이 움직인다(운반 제외 4단계). 가장 강한 관계는 좌우 대칭 쌍(양 엉덩이·양 어깨)이다.</li>",
        "<li>협응 이탈 점수 D는 유도 실패 첫 시도와 시각을 맞춘 정상 사이에 차이가 확인되지 않았다(2단계, A07-6). 규칙에 따라 D는 스타일 보상 후보로만 둔다(실패 예방 근거 아님).</li>",
        "</ol>",
    ]
    by = {}
    for r in f["top_pairs"]:
        by.setdefault((r["phase"], r["kind"]), []).append(r)
    trs = "".join(
        f"<tr><td>{html.escape(ko)}</td>"
        + "".join(
            "<td>"
            + "<br>".join(
                f"{html.escape(r['name_a'])} – {html.escape(r['name_b'])} ({float(r['r_group']):+.2f})"
                for r in by.get((p, k), [])
            )
            + "</td>"
            for k in ("same_direction", "opposite_direction")
        )
        + "</tr>"
        for p, ko in f["phases"]
    )
    out.append(
        "<h2>단계별로 같이·반대로 움직이는 관절 (상위 3쌍, 정상 64 평균 r)</h2>"
        "<table><tr><th>단계</th><th>같이 움직임</th><th>반대로 움직임</th></tr>" + trs + "</table>"
        "<p class='small'>'같은 방향'은 관절 각도 부호(URDF) 기준이다. 좌우 거울 관절의 옆·돌림 축은 부호가 같아도 몸 기준으로는 반대일 수 있다(그림 A07-4 오른쪽 참고). "
        "모든 쌍이 두 반쪽에서 같은 부호이고 대리 신호 우연 수준을 넘었다. 406쌍 × 5단계에서 고른 post-hoc 탐색 결과다.</p>"
    )
    for key, stem, title in A07_FIGS:
        png = ctx.out / f"a07_{stem}.png"
        src = (
            "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode("ascii")
            if embed
            else png.name
        )
        out.append(f"<h2>{html.escape(title)}</h2><img src='{src}' alt='{html.escape(title)}'>")
        out.append(
            f"<div class='mean'><b>이 그림이 뜻하는 것:</b> {html.escape(A07_MEANING[stem])}</div>"
        )
        out.append(f"<p class='src'>출처 run: {html.escape(A07_SOURCES[key])} (figures_v2)</p>")
    out.append(_a07_stage2_html(ctx, embed))
    return "\n".join(out)


CHECK_KO = {
    "full_length": "창 대신 집기 단계 전체",
    "frames_150": "150프레임 창",
    "detrend_0": "추세 제거 안 함",
    "detrend_2": "2차 추세 제거",
    "relative_match": "상대 위치로 시각 맞춤",
    "with_excluded_manner": "제외한 에피소드 포함",
}


def _check_ko(text):
    """Sensitivity-check codes of the stage-2 run in plain Korean (episode numbers kept)."""
    if not text:
        return "없음"
    out = []
    for c in text.split("|"):
        out.append(
            f"{c.split('_')[1]}번 에피소드 제외" if c.startswith("without_") else CHECK_KO.get(c, c)
        )
    return ", ".join(out)


def _a07_stage2_html(ctx, embed):
    import base64

    s = ctx.facts["a07"]["stage2"]
    cmp_ko = {
        "primary": "주 비교: 유도 실패 첫 시도 vs 시각 맞춘 정상",
        "session": "세션 대조: 첫 재파지 vs 정상 64",
    }
    met_ko = {"D": "협응 이탈 D", "A": "협응 일치 A"}
    trs = "".join(
        f"<tr><td>{cmp_ko[r['comparison']]}</td><td>{met_ko[r['metric']]}</td>"
        f"<td>{r['n_a']} / {r['n_b']}</td><td>{float(r['mean_a']):.3f} / {float(r['mean_b']):.3f}</td>"
        f"<td>{float(r['diff']):+.3f}</td><td>{float(r['p_holm']):.3g}</td><td>{html.escape(r['verdict_ko'])}</td>"
        f"<td>{html.escape(_check_ko(r['checks_failed']))}</td></tr>"
        for r in s["comparisons"]
    )
    jt = "".join(
        f"<tr><td>{html.escape(r['name'])}</td><td>{html.escape(r['joint_reading_ko'])}</td></tr>"
        for r in s["joint"]
        if r["family"] == "family1"
    )
    cand = [
        r["name"]
        for r in s["joint"]
        if r["family"] == "family2" and r["joint_reading_ko"] != "차이 확인 안 됨"
    ]
    n2 = sum(r["family"] == "family2" for r in s["joint"])
    ds = s["describe"]
    png = ctx.out / "a07_fig6_stage2_D.png"
    src = (
        "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode("ascii")
        if embed
        else png.name
    )
    return (
        "<h2>A07-6. 2단계: 협응 이탈 D가 유도 실패를 가르는가</h2>"
        "<p>집기 단계에서 유도 실패 첫 시도 창과, 같은 시각 위치에서 자른 정상 창의 D를 비교했다(주 비교). "
        "실패와 정상은 세션이 달라서, 같은 실패 에피소드의 첫 재파지 창과 정상을 비교해 세션 차이만으로 생기는 차이를 따로 봤다(세션 대조). "
        "두 비교를 함께 읽어 '실패 관련 차이'로 볼지 정한다. 판정 규칙과 민감도 점검은 실행 전에 config로 고정했다.</p>"
        "<table><tr><th>비교</th><th>지표</th><th>창 수 (앞 / 뒤)</th><th>평균 (앞 / 뒤)</th><th>차이</th><th>Holm p</th><th>판정</th><th>민감도 점검 중 부호가 바뀐 것</th></tr>"
        + trs
        + "</table>"
        "<table><tr><th>지표</th><th>두 비교를 함께 읽은 결론</th></tr>" + jt + "</table>"
        f"<p class='small'>보조로 본 관련 관절 쌍 {n2}개 중 '실패 관련 차이 후보'는 {len(cand)}개({html.escape(', '.join(cand)) or '없음'})다. 쌍 단위 결과는 다중 비교 중 하나이므로 탐색적 결과로만 읽는다. "
        f"정상 95% 기준({ds['D_threshold_q95_normal64']:.2f})을 넘은 창 비율: 유도 실패 {ds['share_failure_above']:.3f}, 첫 재파지 {ds['share_regrasp_above']:.3f}, 시각 맞춘 정상 {ds['share_matched_normal_above']:.3f}(기술 통계).</p>"
        f"<img src='{src}' alt='A07-6 2단계 D 분포'>"
        "<div class='mean'><b>이 그림이 뜻하는 것:</b> 유도 실패 첫 시도의 D는 시각을 맞춘 정상과 겹친다. 첫 재파지는 조금 높지만 세션 대조에서 차이가 불안정했다. "
        "규칙 결론: <b>차이 확인 안 됨. D는 스타일 보상 후보로만 둔다</b>(실패 예방 근거 아님).</div>"
        f"<p class='src'>출처 run: {html.escape(s['run'])} (config {s['config_sha256'][:8]}…)</p>"
    )


def _ankle_html(ak):
    seg_ko = {
        "pre_pick": "pick 전 (걷기)",
        "failure": "실패 창",
        "regrasp": "재파지 창",
        "post_pick": "pick 후 (운반)",
    }
    ref_ko = {
        "pre_pick": "pick 전",
        "failure": "정상 파지 창",
        "regrasp": "정상 파지 창",
        "post_pick": "pick 후",
    }
    rows_ = "".join(
        f"<tr><td>{seg_ko[s]}</td><td>{float(v['induced_mean_rad']):+.3f}</td><td>{float(v['induced_frac_outside']) * 100:.0f}%</td>"
        f"<td>{ref_ko[s]}: {float(v['normal_mean_rad']):+.3f}</td><td>{float(v['normal_frac_outside']) * 100:.0f}%</td><td>{float(v['shift']):+.2f}</td></tr>"
        for s, v in (
            (k, ak["segments"][k]) for k in ("pre_pick", "failure", "regrasp", "post_pick")
        )
    )
    d = ak["envelope_right_leg"]
    lo = ak["below_minus_0.15"]
    return (
        "<div class='box'><b>점검: 오른 발목·옆의 일정한 어긋남은 무엇인가</b>"
        "<table><tr><th>구간</th><th>유도 세션 평균 (rad)</th><th>정상 범위 밖</th><th>정상 64개 평균 (rad)</th><th>정상 범위 밖</th>"
        "<th>차이 ÷ 정상 퍼짐</th></tr>" + rows_ + "</table>"
        "<p class='small'>유도 세션 = 81–117번 37개 에피소드(실패 창 18개, 재파지 창 23개). '차이 ÷ 정상 퍼짐'은 두 평균의 차이를 정상 에피소드 사이 퍼짐(1.4826 × MAD)으로 나눈 값이며, 2 이상을 '어긋남'으로 미리 정했다. 새 검정은 하지 않았다.</p>"
        "<p><b>뜻:</b> 걷는 동안(pick 전)에는 정상과 차이가 없고, 집기 자세에 들어간 뒤 실패 창·재파지 창·운반 구간에 같은 방향으로 약하게 나타난다. "
        "실패 창과 재파지 창이 비슷하므로 '실패 때문'이라고 보기 어렵고, 걷기에서는 없으므로 '세션 전체에 늘 있는 보정 차이'로 보기도 어렵다. "
        f"그림 2의 대표 에피소드 3개는 큰 쪽 극단값이다(창 평균 −0.15 rad 아래: 유도 실패 창 {lo['induced'][0]}/{lo['induced'][1]}, 정상 {lo['normal'][0]}/{lo['normal'][1]}). "
        "같은 규칙으로 43개 관절을 모두 훑었을 때 네 구간 모두 같은 방향으로 어긋난 관절(세션 전체 어긋남)은 0개였다. 실패 창에만 어긋난 관절(실패 구간에 국한됨)은 왼손 엄지 1번·검지 0번 2개였다. "
        "운반 구간(pick 후)에서는 양팔 팔꿈치·손목과 오른손 손가락 등 15개 관절이 어긋났다(pick 전에는 없음). 원인은 미확정이다.</p>"
        "<p><b>이탈 판정·패널티에 주는 영향:</b> envelope v4(기준 B)는 에피소드별 기준선 보정을 하지 않아 일정한 어긋남이 점수에 그대로 들어간다. "
        f"오른다리 이탈은 실패 첫 시도 {d['failure']['n']}개 중 {d['failure']['right_leg_departed']}개, 재파지 {d['regrasp']['n']}개 중 {d['regrasp']['right_leg_departed']}개에서 났고, "
        f"그중 {len(d['failure']['departed_with_large_ankle_offset']) + len(d['regrasp']['departed_with_large_ankle_offset'])}건이 발목 어긋남이 큰 에피소드였다. 이탈 시점은 손 닫힘 기준 {ak['departure_s_range'][0]:+.2f}–{ak['departure_s_range'][1]:+.2f}초로, 창 시작(−1초)부터 바로 이탈한 경우는 없었다. "
        "그래서 오른다리 이탈 일부에는 발목 자세 차이가 섞였을 수 있다. 패널티 R1–R8 중 관절 추종 오차를 쓰는 것은 R3(왼팔)와 R4·R7(왼손 손가락)뿐이고 발목은 쓰지 않는다. "
        "왼팔·왼손은 pick 전과 파지 창에서 세션 차이가 없었고, 운반 구간의 왼팔 팔꿈치·손목만 어긋났다. 이 차이는 운반 중 팔 잔차를 보는 R3(보류 중)에 영향을 줄 수 있다.</p></div>"
    )


def _html(ctx, embed):
    import base64

    t = ctx.facts["types"]
    nat = ctx.facts["natural"]
    lines = [
        f"어떤 실패가 있나: 유도 실패 짝 17개의 첫 실패는 손이 닿지 못함 {t['NO_REACH']}, "
        f"빈손으로 쥠 {t['EMPTY_CLOSE']}, 미끄러짐·떨어뜨림 {t['SLIP_OR_DROP']}, "
        f"일부러 놓음 {t['INDUCED_RELEASE']}. 정상 데이터 안에 자연 실패 7개와 회복 시연 1개가 있다.",
        "관절 관계는 실제로 있다: 평균 군집·전체 연결 효율·평균 |r|은 섞은 신호보다 뚜렷이 크거나 달랐다"
        "(모듈 관련 지표는 요약값으로만).",
        "그래프 지표로는 실패와 재파지가 구분되지 않는다: 6개 지표 모두 차이 없음(NBS는 보조 결과).",
        "구간 유사도(P1)는 시점과 분리할 수 없다: 실패 구간은 늘 pick 앞쪽에 있다. 자연 실패 창은 같은 패턴을 "
        f"따르지 않았다(유도 실패에 가장 가까운 창 {nat['main']['closer_to_failure_first']}/"
        f"{nat['main']['n_windows']}, 50프레임 기준 {nat['sensitivity']['closer_to_failure_first']}/"
        f"{nat['sensitivity']['n_windows']}).",
        "시점을 맞춘 성공 비교에서도 튼튼한 차이는 없었다(약한 후보 1칸).",
        "A07(실제 관절 속도, 추종 오차와 다른 신호): 관절 움직임의 관계는 진짜이고 URDF상 가까운 관절일수록 더 같이 움직이지만, "
        "삼각형 균형으로는 구조를 말할 수 없다. 협응 이탈 점수 D는 유도 실패와 정상 사이에 차이가 확인되지 않아(2단계) 스타일 보상 후보로만 둔다.",
        "실측 재생 1단계(시뮬): 밀어서 넘어뜨린 경우(E1) 몸통 기울기·골반 높이·하체 추종 이탈은 넘어진 run 모두에서 0.2초 이상 앞서 경보했고, 협응 이탈 D는 절반 정도(0.45)만 경보했다. "
        "조작자 실수형 수정은 넘어지지 않거나 경계 밖이었고, 손잡이 쥐기 트랙은 탐색 세 번 뒤 보류했다(R4·R7 시뮬 검증 안 됨).",
        "실측 재생 1단계의 본 결과는 E1(밀기)에서 S1–S4 네 신호뿐이다.",
    ]
    parts = [
        "<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'>",
        "<title>A04·A07 분석 결과 요약</title>",
        "<style>body{font-family:'Noto Sans CJK KR','Malgun Gothic',sans-serif;max-width:1100px;"
        "margin:2em auto;color:#222;line-height:1.6;padding:0 1em}h1{font-size:1.6em}h2{margin-top:2em}"
        "img{width:100%;border:1px solid #eee}.src{font-size:.8em;color:#777}.small{font-size:.85em;color:#555}"
        "ol.sum li{margin:.3em 0}.lim{background:#f6f6f6;padding:1em;margin-top:2em}"
        ".mean{background:#eef5ff;border-left:4px solid #2c6fbb;padding:.6em 1em;margin:.8em 0}"
        ".box{background:#fff8ec;border-left:4px solid #e67e22;padding:.6em 1em;margin:1em 0}"
        "table{border-collapse:collapse;margin:.6em 0;font-size:.9em}td,th{border:1px solid #ddd;padding:.3em .6em;text-align:right}"
        "td:first-child,th:first-child{text-align:left}dt{font-weight:bold;margin-top:.5em}</style>",
        "</head><body><h1>A04·A07 분석 결과 요약 (탐색 결과)</h1><ol class='sum'>",
    ]
    parts += [f"<li>{html.escape(x)}</li>" for x in lines]
    parts.append("</ol>")
    parts.append(
        "<div class='mean'><b>그래서 무엇을 뜻하나</b><ul>"
        "<li><b>말할 수 있는 것:</b> 관절들의 추종 오차는 서로 묶여 움직이며, 이 묶임은 우연보다 강하다. 유도 실패는 대부분 손이 닿기 전 실패다.</li>"
        "<li><b>아직 말할 수 없는 것:</b> 관절 관계 그래프의 지표로 실패를 알아낼 수 있는지(실패와 재파지가 구분되지 않음), 실패의 원인(힘·토크·접촉 자료가 없음), "
        "실패 구간끼리 닮은 것이 실패의 특징인지 아니면 시점 효과인지.</li>"
        "<li><b>시점을 맞춘 비교(그림 9):</b> 같은 시점의 정상 파지 창과 비교해도 튼튼한 차이는 없었다. 오른다리–오른팔 한 칸이 약한 후보로 남았지만 크기가 조건에 따라 크게 줄어든다.</li>"
        "<li><b>다음 단계:</b> 팀원 2와 공통 그래프 프로필을 합의한 뒤 다시 계산한다. 다음 사전 등록에는 부호뿐 아니라 크기 기준도 함께 둔다.</li>"
        "</ul></div>"
    )
    for stem, title, srcs in FIGS:
        png = ctx.out / f"{stem}.png"
        src = (
            "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode("ascii")
            if embed
            else f"{stem}.png"
        )
        parts.append(f"<h2>{html.escape(title)}</h2><img src='{src}' alt='{html.escape(title)}'>")
        parts.append(
            f"<div class='mean'><b>이 그림이 뜻하는 것:</b> {html.escape(MEANING[stem])}</div>"
        )
        if stem == "fig2_failure_traces":
            parts.append(_ankle_html(ctx.facts["right_ankle_roll"]))
            srcs = (*srcs, "joint_offset")
        parts.append(
            "<p class='src'>출처 run: " + ", ".join(html.escape(SOURCES[x]) for x in srcs) + "</p>"
        )
    parts.append(
        "<h1 style='margin-top:2.5em'>시뮬 합성 실패 분석 (별도 절)</h1>"
        "<div class='box'><b>주의:</b> 이 절은 MuJoCo 시뮬레이션에서 일부러 만든 합성 실패(SIM_FAILURE)다. 실제 로봇 실패가 아니며 위의 실측 결과와 섞지 않는다. "
        "상자 하나, 스크립트 팔 동작, GR00T 하체 정책이라 실측(사람 원격조종, 쓰레기 봉투)과 조건이 다르다. 건수는 실제 실패 빈도가 아니다.</div>"
        "<ol class='sum'>"
        "<li>시뮬 실패 라벨은 방해 조건과 거의 일대일로 묶여 있다.</li>"
        f"<li>같은 조건 안의 실패 대 성공: 그래프 지표 6개 모두 차이 없음(보정 p 최소 {ctx.facts['sim_global_min_holm']:.2f}). 실측과 같은 결론이다.</li>"
        "<li>관절 관계를 가장 크게 가르는 것은 방해 조건이다. 실측 그래프와 시뮬 그래프의 대응은 유형과 무관하게 약하다.</li></ol>"
    )
    for stem, title, srcs in SIM_FIGS:
        png = ctx.out / f"{stem}.png"
        src = (
            "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode("ascii")
            if embed
            else f"{stem}.png"
        )
        parts.append(f"<h2>{html.escape(title)}</h2><img src='{src}' alt='{html.escape(title)}'>")
        parts.append(
            f"<div class='mean'><b>이 그림이 뜻하는 것:</b> {html.escape(MEANING[stem])}</div>"
        )
        if stem == "fig6_sim_composition":
            parts.append(_sim_family_html(ctx))
        parts.append(
            "<p class='src'>출처 run: " + ", ".join(html.escape(SOURCES[x]) for x in srcs) + "</p>"
        )
    parts.append(_a07_html(ctx, embed))
    parts.append(s1s.stage1_html(ctx, embed))
    parts.append(
        "<h2>용어</h2><dl>"
        + "".join(f"<dt>{html.escape(a)}</dt><dd>{html.escape(b)}</dd>" for a, b in GLOSSARY)
        + "</dl>"
    )
    parts.append(
        "<div class='lim'><b>한계</b><ul><li>공통 그래프 프로필 합의 전의 탐색 결과다. 수치는 확인 결과가 "
        "아니며 합의한 프로필로 다시 계산한다.</li><li>관계·차이는 관절 사이 추종 오차(목표 − 실제)의 "
        "공변까지만 해석한다. 파지 구간은 POSE 모드라 제어기 입력(조작자 자세) 공변일 수 있다.</li>"
        "<li>유도 실패(81–117번)와 정상은 세션이 달라 세션 차이가 남는다. 실패는 늘 재파지보다 먼저 온다."
        "</li><li>토크·접촉력·무게중심 근거가 없어 원인은 미확정이다.</li>"
        "<li>시뮬 절은 합성 실패이며 실제 실패 근거로 쓰지 않는다. 시뮬 라벨 일부는 비교에 쓴 신호와 같은 사건으로 정해졌다.</li>"
        "<li>A07: POSE 모드라 관절 움직임 관계는 조작자 시연 패턴과 제어기를 함께 반영한다. 인과로 읽지 않는다. 속도는 위치 미분값이다.</li>"
        "<li>실측 재생 1단계: 시뮬 결과이며 실로봇 근거가 아니다(절 안 ⑤ 참고).</li></ul></div></body></html>"
    )
    return "\n".join(parts)


def page(ctx):
    for name, embed in (
        ("A04_RESULTS_SUMMARY.html", False),
        ("A04_RESULTS_SUMMARY_standalone.html", True),
    ):
        path = ctx.out / name
        path.write_text(_html(ctx, embed), encoding="utf-8")
        ctx.written.append(path)
    import re

    text = (ctx.out / "A04_RESULTS_SUMMARY_standalone.html").read_text(encoding="utf-8")
    text = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "data:", text)
    text += (
        (ctx.out / "A04_RESULTS_SUMMARY.html").read_text(encoding="utf-8").replace("src='", "x='")
    )

    external = re.findall(r"(?:src|href)=['\"](?!data:)([^'\"]+)", text)
    leaks = [
        w
        for w in ("/home/", "\\\\wsl", "file:", "/tmp/", "~/", ".local/share", "clip")
        if w in text
    ]
    check(
        ctx,
        "standalone HTML loads no external file and holds no local path or clip id",
        not external and not leaks,
        f"external refs {external}, found {leaks}",
    )


def main(argv):
    root = Path("~/humanoid/outputs").expanduser()
    if "--outputs" in argv:
        root = Path(argv[argv.index("--outputs") + 1]).expanduser()
    a07_root = root
    if "--a07-outputs" in argv:
        a07_root = Path(argv[argv.index("--a07-outputs") + 1]).expanduser()
    s1_root = root
    if "--stage1-outputs" in argv:
        s1_root = Path(argv[argv.index("--stage1-outputs") + 1]).expanduser()
    ctx = Ctx()
    ctx.src = {k: root / v for k, v in SOURCES.items()}
    ctx.a07 = {k: a07_root / v for k, v in A07_SOURCES.items()}
    ctx.a07["a07_stage2"] = a07_root / A07_STAGE2
    ctx.stage1 = {k: s1_root / v for k, v in s1s.STAGE1_SOURCES.items()}
    missing = [
        str(p)
        for p in [*ctx.src.values(), *ctx.a07.values(), *ctx.stage1.values()]
        if not p.is_dir()
    ]
    if missing:
        print("missing run folders:", *missing, sep="\n  ")
        return 2
    now = datetime.now(UTC)
    ctx.out = root / "A04" / f"{now:%Y%m%dT%H%M%SZ}-a04-a07-results-summary-{uuid4().hex[:8]}"
    ctx.out.mkdir(parents=True, exist_ok=False)
    ctx.written, ctx.inputs, ctx.checks, ctx.facts = [], {}, [], {}
    rf.base._font()
    for f in (fig1, fig2, fig3, fig4, fig5, fig9, fig6, fig7, fig8, a07, s1s.stage1):
        f(ctx)
    page(ctx)
    sha, dirty = rf.git_commit()
    manifest = {
        "status": "EXPLORATORY_BEFORE_PROFILE_AGREEMENT",
        "created_at": now.isoformat(),
        "git_commit": sha,
        "git_dirty": dirty,
        "script": "src/g1_failure/graph/results_summary.py",
        "new_statistics": "none (figures and page from existing run files)",
        "inputs": [{"path": p, "sha256": s} for p, s in sorted(ctx.inputs.items())],
        "outputs": [{"path": p.name, "sha256": rf.sha256(p)} for p in ctx.written],
        "checks": ctx.checks,
        "facts": ctx.facts,
    }
    (ctx.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(ctx.out)
    for c in ctx.checks:
        print("PASS" if c["ok"] else "FAIL", c["check"], "|", c["evidence"])
    return 0 if all(c["ok"] for c in ctx.checks) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
