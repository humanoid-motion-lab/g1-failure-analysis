# ruff: noqa: E501  (Korean figure captions and HTML text are kept on one line each)
"""A04 results summary: five overview figures and one HTML page from existing run files.

Usage: python -m g1_failure.graph.results_summary [--outputs <outputs root>]

No new statistics: every number comes from an existing run file listed in SOURCES (plus the
episode signals for the drawn tracking-error traces of figure 2, and episodes.jsonl phase
boundaries for the time since pick start). No judging sheet is read; failure types come from
the run results. Writes a new folder outputs/A04/<time>-a04-results-summary-<id>/ with
PNG (300 dpi) and SVG per figure, A04_RESULTS_SUMMARY.html and manifest.json.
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
def fig2(ctx):
    types, first, seg = paired_types(ctx)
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
            "창 내내 일정하게 띠 밖에 있는 관절(예: 오른 발목·옆)은 실패 순간의 변화가 아니라 세션 차이"
            "(유도 실패 81–117번은 다른 세션)일 수 있음.",
        ],
        f"{SOURCES['envelope_v4']} (tracking_reference), failure-apply v2 segments",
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
            rf.METRIC_KO.get(mtr, mtr).replace("\n", " "),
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
        names.append(rf.METRIC_KO.get(r["feature"], r["feature"]).replace("\n", " "))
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
    fig.text(
        0.5,
        0.415,
        f"보조 결과(NBS, |t| > 3): 차이가 큰 관절 쌍 묶음 {comp['size']}쌍, 보정 p {comp['p_fwer']:.4f}. "
        "관절 쌍 중 어딘가에 차이가 있다는 근거일 뿐, 어느 쌍인지는 해석하지 않음.",
        ha="center",
        fontsize=9.5,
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
]


def page(ctx):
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
    ]
    parts = [
        "<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'>",
        "<title>A04 실패 분석 결과 요약</title>",
        "<style>body{font-family:'Noto Sans CJK KR','Malgun Gothic',sans-serif;max-width:1100px;"
        "margin:2em auto;color:#222;line-height:1.6}h1{font-size:1.6em}h2{margin-top:2em}"
        "img{width:100%;border:1px solid #eee}.src{font-size:.8em;color:#777}"
        "ol.sum li{margin:.3em 0}.lim{background:#f6f6f6;padding:1em;margin-top:2em}</style>",
        "</head><body><h1>A04 실패 분석 결과 요약 (탐색 결과)</h1><ol class='sum'>",
    ]
    parts += [f"<li>{html.escape(x)}</li>" for x in lines]
    parts.append("</ol>")
    for stem, title, srcs in FIGS:
        parts.append(
            f"<h2>{html.escape(title)}</h2><img src='{stem}.png' alt='{html.escape(title)}'>"
        )
        parts.append(
            "<p class='src'>출처 run: " + ", ".join(html.escape(SOURCES[s]) for s in srcs) + "</p>"
        )
    parts.append(
        "<div class='lim'><b>한계</b><ul><li>공통 그래프 프로필 합의 전의 탐색 결과다. 수치는 확인 결과가 "
        "아니며 합의한 프로필로 다시 계산한다.</li><li>관계·차이는 관절 사이 추종 오차(목표 − 실제)의 "
        "공변까지만 해석한다. 파지 구간은 POSE 모드라 제어기 입력(조작자 자세) 공변일 수 있다.</li>"
        "<li>유도 실패(81–117번)와 정상은 세션이 달라 세션 차이가 남는다. 실패는 늘 재파지보다 먼저 온다."
        "</li><li>토크·접촉력·무게중심 근거가 없어 원인은 미확정이다.</li></ul></div></body></html>"
    )
    path = ctx.out / "A04_RESULTS_SUMMARY.html"
    path.write_text("\n".join(parts), encoding="utf-8")
    ctx.written.append(path)


def main(argv):
    root = Path("~/humanoid/outputs").expanduser()
    if "--outputs" in argv:
        root = Path(argv[argv.index("--outputs") + 1]).expanduser()
    ctx = Ctx()
    ctx.src = {k: root / v for k, v in SOURCES.items()}
    missing = [str(p) for p in ctx.src.values() if not p.is_dir()]
    if missing:
        print("missing run folders:", *missing, sep="\n  ")
        return 2
    now = datetime.now(UTC)
    ctx.out = root / "A04" / f"{now:%Y%m%dT%H%M%SZ}-a04-results-summary-{uuid4().hex[:8]}"
    ctx.out.mkdir(parents=True, exist_ok=False)
    ctx.written, ctx.inputs, ctx.checks, ctx.facts = [], {}, [], {}
    rf.base._font()
    for f in (fig1, fig2, fig3, fig4, fig5):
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
