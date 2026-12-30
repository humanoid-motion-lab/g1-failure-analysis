# ruff: noqa: E501  (Korean figure captions and HTML text are kept on one line each)
"""'실측 재생 1단계' section of the A04/A07 results summary (no new statistics).

Reads the stage-0, stage-0b (deploy), stage-1 pilot and stage-1 main run folders of the
real-action replay (branch plan/sim-generation-v2, analysis A06) and draws three figures:
the method (twin pairing, pilot -> main), detection / false alarm / lead time per signal, and
the pilot fall-share grid. Every stated number is read from those run files.
"""

import csv
import html
import json
from pathlib import Path

import numpy as np

from g1_failure.graph import readable_figures as rf

plt = rf.plt
STAGE1_SOURCES = {
    "stage0": "A06/20261230T053545Z-real-action-replay-stage0-c5a7bc80",
    "stage0b_deploy": "A06/20261230T063705Z-real-action-replay-stage0b-deploy-632f14ee",
    "pilot": "A06/20261230T072747Z-real-action-replay-stage1-pilot-e8d7cb9f",
    "main": "A06/20261230T073425Z-real-action-replay-stage1-main-6f7e3e8b",
    "probe_r1": "A06/20261230T081535Z-real-action-replay-stage1-v3-probe-380f6927",
    "probe_r2": "A06/20261230T083616Z-real-action-replay-stage1-v3-probe-2bb94036",
    "probe_r3": "A06/20261230T084958Z-real-action-replay-stage1-v3-probe-77280e6d",
}
PROBES = {  # handle track, config v3 DRAFT revisions (exploratory, 3 sources x twin 0)
    "probe_r1": "1차: 손잡이를 받침대에 고정했다가 손 닫힘 명령에 풀기, 바닥 추가(두께 0.02 m)",
    "probe_r2": "2차: 배치를 손바닥 법선(감싸는 쪽)으로 4.63 cm 띄움, 바닥 두께 0.10 m, 속도 기록",
    "probe_r3": "3차(마지막): 손–바닥 충돌 켬(충돌 비트만), 배치 검사, 관통 시 접촉 기록",
}
STOP_RULE_COMMIT = "8f4885b"
CONFIG_SHA = "e337e264faddcc9a05a172fc826ef7e580aef765212346da4075f2d8ef7f6756"
BLUE, ORANGE, GRAY, INK = "#257de0", "#f47230", "#8a8a8a", "#333333"
SIGNAL_KO = {
    "S1_R5_tilt": "S1 몸통 기울기",
    "S2_pelvis_drop": "S2 골반 높이 내려감",
    "S3_tracking_departure": "S3 하체 추종 이탈",
    "S4_D": "S4 협응 이탈 D",
}
MOD_KO = {
    "F1_arm_swing": "F1 팔 크게 휘두르기",
    "F2_waist_pitch_command": "F2 허리 명령 과하게 숙이기",
    "F3_leg_target_offset": "F3 다리 목표 어긋남",
    "E1_push": "E1 밀기(환경 대조)",
    "E2_low_foot_friction": "E2 발 마찰 낮추기(환경 대조)",
    "C1_under_reach": "C1 덜 뻗음",
    "C2_early_close": "C2 일찍 닫음",
    "C3_endpoint_offset": "C3 끝점 어긋남",
}
UNIT = {
    "F1_arm_swing": "rad",
    "F2_waist_pitch_command": "rad",
    "F3_leg_target_offset": "rad",
    "E1_push": "N",
    "E2_low_foot_friction": "마찰계수",
    "C1_under_reach": "α",
    "C2_early_close": "s",
    "C3_endpoint_offset": "cm",
}
SHORT_KO = {
    "S1_R5_tilt": "S1\n기울기",
    "S2_pelvis_drop": "S2\n골반 높이",
    "S3_tracking_departure": "S3\n추종 이탈",
    "S4_D": "S4\n협응 D",
}
VERDICT_KO = {
    "signal warns before the fall": "signal warns before the fall (넘어지기 전에 경보함)",
    "no warning confirmed": "no warning confirmed (경보 확인 안 됨)",
    "off-boundary: descriptive only": "경계 밖: 기술 통계만",
}


def _rows(ctx, path):
    with open(ctx_use(ctx, path), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _json(ctx, path):
    return json.loads(ctx_use(ctx, path).read_text(encoding="utf-8"))


def ctx_use(ctx, path):
    path = Path(path)
    ctx.inputs[str(path)] = rf.sha256(path)
    return path


def _save(ctx, fig, name):
    for ext, kw in (("png", {"dpi": 300}), ("svg", {})):
        p = ctx.out / f"{name}.{ext}"
        if p.exists():
            raise FileExistsError(p)
        fig.savefig(p, bbox_inches="tight", facecolor="white", **kw)
        ctx.written.append(p)
    plt.close(fig)


def _f(x):
    return None if x in ("", "None", "nan", None) else float(x)


CONFIG_COMPARISONS = 18  # analysis.comparisons_total of config v2


def holm(pvals):
    """Holm step-down adjusted p values in the given order."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, run, m = [0.0] * len(pvals), 0.0, len(pvals)
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * pvals[i]))
        adj[i] = run
    return adj


def holm_sensitivity(tests, size_criterion=0.3, alpha=0.05):
    """Holm over the config's full 18 comparisons: comparisons that were not run or not tested
    get p = 1. Returns {comparison: (p_holm_18, verdict)} for the tested rows."""
    tested = [r for r in tests if _f(r["p"]) is not None]
    pv = [_f(r["p"]) for r in tested] + [1.0] * (CONFIG_COMPARISONS - len(tested))
    adj = holm(pv)
    out = {}
    for r, a in zip(tested, adj, strict=False):
        ok = a < alpha and _f(r["mean_difference"]) >= size_criterion
        out[r["comparison"]] = (a, "signal warns before the fall" if ok else "no warning confirmed")
    return out


def stage1(ctx):
    """Facts, checks and figures of the stage-1 section."""
    s = ctx.stage1
    pilot_rec = _json(ctx, s["pilot"] / "run.json")
    main_rec = _json(ctx, s["main"] / "run.json")
    for name, rec in (("pilot", pilot_rec), ("main", main_rec)):
        ctx.checks.append(
            {
                "check": f"stage-1 {name} run is PASS with the frozen v2 config",
                "ok": rec["results"]["status"] == "PASS" and rec["config"]["sha256"] == CONFIG_SHA,
                "evidence": rec["config"]["sha256"][:12],
            }
        )
        bad = [
            g["path"]
            for g in rec["generated_files"]
            if rf.sha256(s[name] / g["path"]) != g["sha256"]
        ]
        ctx.checks.append(
            {
                "check": f"stage-1 {name} files match its run.json",
                "ok": not bad,
                "evidence": f"mismatch {bad}",
            }
        )
    probes = []
    for key, what in PROBES.items():
        rec = _json(ctx, s[key] / "run.json")
        sm = _json(ctx, s[key] / "summary.json")
        bad = [
            g["path"]
            for g in rec["generated_files"]
            if rf.sha256(s[key] / g["path"]) != g["sha256"]
        ]
        ctx.checks.append(
            {
                "check": f"stage-1 handle {key} files match its run.json and it read a v3 DRAFT config",
                "ok": not bad
                and rec["config"]["path"].endswith("real_action_replay_stage1_v3_draft.json"),
                "evidence": f"mismatch {bad}; {rec['results']['summary'][:80]}",
            }
        )
        probes.append(
            {
                "key": key,
                "what": what,
                "run": Path(STAGE1_SOURCES[key]).name,
                "commit": rec["git_commit_sha"][:7],
                "config": rec["config"]["sha256"][:8],
                "labels": sm["labels"],
                "grasped": sm["grasped"],
                "n": sm["n"],
                "penetrations": sm.get("floor_penetrations"),
            }
        )
    ctx.checks.append(
        {
            "check": "stage-1 handle track: no probe reached GRASPED (page says the track is on hold)",
            "ok": all(q["grasped"] == 0 for q in probes) and len(probes) == 3,
            "evidence": str([(q["key"], q["labels"]) for q in probes]),
        }
    )
    st0 = _json(ctx, s["stage0"] / "summary.json")
    st0b = _json(ctx, s["stage0b_deploy"] / "summary.json")
    psum = _json(ctx, s["pilot"] / "summary.json")
    thr = _json(ctx, s["pilot"] / "thresholds.json")
    grid = _rows(ctx, s["pilot"] / "grid.csv")
    msum = _json(ctx, s["main"] / "summary.json")
    metrics = _rows(ctx, s["main"] / "metrics.csv")
    tests = _rows(ctx, s["main"] / "tests.csv")
    evals = _rows(ctx, s["main"] / "evaluations.csv")
    ctx.facts["stage1"] = f = {
        "config_sha": CONFIG_SHA,
        "pilot_commit": pilot_rec["git_commit_sha"],
        "main_commit": main_rec["git_commit_sha"],
        "stage0_state_replay_m": st0["methods"]["state_replay"]["median_of_episode_medians_m"],
        "stage0_target_replay_m": st0["methods"]["target_replay"]["median_of_episode_medians_m"],
        "stage0b_policy": [
            st0b["methods"]["balance_policy"]["standing"],
            st0b["methods"]["balance_policy"]["n"],
        ],
        "stage0b_leg_pd": [
            st0b["methods"]["leg_state_pd"]["standing"],
            st0b["methods"]["leg_state_pd"]["n"],
        ],
        "pilot": psum,
        "main": msum,
        "thresholds": {
            k: {"threshold": v["threshold"], "ratio": v["ratio"], "gate_passed": v["gate_passed"]}
            for k, v in thr.items()
        },
        "metrics": metrics,
        "tests": tests,
        "grid": grid,
        "probes": probes,
    }
    tested = [r for r in tests if _f(r["p"]) is not None]
    rerun = holm([_f(r["p"]) for r in tested])
    ctx.checks.append(
        {
            "check": "stage-1 Holm over the comparisons that ran reproduces the run's p_holm",
            "ok": all(abs(a - _f(r["p_holm"])) < 1e-12 for a, r in zip(rerun, tested, strict=True)),
            "evidence": [round(a, 6) for a in rerun],
        }
    )
    f["holm18"] = holm_sensitivity(tests)
    same = [f["holm18"][r["comparison"]][1] == r["verdict"] for r in tested]
    ctx.checks.append(
        {
            "check": "stage-1 Holm sensitivity (18 comparisons, p = 1 for the rest) keeps every verdict (page says so)",
            "ok": all(same) and len(same) == 4,
            "evidence": {k: [round(v[0], 6), v[1]] for k, v in f["holm18"].items()},
        }
    )
    n_tests = len(tests)
    ctx.checks.append(
        {
            "check": "stage-1 main tests table has the 8 comparisons that ran",
            "ok": n_tests == 8,
            "evidence": f"{n_tests} rows",
        }
    )
    _fig_method(ctx, f)
    _fig_results(ctx, f, evals)
    _fig_grid(ctx, f)


def _box(ax, x, y, w, h, text, color, fill="#ffffff"):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fill, edgecolor=color, linewidth=1.6))
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=10.5,
        color=INK,
        linespacing=1.4,
    )


def _arrow(ax, a, b, text=""):
    ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "-|>", "color": GRAY, "lw": 1.4})
    if text:
        ax.text(
            (a[0] + b[0]) / 2,
            (a[1] + b[1]) / 2 + 0.25,
            text,
            ha="center",
            fontsize=9,
            color="#555555",
        )


def _fig_method(ctx, f):
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")
    _box(
        ax,
        0.2,
        2.4,
        2.4,
        1.3,
        "실측 정상 에피소드\n집기 단계 동작\n(observation.state)",
        INK,
        "#f4f4f4",
    )
    _box(
        ax,
        3.6,
        3.7,
        3.0,
        1.3,
        "쌍둥이 k (수정 없음)\n초기 노이즈 + 목표 오프셋\nσ 0.01 rad, k = 0–3",
        BLUE,
    )
    _box(
        ax, 3.6, 1.1, 3.0, 1.3, "수정 run k\n쌍둥이 k와 같은 노이즈\n+ 수정 하나 (예: 밀기)", ORANGE
    )
    _arrow(ax, (2.6, 3.2), (3.6, 4.3))
    _arrow(ax, (2.6, 2.9), (3.6, 1.8))
    ax.text(5.1, 3.05, "같은 시드로 짝", ha="center", fontsize=9.5, color="#555555")
    _box(
        ax,
        7.6,
        3.7,
        4.1,
        1.3,
        "예비: 원본 10개\n쌍둥이 40개 → 신호 기준점\n수정 격자 → 본 범위(넘어짐 약 50%)",
        INK,
        "#f4f4f4",
    )
    _box(
        ax,
        7.6,
        1.1,
        4.1,
        1.3,
        "본: 원본 30개 (예비와 겹치지 않음)\n수정 run → 검출률(0.2 s 이상 앞서)\n쌍둥이 120개 → 오경보율",
        INK,
        "#f4f4f4",
    )
    _arrow(ax, (6.6, 4.3), (7.6, 4.3))
    _arrow(ax, (6.6, 1.8), (7.6, 1.8))
    _arrow(ax, (9.65, 3.7), (9.65, 2.4))
    ax.text(9.8, 3.05, "기준점·범위 고정", ha="left", va="center", fontsize=9, color="#555555")
    ax.text(
        6,
        0.35,
        "시뮬(MuJoCo, GR00T 균형 정책, deploy 설정). 실로봇 결과가 아니다.",
        ha="center",
        fontsize=9.5,
        color="#555555",
    )
    _save(ctx, fig, "s1_fig1_method")


def _fig_results(ctx, f, evals):
    mods = ["E1_push", "F3_leg_target_offset"]
    sigs = list(SIGNAL_KO)
    met = {(r["signal"], r["mod"]): r for r in f["metrics"]}
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for ax, mod in zip(axes[:2], mods, strict=True):
        x = np.arange(len(sigs))
        det = [_f(met[(s_, mod)]["detection_share"]) or 0 for s_ in sigs]
        fa = [_f(met[(s_, mod)]["false_alarm_share"]) or 0 for s_ in sigs]
        ax.bar(x - 0.19, det, 0.36, color=BLUE, label="검출률 (넘어진 run, 0.2 s 이상 앞서 경보)")
        ax.bar(x + 0.19, fa, 0.36, color=ORANGE, label="오경보율 (같은 시드 쌍둥이)")
        for i, (d, a) in enumerate(zip(det, fa, strict=True)):
            ax.text(i - 0.19, d + 0.02, f"{d:.2f}", ha="center", fontsize=9, color=INK)
            if a > 0:
                ax.text(i + 0.19, a + 0.02, f"{a:.2f}", ha="center", fontsize=9, color=INK)
        b = f["main"]["boundary"][mod]
        tag = "검정 대상" if b["on_boundary"] else "경계 밖: 기술 통계만"
        n_f = met[(sigs[0], mod)]["n_fallen"]
        ax.set_title(
            f"{MOD_KO[mod]}\n넘어짐 {b['fall_share']:.2f} (넘어진 run {n_f}/120), {tag}",
            fontsize=11,
        )
        ax.set_xticks(x, [SHORT_KO[s_] for s_ in sigs], fontsize=9.5)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("비율")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#eeeeee")
        ax.set_axisbelow(True)
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels_,
        loc="lower left",
        bbox_to_anchor=(0.03, -0.06),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.03, -0.1, "오경보율이 0인 막대는 값 표시를 생략했다(높이 0).", fontsize=9, color="#555555"
    )
    ax = axes[2]
    data, labels, colors = [], [], []
    for s_ in sigs:
        for mod, col in (("E1_push", BLUE), ("F3_leg_target_offset", GRAY)):
            v = [
                float(r["lead_s"])
                for r in evals
                if r["signal"] == s_
                and r["mod"] == mod
                and r["fell"] == "True"
                and r["lead_s"] not in ("", "None")
            ]
            data.append(v if v else [np.nan])
            labels.append(f"{SIGNAL_KO[s_].split()[0]}\n{mod.split('_')[0]}")
            colors.append(col)
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, medianprops={"color": INK})
    for p, col in zip(bp["boxes"], colors, strict=True):
        p.set_facecolor("white")
        p.set_edgecolor(col)
        p.set_linewidth(1.6)
    ax.axhline(0.2, color=ORANGE, lw=1.2, ls="--")
    ax.text(len(data) + 0.4, 0.2, "0.2 s 기준", va="center", fontsize=9, color="#555555")
    ax.axhline(0.5, color=GRAY, lw=1, ls=":")
    ax.text(len(data) + 0.4, 0.5, "0.5 s(기술)", va="center", fontsize=9, color="#555555")
    ax.set_xticks(range(1, len(data) + 1), labels, fontsize=8.5)
    ax.set_ylabel("선행 시간 (s) = 넘어짐 시각 - 경보 시각")
    ax.set_title(
        "선행 시간 (넘어진 run 중 경보가 있던 run)\n파랑 E1 밀기, 회색 F3 다리 목표", fontsize=11
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(ctx, fig, "s1_fig2_detection")


def _fig_grid(ctx, f):
    by = {}
    for r in f["grid"]:
        by.setdefault((r["track"], r["mod"]), []).append((float(r["value"]), float(r["share"])))
    keys = [k for k in by if k[0] == "fall"] + [k for k in by if k[0] == "grasp"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.4))
    ranges = f["pilot"]["main_ranges"]
    for ax, key in zip(axes.flat, keys, strict=False):
        vals = by[key]
        x = np.arange(len(vals))
        col = BLUE if key[0] == "fall" else GRAY
        ax.axhspan(0.3, 0.7, color="#f2f2f2")
        ax.axhline(0.5, color="#bbbbbb", lw=1, ls="--")
        ax.plot(x, [v[1] for v in vals], color=col, lw=2, marker="o", ms=8)
        ax.set_xticks(x, [f"{v[0]:g}" for v in vals])
        ax.set_ylim(-0.05, 1.05)
        r = ranges.get(key[1], {})
        note = (
            f"본 범위 {r['range'][0]:g}–{r['range'][1]:g}" + (" (steep)" if r.get("steep") else "")
            if "range" in r
            else "본 범위 없음 → 본 단계 제외"
        )
        if key[0] == "grasp":
            note = "트랙 멈춤 (쌍둥이 GRASPED 0/40)"
        ax.set_title(f"{MOD_KO[key[1]]}\n{note}", fontsize=10.5)
        ax.set_xlabel(UNIT[key[1]], fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat[len(keys) :]:
        ax.axis("off")
    axes[0, 0].set_ylabel("넘어짐 비율 (원본 10개)")
    axes[1, 0].set_ylabel("실패 라벨 비율 (원본 10개)")
    fig.tight_layout()
    _save(ctx, fig, "s1_fig3_pilot_grid")


def stage1_html(ctx, embed):
    import base64

    f = ctx.facts["stage1"]
    p, m = f["pilot"], f["main"]

    def img(stem, title):
        png = ctx.out / f"{stem}.png"
        src = (
            "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode("ascii")
            if embed
            else f"{stem}.png"
        )
        return f"<h2>{html.escape(title)}</h2><img src='{src}' alt='{html.escape(title)}'>"

    thr = f["thresholds"]
    met = {(r["signal"], r["mod"]): r for r in f["metrics"]}
    e1 = m["boundary"]["E1_push"]
    f3 = m["boundary"]["F3_leg_target_offset"]
    src_line = (
        f"<p class='src'>출처: config SHA-256 {f['config_sha'][:12]}…(v2, FROZEN), 예비 코드 커밋 {f['pilot_commit'][:7]}, 본 코드 커밋 {f['main_commit'][:7]}; run "
        + ", ".join(html.escape(Path(v).name) for k, v in STAGE1_SOURCES.items() if k not in PROBES)
        + f"; 손잡이 탐색 run 3개는 config v3 초안(DRAFT), 멈춤 규칙 커밋 {STOP_RULE_COMMIT}"
        + "</p>"
    )
    out = [
        "<h1 style='margin-top:2.5em'>실측 재생 1단계 (시뮬, 별도 절)</h1>",
        "<div class='box'><b>주의:</b> 이 절은 실측 정상 동작을 MuJoCo 시뮬에서 다시 재생하고 가짜 수정을 넣어 본 결과다(SIM_FAILURE). 실제 로봇 결과가 아니며, 원인이나 인과를 말하지 않는다.</div>",
        "<h2>① 왜 했나</h2>",
        "<p>실측 데이터에는 넘어짐이 없고, 유도 실패는 대부분 손이 닿기 전 실패다. 그래서 사람이 실제로 한 동작(정상 에피소드의 집기 단계)을 시뮬에서 재생하면서 한 가지씩 일부러 어긋나게 만들었다. "
        "그리고 두 가지를 물었다. (1) 몸통 기울기 같은 신호가 넘어지기 전에 경보를 울리는가. (2) 손가락 잔차 감지기 R4·R7(패널티 규정 v1의 빈손 쥠·쥔 채 더 닫힘)이 '아예 못 쥠'을 잡는가.</p>",
        "<ul>"
        f"<li><b>0단계 관문(재생 충실도):</b> 골반을 고정하고 실측 관절 각도를 목표로 재생하면 손바닥 위치 오차의 중앙값이 {f['stage0_state_replay_m'] * 100:.1f} cm였다(기준 3 cm, 통과). "
        f"action.wbc를 목표로 쓰면 {f['stage0_target_replay_m'] * 100:.1f} cm로 통과하지 못했다.</li>"
        f"<li><b>0b 관문(서 있기):</b> 골반을 풀고 바닥에 세운 뒤 실측 동작을 재생했다. 모든 관절을 위치 제어로 따라가게 하면 {f['stage0b_leg_pd'][0]}/{f['stage0b_leg_pd'][1]}개만 서 있었다. "
        f"다리·허리를 GR00T 균형 정책에 맡기면 {f['stage0b_policy'][0]}/{f['stage0b_policy'][1]}개 모두 서 있었다. 그래서 넘어짐 트랙은 균형 정책 위에서 했다(제어기 설정은 배포용 deploy).</li>"
        "</ul>",
        "<h2>② 어떻게 했나</h2>",
        "<ul>"
        "<li><b>쌍둥이:</b> 같은 원본을 아주 작은 노이즈만 넣고 수정 없이 재생한 run이다. 초기 자세와 목표에 σ 0.01 rad를 더했다. 원본마다 4개를 만들었다.</li>"
        "<li><b>짝짓기:</b> 수정 run k는 쌍둥이 k와 노이즈가 똑같고 수정만 다르다. 그래서 오경보(수정이 없는데 울린 경보)를 같은 조건에서 잴 수 있다.</li>"
        "<li><b>예비 → 본:</b> 예비 원본 10개로 신호 기준점과 수정 크기 범위(넘어짐이 절반쯤 나는 범위)를 먼저 정했다. 이 값을 고정한 뒤, 겹치지 않는 본 원본 30개로 평가했다. 기준점을 정한 run과 평가한 run이 다르다.</li>"
        "<li><b>경보와 검출:</b> 신호가 기준점을 5프레임(0.1 s) 연속 넘으면 경보다. 넘어지기 0.2 s 이상 전에 경보가 울렸으면 '검출'로 센다.</li>"
        "</ul>",
        img(
            "s1_fig1_method", "그림 S1-1. 원본 → 쌍둥이·수정 run 짝, 예비에서 기준점 → 본에서 평가"
        ),
        "<h2>③ 결과</h2>",
        "<h3>예비 단계에서 걸린 멈춤 조건</h3><ul>"
        f"<li><b>아예 안 됨 트랙(손잡이 쥐기)은 멈췄다.</b> 수정 없는 쌍둥이 40개 중 손잡이를 쥐고 든 것(GRASPED)이 {p['grasp']['twin_labels'].get('GRASPED', 0)}개였다(기준 32개 이상). "
        "탐색 진단(원본 5개)에서는 손바닥 몸체(손목 끝 링크)가 손을 닫기 0.6–1.6 s 전에 손잡이를 쳐서 받침대에서 떨어뜨렸다. 손잡이 중심을 손바닥 점에 두는 배치 규칙에서는 손바닥이 다가오는 길목에 손잡이가 놓인다. "
        f"그래서 R4·R7의 시뮬 검출률·오경보율은 내지 않았다(예비 기준점만: R4 {thr['R4']['threshold']:.3f}, R7 {thr['R7']['threshold']:.3f} rad, 다양성 관문 실패로 10개 극값 규칙).</li>"
        f"<li><b>넘어짐 트랙의 쌍둥이 넘어짐:</b> {p['fall']['twins_fell']}/40(기준 10% 이하, 통과).</li>"
        "<li><b>본 범위를 못 찾은 수정:</b> F1 팔 휘두르기(최대 3 rad), F2 허리 명령(최대 1.2 rad), E2 발 마찰(최소 0.1)이다. 격자 전체에서 한 번도 넘어지지 않아 본 단계에서 뺐다(그림 S1-3).</li>"
        f"<li><b>다양성 관문:</b> S1–S4 모두 통과했다(비율 {', '.join(f'{thr[s_]["ratio"]:.2f}' for s_ in SIGNAL_KO)}). 쌍둥이 4개가 원본 사이 차이에 비해 충분히 다르다는 뜻이다.</li>"
        "</ul>",
        img(
            "s1_fig3_pilot_grid",
            "그림 S1-3. 예비: 수정 크기별 넘어짐(위)·실패 라벨(아래) 비율, 회색 띠 0.3–0.7",
        ),
        "<h3>본 단계 (원본 30개 × 4번)</h3>",
        f"<p>남은 수정은 F3 다리 목표 어긋남(0.3–0.4 rad)과 E1 밀기(200–300 N)다. 본 단계의 넘어짐 비율은 E1 {e1['fall_share']:.2f}로 경계 표집 범위(0.3–0.7) 안이었다. "
        f"F3는 {f3['fall_share']:.2f}로 범위를 넘어 기술 통계만 낸다. 쌍둥이 120개는 하나도 넘어지지 않았다.</p>",
    ]
    trs = []
    for r in f["tests"]:
        mod = r["mods"]
        mt = met[(r["signal"], mod)]
        p_h = _f(r["p_holm"])
        h18 = f["holm18"].get(r["comparison"])
        trs.append(
            f"<tr><td>{html.escape(SIGNAL_KO[r['signal']])}</td><td>{html.escape(MOD_KO[mod])}</td><td>{mt['n_fallen']}</td>"
            f"<td>{_f(mt['detection_share']):.2f}</td><td>{_f(mt['false_alarm_share']):.3f}</td>"
            f"<td>{'' if _f(mt['lead_median_s']) is None else f'{_f(mt["lead_median_s"]):.2f}'}</td>"
            f"<td>{_f(mt['detection_share_lead_0_5s_descriptive']):.2f}</td>"
            f"<td>{_f(r['mean_difference']):.2f}</td><td>{r['n_sources']}</td><td>{'—' if p_h is None else f'{p_h:.4f}'}</td>"
            f"<td>{html.escape(VERDICT_KO[r['verdict']])}</td>"
            f"<td>{'—' if h18 is None else f'{h18[0]:.4f}'}</td><td>{'—' if h18 is None else html.escape(VERDICT_KO[h18[1]])}</td></tr>"
        )
    out.append(
        "<table><tr><th>신호</th><th>수정</th><th>넘어진 run</th><th>검출률</th><th>오경보율</th><th>선행 중앙값 (s)</th><th>0.5 s 이상 앞선 비율(기술)</th>"
        "<th>원본별 차이 평균</th><th>원본 수</th><th>Holm p (돈 비교 안)</th><th>판정 (config 문장)</th><th>Holm p 감도 (비교 18개)</th><th>감도 기준 판정</th></tr>"
        + "".join(trs)
        + "</table>"
    )
    out.append(
        "<p class='small'>원본별 차이 = 그 원본의 검출률 − 같은 시드 쌍둥이의 오경보율. 넘어진 run이 하나 이상인 원본만 쓴다. 부호 뒤집기 검정(양측, 10000회)을 쓰고, Holm 보정은 config의 가족 안에서 실제로 돈 비교에만 적용했다(대조 가족 E1 4개). 크기 기준은 0.3이다. "
        "config의 비교 18개 중 돈 것은 8개다. 1차 가족 4개(F3)는 경계 밖이라 검정하지 않았고, 아예 안 됨 6개와 E2 4개는 돌지 않았다. "
        "S4 × F1(수정 자체 감지, 해석 제외로 표시할 짝)은 F1이 빠져 결과가 없다. "
        "<b>Holm 감도:</b> config 원래 범위(비교 18개 전체를 한 묶음으로, 돌지 않았거나 검정하지 않은 비교 14개는 p = 1로 둠)로 다시 보정한 값과 그 기준의 판정을 오른쪽 두 열에 함께 적었다. 두 기준의 판정이 같다.</p>"
    )
    out.append(img("s1_fig2_detection", "그림 S1-2. 신호별 검출률·오경보율과 선행 시간"))
    out.append(src_line)
    pr_rows = "".join(
        f"<tr><td>{html.escape(q['what'])}</td><td>{html.escape(q['run'])}</td><td>{q['config']}…, {q['commit']}</td>"
        f"<td>{q['grasped']}/{q['n']}</td><td>{html.escape(', '.join(f'{k} {v}' for k, v in q['labels'].items()))}</td>"
        f"<td>{'기록 안 함' if q['penetrations'] is None else q['penetrations']}</td></tr>"
        for q in f["probes"]
    )
    out.append(
        "<h3>아예 안 됨 트랙(손잡이 쥐기): 보류</h3>"
        "<p>예비 단계에서 멈춘 뒤, 손잡이 규칙만 고친 config v3 초안(DRAFT)으로 탐색을 세 번 했다. 예비 원본 앞 3개(12, 19, 22)의 쌍둥이 하나씩이다. "
        f"통과 기준(GRASPED 2/3 이상, 바닥 관통 0건)과 멈춤 규칙(마지막에도 통과 못 하면 트랙 보류)은 실행 전에 커밋했다(멈춤 규칙 커밋 {STOP_RULE_COMMIT}).</p>"
        "<table><tr><th>시도</th><th>run</th><th>config·코드</th><th>GRASPED</th><th>라벨</th><th>바닥 관통</th></tr>"
        + pr_rows
        + "</table>"
        "<p>세 번 모두 GRASPED 0/3이라 멈춤 규칙에 따라 손잡이 트랙을 보류했다. 그래서 R4·R7의 시뮬 검출률·오경보율은 없다. 이 절의 본 결과는 E1(밀기)에서 S1–S4 네 신호뿐이다.</p>"
    )
    s4e1 = met[("S4_D", "E1_push")]
    out += [
        "<h2>④ 패널티 규정에 주는 뜻 (감지기 후보로서만, 보상 항 아님)</h2><ul>"
        "<li>시뮬에서 밀어서 넘어뜨린 경우(E1), S1–S4 네 신호 모두 config 판정 문장 'signal warns before the fall'에 해당했다. 넘어지기 전 경보 감지기 후보로 남길 근거가 시뮬 안에서는 있다.</li>"
        f"<li>다만 S1 기울기와 S2 골반 높이는 넘어짐 정의(골반 0.30 m 아래, 발·손이 아닌 몸의 바닥 접촉)와 같은 사건의 앞부분을 보는 신호다. 경보가 이르다는 것(선행 중앙값 S1 {_f(met[('S1_R5_tilt', 'E1_push')]['lead_median_s']):.2f} s, S2 {_f(met[('S2_pelvis_drop', 'E1_push')]['lead_median_s']):.2f} s)이 핵심이고, 검출률 1.00 자체는 놀랍지 않다.</li>"
        f"<li>S4 협응 이탈 D는 E1에서 검출률이 {_f(s4e1['detection_share']):.2f}로 낮다. F3에서는 0이었다(2 s 창이 차기 전에 넘어지는 경우가 많다).</li>"
        "<li>조작자 실수형 수정(F1, F2)은 시뮬 균형 정책이 모두 버텨 넘어지지 않았다. F3는 경계 밖이었다. 그래서 '조작자 실수로 넘어지기 전 경보'에 대한 검정 결과는 없다.</li>"
        "<li>R4·R7의 시뮬 검증은 하지 못했다. 손잡이 트랙은 탐색 세 번 뒤 멈춤 규칙에 따라 보류했다(③ 아예 안 됨 트랙).</li></ul>",
        "<h2>⑤ 한계</h2><ul>"
        "<li><b>손잡이 트랙 보류의 원인 후보(추정, 확인 안 함):</b> 바닥 높이를 실제 바닥이 아니라 '받침대 바로 아래' 규칙으로 정했다. 그래서 실측 손 궤적이 닫힘 전 89–100% 프레임에서 바닥 윗면보다 아래에 있었다(탐색 점검). "
        "손–바닥 충돌을 껐을 때는 손잡이가 바닥을 관통했고(1·2차), 켰을 때는 손이 손잡이에 닿지 못했다(3차, NO_REACH 3/3).</li>"
        "<li>배치 검사(손잡이 최저점 > 바닥 윗면)는 이 규칙에서는 구조상 항상 통과해서 정보를 주지 못했다.</li>"
        "<li>다음 시도 조건: 바닥 높이를 실측 발 위치와 손 최저점으로 정하고, 그 규칙을 실행 전에 커밋한다. 지금은 진행하지 않는다.</li>"
        "<li>시뮬 결과다. MuJoCo 모델, GR00T 균형 정책, 배포용 제어기 설정(deploy: 각속도 배율 0.5, 무릎 kp 200)에 따라 달라질 수 있다.</li>"
        "<li>실측 허리 목표를 그대로 넣는 조건(W_real)은 보류했다. 허리 목표와 실측 각도의 차이가 제어기 쪽 차이로 보여서다.</li>"
        "<li>쌍둥이 다양성은 작은 시뮬 노이즈(σ 0.01 rad)로 만든 것이다. 조작자마다 다른 동작을 대신하지 않는다.</li>"
        f"<li>본 원본은 30개다. 검정 단위는 원본이고, E1은 넘어진 run이 있는 원본 {next(r['n_sources'] for r in f['tests'] if r['mods'] == 'E1_push')}개로 검정했다. 효과가 작은 신호를 놓칠 수 있다.</li>"
        "<li>남은 두 수정의 본 범위는 모두 steep이다(격자 한 칸 사이에서 넘어짐 비율이 급히 바뀜). F3는 본 단계에서 경계를 벗어났다.</li>"
        "<li>F2 허리 명령은 상한 1.2 rad로 묶여 있다. 이 값은 균형 정책의 학습 명령 범위를 공개 파일에서 찾지 못해 쓴 대체값이다. 그래서 F2에서 넘어지지 않은 것이 정책이 강건해서인지 상한 때문인지 가를 수 없다.</li>"
        "<li>F1·F2·E2 격자 전체에서 넘어짐이 0/10이었던 것은 '이 범위에서 넘어짐 없음'으로만 읽는다. 더 큰 수정에서도 넘어지지 않는다는 뜻이 아니다.</li></ul>",
    ]
    return "\n".join(out)
