# ruff: noqa: E501
"""Reward and penalty progress page (one standalone HTML) from finished files only.

Reads, with SHA-256 recorded in manifest.json:
- team member 2's reward criteria at the PR #11 merge commit (json and md, fetched read-only from
  g1-success-analysis) and the PR state as GitHub returned it (gh pr view --json, saved file);
- docs/penalty/PPO_REWARD_DESIGN_PROPOSAL.md and docs/penalty/REWARD_PENALTY_ALIGNMENT.md of this
  branch (tables parsed, so the page cannot drift from them);
- the penalty rules v1 draft (another worktree, read-only) for the R1-R8 detector table;
- the real-action replay stage-1 main run folder (metrics.csv, tests.csv, summary.json).
No new statistics. Writes <outputs>/A07/<time>-reward-penalty-status-<id>/ with
REWARD_PENALTY_STATUS.html, the magnitude figure and manifest.json.

Usage: python -m g1_failure.graph.reward_penalty_status --criteria-json <json> --criteria-md <md>
       --pr-state <json> --penalty-doc <md> --stage1-main <run dir> --summary-run <folder name>
       [--outputs <root>]
"""

import argparse
import base64
import csv
import html
import io
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from g1_failure.graph import failure_relations as fr
from g1_failure.graph import reward_meeting_brief as rb

ROOT = rb.ROOT
PPO_DOC = ROOT / "docs/penalty/PPO_REWARD_DESIGN_PROPOSAL.md"
ALIGN_DOC = ROOT / "docs/penalty/REWARD_PENALTY_ALIGNMENT.md"
PPO_COMMIT = "54dee9a"
PENALTY_COMMIT = "1d25da9"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
OWNER_RE = ("team-member-2", "team member 2")

GLANCE = [
    # item, state, owner, basis (decision ids must exist in the merged criteria)
    ("성공 정의: 끝 상태 3초 연속 유지 시 +1, 종료", "정함", "팀원 2", ["G"]),
    (
        "사건 벌점 시작값: 넘어짐 −1(종료), 놓침 0(종료), 헛손질·한 손 이탈 −0.05, no_attempt −0.2",
        "정함 (시작값, 효과 실험으로 조정)",
        "팀원 2",
        ["D", "I"],
    ),
    ("넘어짐 기준: 상자 과제 골반 0.5 m 또는 40°", "정함", "팀원 2", ["C"]),
    (
        "넘어짐 기준: 쓰레기 과제(골반 최소 높이 + 발 아닌 몸 접촉)",
        "형태는 정함, 값(0.30 m, 무릎 처리)은 보류",
        "팀원 2",
        ["J"],
    ),
    ("R3–R7은 보상 항이 아님(감지·거르기·감시·종료용)", "정함", "팀원 2", ["K"]),
    ("유도 보상: 퍼텐셜, 다가가기·들기·유지 각 0.1(합 ≤ 0.3)", "정함", "팀원 2", ["M"]),
    (
        "γ (유도 보상 식의 γ = PPO γ)",
        "보류 (후보 0.995). 19 s 성공이 시도 후 실패보다 사건 벌점 하나(0.05) 이상 나으려면 γ ≥ 0.9968 (PPO 제안 7-3 (e))",
        "팀원 2·4",
        ["M"],
    ),
    (
        "정규화 벌점: [0, 1] 정규화 뒤 가중치",
        "방식 정함, 가중치 보류. 상한 후보(원칙 6, 할인 없는 기준 권장, 항별): 지금 값 7.0e-5, 예시 A 2.5e-4, 예시 B 1.4e-4",
        "팀원 2",
        ["I", "M"],
    ),
    (
        "커리큘럼 시작 상태(각본 nominal run 상태)",
        "보류 (deploy 설정으로 run 재생성 필요)",
        "팀원 2",
        ["N"],
    ),
    (
        "추종 보상이 성공을 묻지 않게: 결합 방식(G6)",
        "보류 (효과 실험)",
        "팀원 2·4, PoC 팀원 1",
        ["O"],
    ),
    ("진척 없음 벌점 T_np·ε·c", "후보 (정렬표 35번 행)", "팀원 4", []),
    ("no_attempt와 진척 없음 벌점의 통합", "보류", "팀원 2", ["I"]),
    ("R4·R7 시뮬 검증(실측 재생 1단계)", "보류 (손잡이 배치 문제로 트랙 멈춤)", "팀원 4", []),
]

PRINCIPLES = [
    (
        "1. 성공 보상은 크게, 드물게",
        ["G", "O"],
        "PPO 제안 1절(크기 비교), 38번 행",
        "성공 +1·종료(G). 추종 보상이 성공을 묻지 않게 하는 조건(O). γ = 0.99에서는 19 s 성공과 시도 후 실패의 차이가 0.0001이라 늦은 성공에는 성립하지 않음. 늦은 성공까지 성립하는 γ는 약 0.997 이상(7-3 (e)).",
    ),
    (
        "2. 패널티는 작게",
        ["D", "I"],
        "PPO 제안 1-4절 4번",
        "헛손질·한 손 이탈 −0.05, 놓침은 벌점 대신 종료(I).",
    ),
    (
        "3. 진척이 없으면 작은 패널티",
        ["I"],
        "PPO 제안 2절, 정렬표 35번 행",
        "no_attempt −0.2(I). 진척 없음 벌점은 팀원 4 정의안(퍼텐셜과 같은 진척량, 유지 단계에서 끔), 값 미정. 진척은 지금까지의 최소 손–상자 거리보다 ε 넘게 줄었을 때만 인정(손 흔들기로 T_np 회피 방지, ε 미정).",
    ),
    (
        "4. 정책에 목표값을 준다",
        ["M"],
        "PPO 제안 3절, 36번 행",
        "Φ는 관측된 현재 상태만으로 계산하고 유지 경과 t_end를 관측에 넣음(M).",
    ),
    (
        "5. 너무 어려운 상황으로 시작하지 않는다",
        ["N"],
        "PPO 제안 4절, 37번 행",
        "각본 nominal run 상태에서 시작해 처음 자세로 옮겨 감(N, 보류).",
    ),
    (
        "6. 패널티 합 ≤ 과제 리워드 합 1.3",
        ["I", "M", "O"],
        "PPO 제안 0·7절",
        "성공 +1 + 유도 보상 최대 0.3 = 1.3. 추종 보상은 빼고 결정 O 상한으로 따로 묶음. 권장안: 할인 없는 기준. 지금 값: 사건 벌점만이면 지킴(최대 1.1), 정규화 w = 1e-4로 19 s 넘어짐이면 1.385로 넘음. 값 미정.",
    ),
    (
        "7. 가만히 있기가 가장 나쁨 (성공 > 시도 후 실패 > 넘어짐 > 가만히)",
        ["I"],
        "PPO 제안 0·7절",
        "지금 값은 위반: no_attempt −0.2가 19 s에 한 번이라 할인 값이 −0.00001 ~ −0.03으로 넘어짐보다 덜 나쁨. 'T_np초 진척 없음 → 종료, −c_idle' 안과 예시 조합은 7-2절. 값 미정.",
    ),
]

FOLLOW_UPS = [
    (
        "결정 N의 '보류' 문장이 낡음",
        "각속도 배율 확인은 끝났다(deploy 프로필로 결정). nominal run을 deploy 설정으로 다시 만들면 된다.",
    ),
    (
        "GR00T 정책 관측 이력·직전 행동 저장 여부",
        "저장해야 한다. 시뮬 제어기는 관측 6프레임 이력을 정책 입력으로 쓰고, 직전 행동을 관측에 넣는다.",
    ),
    (
        "작은 문구 수정",
        "상자 '넘어뜨림' 이름 구분, '정상 72개' 줄에 이전 기준 표시, R4·R7 '손가락 접촉 모델 없음' 문구.",
    ),
    (
        "쓰레기 과제 넘어짐 값",
        "골반 최소 높이 0.30 m(실측 재생 0b 규칙)와 무릎 접촉 처리를 결정 J의 값으로 정한다.",
    ),
]

AGENDA = [
    "γ 확정(후보 0.995): 3초 유지 성공의 할인 값(0.99에서 0.22, 0.995에서 0.47, 0.998에서 0.74)을 함께 본다.",
    "추종 보상 결합 방식(G6): 가중치 상한, 성공 시 남은 추종 보정, 쥐기·들기·유지 단계에서 추종 끄기 중 무엇을 효과 실험할지.",
    "진척 없음 벌점의 T_np·ε·c: 누적이 헛손질 −0.05를 크게 넘지 않고 성공 +1보다 작게.",
    "no_attempt(−0.2)를 진척 없음 벌점에 통합할지.",
    "쓰레기 과제 넘어짐 기준: 골반 높이 값과 무릎 접촉 처리.",
    "S3 하체 추종 이탈을 감지기·조기 종료 후보로 패널티 규정에 올릴지(시뮬 E1: 선행 중앙값 0.63 s, 쌍둥이 오경보 0.017, 실측 근거 없음).",
    "넘어짐 벌점·가만히 있기 종료 벌점 값 재조정(원칙 7: 지금 값으로는 가만히 있기가 넘어짐보다 덜 나쁨, PPO 제안 7절 예시 A·B).",
    "손잡이 트랙 config v3(손잡이를 받침대에 고정했다가 손 닫힘 순간 풀기, 바닥 추가)를 언제 진행할지.",
]


def _rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def owner_ko(text):
    """Team member names never reach the page: 'team-member-2-<name>' becomes '팀원 2'."""
    return (
        "팀원 2"
        if any(o in text for o in OWNER_RE)
        else "팀원 4"
        if "team member 4" in text
        else "?"
    )


def magnitude_figure(events, shaping_sum, reg_cum):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from g1_failure.graph import readable_figures as rf

    rf.base._font()
    plt.rcParams["axes.unicode_minus"] = False  # the Korean font has no U+2212
    items = [
        ("성공 (+1, 종료)", events["success"]),
        ("유도 보상 할인 합 상한 (퍼텐셜, 합 ≤ 0.3)", shaping_sum),
        ("유도 보상 할인 합 하한", -shaping_sum),
        ("정규화 벌점 누적 (정규화 3항, 가중치 1e-4)", reg_cum),
        ("헛손질 (사건 한 번)", events["miss_grasp"]),
        ("한 손 이탈 (사건 한 번)", events["one_hand"]),
        ("no_attempt (제한 시간에 한 번, 종료)", events["no_attempt"]),
        ("놓침 (0, 종료: 성공 기회를 잃는 것이 비용)", events["drop"]),
        ("넘어짐 (-1, 종료)", events["fall"]),
        ("제한 시간 19 s (잘림: 보상 없음, 가치로 이어 받음)", 0.0),
    ]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    y = list(range(len(items)))[::-1]
    for yi, (_, v) in zip(y, items, strict=True):
        ax.barh(yi, v, color=BLUE if v > 0 else ORANGE if v < 0 else GRAY, height=0.55)
        ax.text(
            v + (0.03 if v >= 0 else -0.03),
            yi,
            f"{v:+.3g}",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=10,
            color="#333333",
        )
    ax.set_yticks(y, [n for n, _ in items], fontsize=10)
    ax.axvline(0, color="#555555", lw=1)
    ax.set_xlim(-1.35, 1.35)
    ax.set_xlabel("에피소드 한 번의 크기 (성공 +1 기준)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(
        1.0,
        -0.17,
        "추종 보상(가중치 1, 매 스텝)의 할인 합은 100-425로 이 축 밖이다 → 결정 O",
        transform=ax.transAxes,
        ha="right",
        fontsize=9.5,
        color="#555555",
    )
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _table(rows, cols):
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = "".join(
        "<tr>" + "".join(f"<td>{rb.inline(str(r.get(c, '')))}</td>" for c in cols) + "</tr>"
        for r in rows
    )
    return f"<table><tr>{head}</tr>{body}</table>"


def _src(text):
    return f"<p class='small'>출처: {html.escape(text)}</p>"


def build(args):
    checks, inputs = [], []

    def use(path):
        inputs.append({"path": str(path), "sha256": fr.sha256(path)})
        return Path(path)

    crit = json.loads(use(args.criteria_json).read_text(encoding="utf-8"))
    use(args.criteria_md)
    pr = json.loads(use(args.pr_state).read_text(encoding="utf-8"))
    ppo = use(PPO_DOC).read_text(encoding="utf-8")
    align = use(ALIGN_DOC).read_text(encoding="utf-8")
    pen = use(args.penalty_doc).read_text(encoding="utf-8")
    use(args.stage1_main / "summary.json")
    mrec = json.loads(use(args.stage1_main / "run.json").read_text(encoding="utf-8"))
    metrics = _rows(use(args.stage1_main / "metrics.csv"))
    tests = _rows(use(args.stage1_main / "tests.csv"))

    merge = pr["mergeCommit"]["oid"] if pr.get("mergeCommit") else None
    checks.append(
        (
            "PR #11 state read from GitHub output (not assumed)",
            pr["number"] == 11 and pr["state"] in ("MERGED", "OPEN", "CLOSED"),
            f"{pr['state']} {merge}",
        )
    )
    dec = {d["id"]: d for d in crit["decisions"]}
    used = {i for _, _, _, ids in GLANCE for i in ids} | {
        i for _, ids, _, _ in PRINCIPLES for i in ids
    }
    checks.append(
        (
            "every cited decision exists in the merged criteria",
            used <= set(dec),
            f"missing {sorted(used - set(dec))}",
        )
    )
    ev = {k: float(v["reward"]) for k, v in crit["tasks"]["box_squeeze_lift"]["events"].items()}
    checks.append(
        (
            "event rewards match the page text",
            ev["success"] == 1
            and ev["fall"] == -1
            and ev["drop"] == 0
            and ev["miss_grasp"] == ev["one_hand"] == -0.05
            and ev["no_attempt"] == -0.2,
            json.dumps(ev),
        )
    )
    checks.append(
        (
            "decision M states the 0.3 shaping sum and gamma candidate 0.995",
            "0.3" in dec["M"]["decision"] and "0.995" in dec["M"]["decision"],
            dec["M"]["decision"][:60],
        )
    )
    checks.append(
        (
            "stage-1 main run PASS with config e337e264",
            mrec["results"]["status"] == "PASS" and mrec["config"]["sha256"].startswith("e337e264"),
            mrec["run_id"],
        )
    )

    sec = rb.md_sections(ppo)
    from g1_failure.graph import reward_outcomes as ro

    p7 = [ro.principle7(g) for g in ro.GAMMAS]
    w_cap = ro.reg_weight_cap()["fall at 19 s (both events)"]
    checks.append(
        (
            "gamma threshold 0.9968 and example caps 2.5e-4 / 1.4e-4 on the page match reward_outcomes",
            round(ro.gamma_for_gap(0.05), 4) == 0.9968
            and [
                f"{min(ro.reg_weight_cap(cf, ci, ro.FPS * tn).values()):.1e}"
                for _g, tn, cf, ci in ro.EXAMPLES.values()
            ]
            == ["2.5e-04", "1.4e-04"],
            f"{ro.gamma_for_gap(0.05):.5f}",
        )
    )
    checks.append(
        (
            "principles 6-7 page text matches reward_outcomes (idle not worst; w 1e-4 breaks 1.3 at a 19 s fall)",
            any(k.startswith("7. 원칙 6·7") for k in sec)
            and all(not q["idle_below_every_fall"] for q in p7)
            and w_cap < 1e-4
            and abs(1.1 + 3e-4 * 950 - 1.385) < 1e-9,
            f"w cap {w_cap:.2e}; idle max {[round(q['idle_max'], 5) for q in p7]}",
        )
    )
    size_rows = rb.md_tables(sec["1. 크기 비교 (G8)"])
    cum, disc = size_rows[0], size_rows[1]
    reg = next(r for r in cum if r["항"].startswith("정규화 벌점"))
    reg_cum = -0.285
    checks.append(
        (
            "regularization cumulative -0.285 at weight 1e-4 is in the PPO table",
            "−0.285" in reg["누적 최소 (할인 없음)"],
            reg["누적 최소 (할인 없음)"],
        )
    )
    fig = magnitude_figure(ev, 0.3, reg_cum)

    asec = rb.md_sections(align)
    conflicts = rb.md_tables(asec["6. 충돌 목록"])[0]
    extra = {
        "3": "기준점은 정상 64 값으로 바뀌었으나 f3bf759의 '정상 72개 중 29개' 줄에는 이전 기준 표시가 없다(후속 3번)",
    }
    # rows resolved since the alignment document was written (state, note)
    resolved_now = {
        "13": "해결: 결정 M으로 유도 보상 합이 0.3이 되어 사건 벌점 −0.05 ≤ 유도 보상 합 0.3이 성립한다. 넘어짐은 벌점 크기 비교 대신 종료(−1)로 처리한다(f3bf759)",
    }
    crow = []
    for r in conflicts:
        done = r["남은 일"].strip() == "없음" or r["#"] in resolved_now
        crow.append(
            {
                "#": r["#"],
                "내용": re.match(r"\*\*(.+?)\*\*", r["내용"]).group(1),
                "PR #11 반영": r["PR #11 반영"],
                "상태": "해결" if done else "남음",
                "남은 일": resolved_now[r["#"]]
                if r["#"] in resolved_now
                else r["남은 일"] + (f" ※ {extra[r['#']]}" if r["#"] in extra else ""),
            }
        )
    n_done = sum(r["상태"] == "해결" for r in crow)

    penalty_tables = [
        t
        for t in rb.md_tables(pen)
        if t and "R1 물체 미끄러짐" in json.dumps(t, ensure_ascii=False)
    ]
    det = penalty_tables[0]
    det_cols = list(det[0])
    checks.append(("penalty rules v1 detector table has R1-R8", len(det) == 8, f"{len(det)} rows"))

    met = {(r["signal"], r["mod"]): r for r in metrics}
    s1e1 = met[("S1_R5_tilt", "E1_push")]
    e1_tests = [t for t in tests if t["mods"] == "E1_push"]
    e1v = {t["signal"]: t["verdict"] for t in e1_tests}
    checks.append(
        (
            "stage-1 E1 verdicts and S3/S4 numbers match the page text",
            all(v == "signal warns before the fall" for v in e1v.values())
            and len(e1v) == 4
            and abs(float(met[("S3_tracking_departure", "E1_push")]["lead_median_s"]) - 0.63)
            < 0.005
            and abs(float(met[("S3_tracking_departure", "E1_push")]["false_alarm_share"]) - 0.017)
            < 0.0005
            and abs(float(met[("S4_D", "E1_push")]["detection_share"]) - 0.45) < 0.005,
            json.dumps(e1v),
        )
    )

    def signal_rows():
        read = {
            "S1_R5_tilt": (
                "S1 몸통 기울기 (규정 R5)",
                "넘어짐 정의와 겹친다(같은 사건의 앞부분). 검출률보다 선행 시간이 핵심",
                "규정 v1대로 종료 조건 후보. 패널티 항 아님",
            ),
            "S2_pelvis_drop": (
                "S2 골반 높이 내려감",
                "넘어짐 정의(골반 0.30 m)와 겹친다. 선행 시간이 핵심",
                "S1과 같은 감시용. 따로 올리지 않음",
            ),
            "S3_tracking_departure": (
                "S3 하체 추종 이탈",
                "넘어짐 정의와 독립인 신호(정책 목표와 실제 관절의 차이)",
                "감지기·조기 종료 후보(안건 ⑦)",
            ),
            "S4_D": (
                "S4 협응 이탈 D",
                "검출률 절반 정도. A07 2단계에서도 실패와 정상 차이 확인 안 됨",
                "스타일 보상 후보로만(A07 결론과 같음)",
            ),
        }
        out = []
        for sig, (name, how, use_) in read.items():
            r = met[(sig, "E1_push")]
            out.append(
                {
                    "신호": name,
                    "검출률": f"{float(r['detection_share']):.2f}",
                    "선행 시간 중앙값": f"{float(r['lead_median_s']):.2f} s",
                    "쌍둥이 오경보율": f"{float(r['false_alarm_share']):.3f}",
                    "판정 (config 문장)": e1v[sig],
                    "읽는 법": how,
                    "쓰임 후보": use_,
                }
            )
        return out

    def glance_rows():
        out = []
        for item, state, owner, ids in GLANCE:
            basis = ", ".join(f"결정 {i}" for i in ids) or "PPO 제안·실측 재생 1단계"
            out.append({"항목": item, "상태": state, "담당": owner, "근거": basis})
        return out

    owners = sorted({owner_ko(d["by"]) for d in crit["decisions"]})
    now = datetime.now(UTC)
    p = [
        "<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><title>리워드·패널티 진행 현황</title>",
        f"<style>{rb.CSS}</style></head><body>",
        f"<h1>리워드·패널티 진행 현황</h1><p class='small'>{now:%Y-%m-%d} 기준. 팀원 이름은 '팀원 1·2·4'로 적는다. 값은 정해진 것만 '정함'으로 적고, 나머지는 보류·후보로 둔다.</p>",
        "<div class='box'><b>PR #11 실제 상태(GitHub에서 확인):</b> "
        f"{html.escape(pr['state'])}, 머지 시각 {html.escape(pr.get('mergedAt') or '—')}, 머지 커밋 <code>{html.escape((merge or '—')[:7])}</code>, 머지된 head <code>{html.escape(pr['headRefOid'][:7])}</code>. "
        f"리워드 기준은 {html.escape(crit['version'])}({html.escape(crit['status'])}), 결정 A–{html.escape(crit['decisions'][-1]['id'])} {len(crit['decisions'])}개다. 결정 기록자: {', '.join(owners)}.</div>",
        "<h2>① 한눈에 보기</h2>",
        "<p><b>'정함'은 리워드 기준 초안 draft4에서 합의한 시작값이며 효과 실험 전이다.</b></p>",
        _table(glance_rows(), ["항목", "상태", "담당", "근거"]),
        _src(
            f"g1-success-analysis reports/reward_criteria.draft.json @ {(merge or '')[:7]} (PR #11 머지본), docs/penalty/PPO_REWARD_DESIGN_PROPOSAL.md @ {PPO_COMMIT}"
        ),
        "<h2>② 지금 보상 구조</h2>",
        "<p>막대는 에피소드 한 번에 각 항이 줄 수 있는 크기다. 성공 +1이 기준이다. "
        "유도 보상은 퍼텐셜 차이라서 할인 합이 −0.3~+0.3 안에 묶인다. "
        "정규화 벌점은 각 항을 [0, 1]로 정규화한 뒤 작은 가중치를 곱한다. "
        "제한 시간 도달은 종료가 아니라 '잘림'이다. 보상은 없고, 그 뒤 가치는 가치 함수로 이어 받는다.</p>",
        f"<img src='data:image/png;base64,{base64.b64encode(fig).decode('ascii')}' alt='보상 항 크기'>",
        _src(
            f"사건 값: reward_criteria.draft.json tasks.box_squeeze_lift.events @ {(merge or '')[:7]}; 유도 보상: 결정 M; 정규화 누적: PPO 제안 1-2절 @ {PPO_COMMIT}"
        ),
        "<h2>③ 원칙 7개와 반영 위치</h2>",
        _table(
            [
                {
                    "원칙": a,
                    "반영된 결정": ", ".join(f"결정 {i}" for i in ids),
                    "PPO 제안 문서": doc,
                    "내용": what,
                }
                for a, ids, doc, what in PRINCIPLES
            ],
            ["원칙", "반영된 결정", "PPO 제안 문서", "내용"],
        ),
        _src(
            f"reward_criteria @ {(merge or '')[:7]}, PPO_REWARD_DESIGN_PROPOSAL.md @ {PPO_COMMIT}"
        ),
        "<h2>④ 크기 비교와 할인 계수</h2>",
        "<h3>항별 에피소드 누적 (50 Hz, 19 s = 950스텝)</h3>",
        _table(cum, list(cum[0])),
        "<h3>성공 보상의 할인 계수 (γ^스텝)</h3>",
        _table(disc, list(disc[0])),
        "<div class='warn'><b>추종 보상이 성공을 묻는 문제.</b> 추종 보상을 가중치 1로 매 스텝 주면 할인 합이 100–425다. 10초 뒤 성공 +1은 0.0066–0.37로만 보인다. "
        "성공하면 종료되므로 남은 추종 보상도 잃는다. 그래서 정책이 성공을 미룰 수 있다. "
        "손익분기 가중치는 스텝당 약 0.003–0.012이고(γ와 성공 시점에 따라 다름), 결정 O는 γ 0.995에서 약 0.005보다 충분히 작게 두라고 적었다.</div>",
        _src(f"PPO_REWARD_DESIGN_PROPOSAL.md 1-2·1-3·1-4절 @ {PPO_COMMIT}; 결정 O"),
        "<h2>⑤ 정렬표 충돌 목록의 현재 상태</h2>",
        f"<p>{len(crow)}건 중 해결 {n_done}, 남음 {len(crow) - n_done}. 정렬표 6절의 '남은 일'이 '없음'이면 해결로 셌다. 13번은 정렬표 작성 뒤 결정 M으로 해결되어 이 페이지에서 해결로 바꿨다.</p>",
        _table(crow, ["#", "내용", "PR #11 반영", "상태", "남은 일"]),
        _src(
            f"docs/penalty/REWARD_PENALTY_ALIGNMENT.md 6절 @ {PPO_COMMIT}; PR #11 head f3bf759 확인"
        ),
        "<h3>PR #11 머지 뒤 후속 4건</h3><ol>"
        + "".join(f"<li><b>{html.escape(a)}.</b> {html.escape(b)}</li>" for a, b in FOLLOW_UPS)
        + "</ol>",
        "<h3>첫 과제 시작 상태 (결정 N)</h3>",
        "<p><b>결정 N(한국어 옮김):</b> 시작 상태로 커리큘럼을 짠다. 각본 nominal run의 상태(쥐기 전, 다가간 뒤, 안정 자세)에서 리셋하고, 성공률이 오르면 안정 자세 시작 쪽으로 옮겨 간다. 평가는 항상 안정 자세에서 시작한다. "
        "2026-12-30 팀원 4의 검토(9164ac3)로 고친 내용: 시뮬 상태 전체를 저장하고, 리셋 뒤 잠깐 안정시키며, 시드 여러 개 또는 작은 노이즈를 쓴다. 팀장의 각속도 명령 배율 확인 전까지는 확정이 아니다(run을 다시 만들 수 있음).</p>"
        "<p>각속도 명령 배율 확인은 끝났다. 시뮬 제어기의 새 run은 배포용 deploy 설정(각속도 배율 0.5, 무릎 kp 200)을 쓴다. 그래서 각본 nominal run을 deploy 설정으로 다시 만든 뒤 시작 상태로 쓴다. 이 재생성은 아직 하지 않았다.</p>",
        _src(
            f"결정 N 원문(영어): reward_criteria.draft.json decisions[N] @ {(merge or '')[:7]}; 제어기 프로필 결정: 브랜치 plan/sim-generation-v2 28d3418"
        ),
        "<h2>⑥ 패널티 규정 v1 감지기와 실측 재생 1단계</h2>",
        _table(det, det_cols),
        _src(
            f"docs/penalty/PENALTY_RULES_V1_DRAFT.md @ {PENALTY_COMMIT} (브랜치 docs/penalty-rules-v1)"
        ),
        "<p><b>아래 신호는 보상 항이 아니다. 감지기·종료 조건 후보로만 본다.</b> 숫자는 시뮬에서 밀어서 넘어뜨린 경우(E1, 넘어진 run "
        f"{s1e1['n_fallen']}개)의 결과다. 검출 = 넘어지기 0.2 s 이상 전 경보, 오경보 = 수정 없는 쌍둥이 run에서 울린 경보다.</p>",
        _table(
            signal_rows(),
            [
                "신호",
                "검출률",
                "선행 시간 중앙값",
                "쌍둥이 오경보율",
                "판정 (config 문장)",
                "읽는 법",
                "쓰임 후보",
            ],
        ),
        "<ul>"
        "<li><b>R4·R7:</b> 1단계 아예 안 됨 트랙이 손잡이 배치 문제로 멈춰 시뮬 검출률이 없다. 규정 v1의 '채택 후보, 손가락 모델 도입 뒤' 상태 그대로다.</li>"
        f"<li>자세한 결과: 결과 요약 {html.escape(args.summary_run)}의 '실측 재생 1단계' 절과 A07-6.</li></ul>",
        _src(f"run {mrec['run_id']} (config e337e264…, 코드 {mrec['git_commit_sha'][:7]})"),
        "<h2>⑦ 다음에 정할 것 (회의 안건)</h2><ol class='decide'>"
        + "".join(f"<li>{html.escape(a)}</li>" for a in AGENDA)
        + "</ol>",
        "</body></html>",
    ]
    text = "\n".join(p)
    names = {
        m.group(1)
        for d in crit["decisions"]
        if (m := re.search(r"team-member-\d-([A-Za-z]+)", d["by"]))
    }
    if any(n.lower() in text.lower() for n in names):
        raise ValueError("a team member name reached the page")
    found = rb.leaks(text)
    checks.append(
        ("page holds no local path, clip id, e-mail or member name", not found, found or "none")
    )
    return (
        text,
        fig,
        checks,
        inputs,
        {"pr11": pr, "conflicts_done": n_done, "conflicts_total": len(crow)},
    )


def main(argv=None):
    ap = argparse.ArgumentParser()
    for a in ("--criteria-json", "--criteria-md", "--pr-state", "--penalty-doc", "--stage1-main"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--summary-run", required=True)
    ap.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    args = ap.parse_args(argv)
    text, fig, checks, inputs, facts = build(args)
    now = datetime.now(UTC)
    out = (
        args.outputs.expanduser()
        / "A07"
        / f"{now:%Y%m%dT%H%M%SZ}-reward-penalty-status-{uuid4().hex[:8]}"
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "REWARD_PENALTY_STATUS.html").write_text(text, encoding="utf-8")
    (out / "fig_reward_magnitudes.png").write_bytes(fig)
    manifest = {
        "created": now.isoformat(),
        "git_commit": fr.git("rev-parse", "HEAD"),
        "git_dirty": bool(fr.git("status", "--porcelain", "--", "src", "docs")),
        "new_statistics": "none (tables parsed from documents, numbers read from run files)",
        "inputs": inputs,
        "outputs": [
            {"path": q.name, "sha256": fr.sha256(q)} for q in sorted(out.iterdir()) if q.is_file()
        ],
        "facts": facts,
        "checks": [{"name": n, "ok": bool(ok), "evidence": str(e)} for n, ok, e in checks],
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(out)
    for c in manifest["checks"]:
        print("PASS" if c["ok"] else "FAIL", c["name"], "|", c["evidence"])
    return 0 if all(c["ok"] for c in manifest["checks"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
