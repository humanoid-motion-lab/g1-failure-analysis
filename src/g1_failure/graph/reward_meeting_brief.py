# ruff: noqa: E501
"""Meeting brief (one standalone HTML page) for aligning the reward and penalty criteria.

Builds the page from finished files only, no new statistics: the alignment table
docs/penalty/REWARD_PENALTY_ALIGNMENT.md (its tables are parsed, so the page and the document
cannot drift apart), the A07 stage-2 run folder (comparisons, joint reading, summary, windows)
and, when given, team member 2's success-data joint-relation page (its velocity group
correlations are lined up with the A07 stage-1 group graph). The stage-2 figure is redrawn from
the run's windows.csv (the run's own figure has overlapping labels). Writes
<outputs>/A07/<time>-reward-penalty-meeting-brief-<id>/ with the HTML, the figure and
manifest.json (input SHA-256, git commit, checks).

Usage: python -m g1_failure.graph.reward_meeting_brief --stage1-run <dir> --stage2-run <dir>
       [--team2-report <html>] [--outputs <root>]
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

import numpy as np

from g1_failure.graph import failure_relations as fr

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "docs/penalty/REWARD_PENALTY_ALIGNMENT.md"
STAGE2_CONFIG_SHA = "ea149a1377df4962e3867d83635c20a97b99a78955226fa09187325fd0ca4e28"
PHASES = [
    ("walk", "다가가기"),
    ("pick", "집기"),
    ("turn", "돌기"),
    ("carry", "운반"),
    ("put", "투입"),
]
LEAKS = ("/home/", "file:", "/tmp/", "~/", ".local/share", "@gmail")
CLIP_ID = re.compile(r"clip[_-]?[0-9a-f]{2,}", re.I)  # judge clip ids; the word "clip" is allowed


# ---- pure functions --------------------------------------------------------------------------
def md_sections(text):
    """{heading: body} for the '## ' sections of a markdown document."""
    out, head, buf = {}, None, []
    for line in text.splitlines():
        if line.startswith("## "):
            if head is not None:
                out[head] = "\n".join(buf)
            head, buf = line[3:].strip(), []
        elif head is not None:
            buf.append(line)
    if head is not None:
        out[head] = "\n".join(buf)
    return out


def _cells(line):
    body = line.strip()[1:-1]
    parts, cur, esc = [], "", False
    for ch in body:
        if ch == "\\" and not esc:
            esc = True
            cur += ch
            continue
        if ch == "|" and not esc:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
        esc = False
    parts.append(cur.strip())
    return [p.replace("\\|", "|") for p in parts]


def md_tables(body):
    """Markdown tables of a section body as lists of {header: cell} rows."""
    tables, lines = [], body.splitlines()
    i = 0
    while i < len(lines):
        if (
            lines[i].startswith("|")
            and i + 1 < len(lines)
            and re.match(r"^\|[-| :]+\|$", lines[i + 1])
        ):
            head = _cells(lines[i])
            rows = []
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(dict(zip(head, _cells(lines[i]), strict=False)))
                i += 1
            tables.append(rows)
        else:
            i += 1
    return tables


def inline(text):
    """HTML of one markdown cell: escape, then **bold** and `code`."""
    t = html.escape(text, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", t)


def leaks(text):
    """Forbidden substrings found in the page text, image payloads left out."""
    plain = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "data:", text)
    return [s for s in LEAKS if s in plain] + sorted(set(CLIP_ID.findall(plain)))


def matrix_agreement(a, b):
    """Pearson, sign agreement and top-10 overlap of two symmetric matrices (upper triangle)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    iu = np.triu_indices(len(a), 1)
    x, y = a[iu], b[iu]
    m = np.isfinite(x) & np.isfinite(y)
    top = (set(np.argsort(-np.abs(np.nan_to_num(v)))[:10]) for v in (x, y))
    return {
        "pearson": float(np.corrcoef(x[m], y[m])[0, 1]),
        "sign_agreement": float(np.mean(np.sign(x[m]) == np.sign(y[m]))),
        "top10_overlap": len(set.intersection(*top)),
        "n_pairs": int(m.sum()),
    }


# ---- build -----------------------------------------------------------------------------------
def _rows(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _team2(report, stage1_run):
    text = Path(report).read_text(encoding="utf-8")
    script = max(re.findall(r"<script[^>]*>(.*?)</script>", text, flags=re.S), key=len)
    data = json.loads(re.match(r"\s*const D = (\{.*?\});\n", script, flags=re.S).group(1))
    saved = np.load(Path(stage1_run) / "group_r.npz")
    s1 = json.loads((Path(stage1_run) / "summary.json").read_text(encoding="utf-8"))
    same_eps = sorted(data["cohort"]) == sorted(s1["cohort"]["half1"] + s1["cohort"]["half2"])
    same_joints = list(saved["joints"]) == data["joints"]
    rows = {
        p: matrix_agreement(data["phases"][p]["velocity"]["group_r"], saved[p]) for p, _ in PHASES
    }
    return {"same_episodes": same_eps, "same_joints": same_joints, "phases": rows}


def _figure(windows, threshold):
    from g1_failure.graph import failure_relation_figures as base

    plt = base.plt
    base._font()
    fig, ax = plt.subplots(figsize=(11, 6))
    groups = [
        ("정상 64 전체", lambda r: r["side"] == "normal", "#7f8c8d"),
        (
            "정상(시각 맞춤)",
            lambda r: r["side"] == "normal" and r["in_primary"] == "True",
            "#2c7fb8",
        ),
        (
            "유도 실패 첫 시도",
            lambda r: r["side"] == "failure" and r["in_primary"] == "True",
            "#c0392b",
        ),
        ("첫 재파지", lambda r: r["side"] == "regrasp", "#e67e22"),
    ]
    rng = np.random.default_rng(0)
    top = 0.0
    for n, (_label, keep, color) in enumerate(groups):
        v = [float(r["D"]) for r in windows if keep(r) and r["D"]]
        ax.boxplot([v], positions=[n], widths=0.5, showfliers=False)
        ax.scatter(n + rng.uniform(-0.16, 0.16, len(v)), v, s=24, color=color, alpha=0.8, zorder=3)
        top = max(top, max(v))
        ax.text(n, 0.12, f"{len(v)}개 창", ha="center", fontsize=12, color="#333333")
    ax.axhline(threshold, color="black", ls="--", lw=1)
    ax.text(-0.45, threshold + 0.012, f"정상 95% 값 {threshold:.2f}", fontsize=12, ha="left")
    ax.set_ylim(0.08, top + 0.08)
    ax.set_xlim(-0.6, 3.6)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=13)
    ax.set_ylabel("협응 이탈 D (클수록 정상과 다름)", fontsize=13)
    ax.tick_params(axis="y", labelsize=11)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, facecolor="white")
    plt.close(fig)
    return buf.getvalue()


CSS = """
body{font-family:'NanumGothic','Noto Sans KR',sans-serif;max-width:1180px;margin:2em auto;padding:0 1.2em;color:#222;line-height:1.6}
h1{font-size:1.7em;margin-bottom:.2em}h2{margin-top:2em;border-bottom:2px solid #ddd;padding-bottom:.2em}
.tag{display:inline-block;background:#fff3cd;border:1px solid #e0c36c;border-radius:4px;padding:0 .5em;font-size:.9em}
.box{background:#f4f8fb;border-left:5px solid #2c7fb8;padding:.7em 1em;margin:1em 0}
.warn{background:#fdf2f2;border-left:5px solid #c0392b;padding:.7em 1em;margin:1em 0}
table{border-collapse:collapse;width:100%;margin:.8em 0;font-size:.92em}
th,td{border:1px solid #ccc;padding:.35em .5em;vertical-align:top;text-align:left}th{background:#f0f0f0}
tr.open td{background:#fffbea}code{background:#f3f3f3;padding:0 .2em;border-radius:3px;font-size:.92em}
.cards{display:flex;gap:.8em;flex-wrap:wrap}.card{flex:1 1 150px;border:1px solid #ddd;border-radius:6px;padding:.6em .8em}
.card b{font-size:1.6em;display:block}.small{font-size:.88em;color:#555}img{max-width:100%}
details{margin:.6em 0}summary{cursor:pointer;font-weight:bold}
ol.decide li{margin-bottom:.5em}
"""


def page(doc_text, s2, team2, fig_png, sources):
    sec = md_sections(doc_text)
    principle = [ln[3:] for ln in sec["0. 원칙"].splitlines() if re.match(r"^\d\. ", ln)]
    counts = md_tables(sec["3. 분류별 항 수"])[0]
    table = md_tables(sec["4. 정렬표"])[0]
    gaps = md_tables(sec["5. 빈 곳 (제안)"])[0]
    conflicts = md_tables(sec["6. 충돌 목록"])[0]
    pr11 = md_tables(sec["7. 이슈 초안 12개 항목과 PR #11"])[0]
    agree = [
        ln[2:].strip()
        for ln in sec["1. 최종 기준을 정하는 방식 (제안)"].splitlines()
        if ln.startswith("- ")
    ]
    open_conf = [c for c in conflicts if c["남은 일"] not in ("없음", "")]
    status = {}
    for r in table:
        key = r["상태"].split("(")[0].split(",")[0].strip()
        status[key] = status.get(key, 0) + 1

    def tbl(rows, cols, mark=None):
        head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
        body = "".join(
            f"<tr class='{'open' if mark and mark(r) else ''}'>"
            + "".join(f"<td>{inline(r.get(c, ''))}</td>" for c in cols)
            + "</tr>"
            for r in rows
        )
        return f"<table><tr>{head}</tr>{body}</table>"

    d = s2["d_row"]
    out = [
        "<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'>",
        "<title>보상·패널티 기준 맞추기 회의자료</title>",
        f"<style>{CSS}</style></head><body>",
        "<h1>보상·패널티 기준 맞추기 회의자료</h1>",
        f"<p><span class='tag'>합의 전 초안</span> <span class='tag'>탐색 결과</span> 작성 팀원 4 · {sources['date']}</p>",
        "<div class='box'><b>이 회의에서 정할 것</b><ol class='decide'>"
        "<li><b>최종 기준을 한 파일로:</b> 팀원 2의 <code>reward_criteria</code>를 최종 기준으로 두고, 정렬표와 패널티 규정은 근거 문서로 둘지.</li>"
        f"<li><b>남은 충돌 {len(open_conf)}건</b>을 어떻게 정리할지(아래 3절, 노란 줄).</li>"
        "<li><b>빈 곳 중 첫 과제에 넣을 항목:</b> 과제 유도 보상, 정규화 패널티, 추종 보상과 사건 벌점의 결합 방식(4절).</li>"
        "<li><b>협응 점수 D의 자리:</b> A07 2단계 결과 규칙상 스타일 보상으로만 둔다(5절). 이 결론에 동의하는지.</li>"
        "</ol></div>",
        "<h2>1. 원칙</h2><ol>" + "".join(f"<li>{inline(p)}</li>" for p in principle) + "</ol>",
        f"<h2>2. 지금 있는 항 ({len(table)}개)</h2>",
        "<div class='cards'>"
        + "".join(
            f"<div class='card'><b>{html.escape(c['항 수'])}</b>{html.escape(c['분류'])}</div>"
            for c in counts
            if c["분류"] != "합계"
        )
        + "</div>",
        "<p>상태별: "
        + ", ".join(f"{html.escape(k)} {v}" for k, v in sorted(status.items(), key=lambda x: -x[1]))
        + "</p>",
        "<p class='small'>출처: 팀원 2 리워드 기준(병합본과 열린 PR #11), 패널티 규정 v1 초안, A07 계획·결과, 팀원 1 추종 PoC(열린 PR). 근거 수준과 상태의 뜻은 정렬표 문서 2절에 있다.</p>",
        f"<details><summary>정렬표 전체 열기 ({len(table)}행)</summary>"
        + tbl(
            table,
            [
                "#",
                "항 이름",
                "분류",
                "신호와 계산식",
                "시작 가중치·기준값",
                "시뮬 계산",
                "실로봇 관측",
                "근거",
                "상태",
                "쓰기 전에 필요한 검증",
            ],
        )
        + "</details>",
        f"<h2>3. 충돌 ({len(conflicts)}건, 남은 것 {len(open_conf)}건)</h2>",
        "<p>노란 줄이 아직 남은 충돌이다. 나머지는 팀원 2의 PR #11(열림)에서 이미 반영됐다.</p>",
        tbl(
            conflicts,
            ["#", "내용", "PR #11 반영", "남은 일"],
            mark=lambda r: r["남은 일"] not in ("없음", ""),
        ),
        "<h2>4. 빈 곳 (제안)</h2>",
        "<div class='warn'>근거 문서가 없는 일반 설계 제안이다. 가중치는 정하지 않았고 모두 <b>효과 실험에서 결정</b>한다.</div>",
        tbl(gaps, ["#", "빈 곳", "지금 상태", "제안"]),
        "<h2>5. A07 결과: 협응 점수 D를 어디에 둘까</h2>",
        "<div class='box'><b>A07은 실제 관절 움직임(속도)의 관계다.</b> A04의 추종 오차(목표 − 실제)와는 다른 신호다.</div>",
        "<ul>"
        "<li>1단계(정상 64): 관절 움직임의 관계는 진짜다(대리 신호에서 삼각형 0개). 삼각형 균형 비율로는 구조를 말할 수 없다.</li>"
        "<li>1b(URDF): 가까운 관절일수록 더 같이 움직인다(운반 제외). 가장 강한 관계는 좌우 대칭 쌍이다.</li>"
        f"<li>2단계(실패 대 정상): 손 닫힘 2초 창, 집기 관련 쌍 {s2['n_pairs']}개. 아래 표와 그림.</li></ul>",
        "<table><tr><th>비교</th><th>창 수</th><th>D 평균</th><th>차이</th><th>Holm p</th><th>판정</th></tr>"
        f"<tr><td>주 비교: 유도 실패 첫 시도 대 시각 맞춘 정상</td><td>{s2['primary']['n_a']} 대 {s2['primary']['n_b']}</td><td>{s2['primary']['mean_a']} 대 {s2['primary']['mean_b']}</td><td>{s2['primary']['diff']:+.4f}</td><td>{s2['primary']['p_holm']:.3f}</td><td>{html.escape(s2['primary']['verdict_ko'])}</td></tr>"
        f"<tr><td>세션 대조: 첫 재파지 대 정상 64</td><td>{s2['session']['n_a']} 대 {s2['session']['n_b']}</td><td>{s2['session']['mean_a']} 대 {s2['session']['mean_b']}</td><td>{s2['session']['diff']:+.4f}</td><td>{s2['session']['p_holm']:.3f}</td><td>{html.escape(s2['session']['verdict_ko'])}</td></tr>"
        f"<tr><td colspan='5'><b>함께 읽기 (미리 정한 규칙)</b></td><td><b>{html.escape(d['joint_reading_ko'])}</b></td></tr></table>",
        f"<img src='data:image/png;base64,{base64.b64encode(fig_png).decode('ascii')}' alt='2단계 협응 이탈 D'>",
        "<p class='small'>실제 관절 속도의 상관이며 추종 오차가 아니다. 모든 창은 100프레임(2초)으로 길이를 맞췄다. 점 하나가 창 하나다. "
        "유도 실패와 정상은 세션이 다르다. 원인은 미확정이다.</p>",
        f"<div class='box'><b>규칙에 따른 결론: D는 {html.escape(s2['decision_ko'])}.</b> "
        f"정상 95% 값({s2['threshold']:.2f})을 넘은 비율은 유도 실패 {s2['share_failure']:.1%}, 시각 맞춘 정상 {s2['share_matched']:.1%}로, 실패 창을 정상과 거의 가르지 못한다. "
        "실패 관련 차이 후보는 쌍 하나(오른 어깨 앞뒤–오른 팔꿈치)뿐이다. 이 쌍은 세션 대조에서도 같은 방향(크기 약 2/3)이라 결론에 쓰지 않는다.</div>",
    ]
    if team2:
        rows = "".join(
            f"<tr><td>{ko}</td><td>{team2['phases'][p]['pearson']:.3f}</td><td>{team2['phases'][p]['sign_agreement']:.0%}</td><td>{team2['phases'][p]['top10_overlap']}/10</td></tr>"
            for p, ko in PHASES
        )
        out.append(
            "<h2>6. 팀원 2 자료와 대조</h2>"
            "<p>팀원 2의 성공 데이터 관절 관계 자료도 정상 64의 몸 29관절 속도를 5단계로 나눠 그룹 상관을 냈다. "
            f"에피소드 목록 {'같음' if team2['same_episodes'] else '다름'}, 관절 순서 {'같음' if team2['same_joints'] else '다름'}. "
            "같은 406쌍을 맞대 보면 두 계산이 거의 같다.</p>"
            "<table><tr><th>단계</th><th>Pearson (406쌍)</th><th>부호 일치</th><th>상위 10쌍 겹침</th></tr>"
            + rows
            + "</table>"
            "<p class='small'>남은 차이는 추세 처리 방식(A07은 1차 추세 제거)과 돌기 짧은 창 제외에서 올 수 있다(추정, 확인 안 함). "
            '팀원 2 자료의 "같은 쌍도 단계에 따라 관계가 뒤집힌다", "강한 쌍은 지연 0초로 동시에 움직인다"는 협응 규칙을 단계별로 두되 인과로 읽지 않아야 한다는 근거다.</p>'
        )
    out += [
        "<h2>7. 합의 방식 (제안)</h2><ul>"
        + "".join(f"<li>{inline(a)}</li>" for a in agree)
        + "</ul>",
        "<details><summary>이슈 초안 12개 항목과 팀원 2 PR #11 반영 현황</summary>"
        + tbl(pr11, ["항목", "내용", "PR #11 (85bf98d)"])
        + "</details>",
        "<h2>출처</h2><ul class='small'>"
        + "".join(f"<li>{html.escape(k)}: {html.escape(v)}</li>" for k, v in sources["list"])
        + "</ul></body></html>",
    ]
    return "\n".join(out), {
        "open_conflicts": len(open_conf),
        "status": status,
        "counts": counts,
        "table_rows": len(table),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-run", type=Path, required=True)
    ap.add_argument("--stage2-run", type=Path, required=True)
    ap.add_argument("--team2-report", type=Path)
    ap.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    args = ap.parse_args(argv)
    checks, inputs = [], []

    def use(path):
        inputs.append({"path": str(path), "sha256": fr.sha256(path)})
        return path

    doc_text = use(DOC).read_text(encoding="utf-8")
    dirty = fr.git("status", "--porcelain", "--", str(DOC.relative_to(ROOT)))
    checks.append(
        ("alignment document is committed (no local change)", not dirty, dirty or "clean")
    )
    rec2 = json.loads(use(args.stage2_run / "run.json").read_text(encoding="utf-8"))
    checks.append(
        (
            "stage-2 run PASS with the pinned stage-2 config",
            rec2["results"]["status"] == "PASS" and rec2["config"]["sha256"] == STAGE2_CONFIG_SHA,
            rec2["run_id"],
        )
    )
    summ = json.loads(use(args.stage2_run / "summary.json").read_text(encoding="utf-8"))
    comp = {
        (r["comparison"], r["metric"]): r for r in _rows(use(args.stage2_run / "comparisons.csv"))
    }
    reading = {r["metric"]: r for r in _rows(use(args.stage2_run / "joint_reading.csv"))}
    windows = _rows(use(args.stage2_run / "windows.csv"))

    def crow(name):
        r = comp[(name, "D")]
        return {
            "n_a": r["n_a"],
            "n_b": r["n_b"],
            "mean_a": r["mean_a"],
            "mean_b": r["mean_b"],
            "diff": float(r["diff"]),
            "p_holm": float(r["p_holm"]),
            "verdict_ko": r["verdict_ko"],
        }

    desc = summ["describe"]
    s2 = {
        "primary": crow("primary"),
        "session": crow("session"),
        "d_row": reading["D"],
        "decision_ko": summ["D_decision_ko"],
        "n_pairs": len(summ["related_pairs"]),
        "threshold": float(desc["D_threshold_q95_normal64"]),
        "share_failure": float(desc["share_failure_above"]),
        "share_matched": float(desc["share_matched_normal_above"]),
    }
    checks.append(
        (
            "D decision on the page equals the run (style reward only)",
            summ["D_decision"] == "STYLE_REWARD_ONLY",
            summ["D_decision"],
        )
    )
    team2 = None
    if args.team2_report:
        use(args.team2_report)
        use(args.stage1_run / "group_r.npz")
        team2 = _team2(args.team2_report, args.stage1_run)
        checks.append(
            (
                "team member 2 page: same 64 episodes and joint order as A07 stage 1",
                team2["same_episodes"] and team2["same_joints"],
                f"episodes {team2['same_episodes']}, joints {team2['same_joints']}",
            )
        )
    fig = _figure(windows, s2["threshold"])
    now = datetime.now(UTC)
    commit = fr.git("rev-parse", "--short", "HEAD")
    sources = {
        "date": f"{now:%Y-%m-%d}",
        "list": [
            ("정렬표", f"docs/penalty/REWARD_PENALTY_ALIGNMENT.md @ {commit}"),
            ("A07 2단계 run", rec2["run_id"]),
            ("A07 1단계 run", args.stage1_run.name),
            ("팀원 2 리워드 기준", "g1-success-analysis ab0ae68 (병합본), PR #11 85bf98d (열림)"),
            ("패널티 규정 v1", "docs/penalty/PENALTY_RULES_V1_DRAFT.md @ 1d25da9 (브랜치)"),
            ("팀원 1 추종 PoC", "human-motion-analysis PR #11 ba1767a (열림)"),
        ]
        + (
            [("팀원 2 관절 관계 자료", f"HTML 사본 SHA-256 {fr.sha256(args.team2_report)[:8]}")]
            if team2
            else []
        ),
    }
    text, facts = page(doc_text, s2, team2, fig, sources)
    total = next(int(c["항 수"]) for c in facts["counts"] if c["분류"] == "합계")
    by_class = {}
    for line in md_tables(md_sections(doc_text)["4. 정렬표"])[0]:
        by_class[line["분류"].split(" (")[0]] = by_class.get(line["분류"].split(" (")[0], 0) + 1
    stated = {c["분류"]: int(c["항 수"]) for c in facts["counts"] if c["분류"] != "합계"}
    checks.append(
        (
            "category counts of section 3 equal the rows of the table",
            stated == by_class and total == facts["table_rows"],
            f"stated {stated}, table {by_class}",
        )
    )
    found = leaks(text)
    checks.append(("page holds no local path, clip id or e-mail", not found, found or "none"))
    out = (
        args.outputs.expanduser()
        / "A07"
        / f"{now:%Y%m%dT%H%M%SZ}-reward-penalty-meeting-brief-{uuid4().hex[:8]}"
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "REWARD_PENALTY_MEETING.html").write_text(text, encoding="utf-8")
    (out / "fig_stage2_D.png").write_bytes(fig)
    manifest = {
        "created": now.isoformat(),
        "git_commit": fr.git("rev-parse", "HEAD"),
        "new_statistics": "none (tables parsed from the alignment document, numbers read from run files; "
        "team member 2 comparison = correlation of two existing group matrices)",
        "inputs": inputs,
        "outputs": [
            {"path": p.name, "sha256": fr.sha256(p)} for p in sorted(out.iterdir()) if p.is_file()
        ],
        "facts": {**facts, "team2": team2, "stage2": {k: v for k, v in s2.items() if k != "d_row"}},
        "checks": [{"name": n, "ok": bool(ok), "evidence": str(e)} for n, ok, e in checks],
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    print(out)
    for n, ok, e in checks:
        print("PASS" if ok else "FAIL", n, "|", e)
    if not all(ok for _, ok, _ in checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
