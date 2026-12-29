"""Easier-to-read redraws of the A04 exploratory figures (visualisation only, no new statistics).

Reads files an earlier run already wrote and draws them again with plain Korean labels, only the
strongest edges, larger text and labels placed outside the drawing:

- joint-relation graphs: every gexf/*.gexf (group graphs, difference graphs, failure-type graphs)
- null-check run: criterion2a_groups.csv, criterion2b_groups.csv, contrasts.csv, summary.json
- window-similarity run: similarity_matrix.npy and windows.csv (classical MDS, as the run did)
- failure-type run: primary.csv (difference table)

Writes PNG (200 dpi) into a new <run>/viz_readable/ folder with manifest.json (input and output
SHA-256, git commit). Existing files are never overwritten. Numbers are copied, not recomputed,
except the MDS coordinates, which repeat the run's deterministic classical MDS.

Usage: python -m g1_failure.graph.readable_figures [--out <folder name>] <run folder> [...]
(default folder name viz_readable; a new name gives a fresh redraw beside earlier ones)
"""

import csv
import hashlib
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from g1_failure.graph import failure_relation_figures as base

plt = base.plt
OUT = "viz_readable"
POS, NEG = "#c0392b", "#2c6fbb"
TOP_EDGES = 25
NOTE = "탐색 결과(공통 프로필 합의 전). 그림은 관측된 패턴이며 원인은 미확정."
WHAT = "추종 오차(목표 자세 - 실제 자세)끼리의 상관이며, 관절 움직임 자체의 상관이 아님"
TOP_NOTE = (
    f"406쌍 중 가장 강한 {TOP_EDGES}쌍만 표시. 패널마다 고른 쌍이 다르므로 "
    "선의 유무를 패널끼리 비교하지 않음"
)

SIDE = {"left": "왼", "right": "오른"}
PART = {
    "hip": "엉덩이",
    "knee": "무릎",
    "ankle": "발목",
    "waist": "허리",
    "shoulder": "어깨",
    "elbow": "팔꿈치",
    "wrist": "손목",
}
AXIS = {"pitch": "앞뒤", "roll": "옆", "yaw": "돌림"}
REGION_KO = {
    "left_leg": "왼다리",
    "right_leg": "오른다리",
    "waist": "허리",
    "left_arm": "왼팔",
    "right_arm": "오른팔",
}
METRIC_KO = {
    "mean_clustering": "끼리끼리 묶임\n(평균 군집)",
    "global_efficiency": "전체 연결 효율",
    "detected_modularity": "덩어리 나뉨 정도\n(모듈성)",
    "n_modules": "덩어리 수",
    "ari_vs_regions": "덩어리와 신체 부위\n일치도",
    "template_distance": "기준 평균과 다른 정도\n(실측 정상, 시뮬 성공)",
    "mean_abs_r": "평균 연동 세기\n(|r|)",
}
GROUP_KO = {
    "failure_first": "실패한 첫 시도",
    "regrasp_first": "다시 잡기",
    "normal": "정상 파지",
    "natural": "자연 실패 후보",
    "failure": "시뮬 실패",
    "success": "시뮬 성공",
}
TYPE_KO = {
    "NO_REACH": "손이 닿지 못함",
    "CONTACT": "닿았지만 놓침·헛잡음",
    "SUCCESS": "성공",
    "LIFT_SLIP": "들다 미끄러짐",
    "DROP": "떨어뜨림",
    "NO_CONTACT": "접촉 없음",
    "ONE_HAND": "한 손만 잡음",
    "FALL": "넘어짐",
    "TOPPLE": "쓰러뜨림",
    "OTHER_FAIL": "기타 실패",
}
GRAPH_KO = {
    "normal": "정상 파지",
    "failure_first": "실패한 첫 시도",
    "regrasp_first": "다시 잡기(첫 재파지)",
    "failure_minus_regrasp": "실패 - 다시 잡기 차이",
    "failure": "시뮬 실패",
    "success": "시뮬 성공",
    "failure_minus_success": "시뮬 실패 - 성공 차이",
}


# ---- helpers ---------------------------------------------------------------------------------
def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def joint_ko(label):
    """left_hip_pitch -> 왼 엉덩이·앞뒤, waist_yaw -> 허리·돌림, left_knee -> 왼 무릎."""
    parts = label.replace("_joint", "").split("_")
    side = SIDE.get(parts[0], "")
    rest = parts[1:] if side else parts
    name = PART.get(rest[0], rest[0]) if rest else label
    axis = AXIS.get(rest[1], rest[1]) if len(rest) > 1 else ""
    text = f"{side} {name}".strip()
    return f"{text}·{axis}" if axis else text


def graph_title(stem):
    """real_normal -> 실측 · 정상 파지; sim_DROP -> 시뮬 · 떨어뜨림."""
    source, _, key = stem.partition("_")
    head = {"real": "실측", "sim": "시뮬"}.get(source, source)
    if key.endswith("_failure_first") and key.split("_failure_first")[0] in TYPE_KO:
        t = key.split("_failure_first")[0]
        return f"{head} · 실패한 첫 시도: {TYPE_KO[t]}"
    if key.endswith("_nbs_t3"):
        return f"{head} · 실패와 다시 잡기에서 뚜렷이 다른 관절 쌍"
    return f"{head} · {GRAPH_KO.get(key, TYPE_KO.get(key, key))}"


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _child(el, name):
    return next((c for c in el if _local(c.tag) == name), None)


def read_gexf(path):
    """Nodes (label, region, colour, position) and edges (weight, sign) of a GEXF 1.2/1.3 file."""
    root = ET.parse(path).getroot()
    title = {a.get("id"): a.get("title") or a.get("id") for a in root.iter()
             if _local(a.tag) == "attribute"}
    nodes, edges, description = [], [], ""

    def attvalues(el):
        return {title.get(a.get("for"), a.get("for")): a.get("value") for a in el.iter()
                if _local(a.tag) == "attvalue"}

    for el in root.iter():
        tag = _local(el.tag)
        if tag == "description" and el.text:
            description = el.text
        elif tag == "node":
            att = attvalues(el)
            p, c = _child(el, "position"), _child(el, "color")
            nodes.append(
                {
                    "id": el.get("id"),
                    "label": el.get("label") or el.get("id"),
                    "region": att.get("region", ""),
                    "xy": (float(p.get("x")), float(p.get("y"))) if p is not None else None,
                    "color": (
                        "#{:02x}{:02x}{:02x}".format(
                            int(float(c.get("r"))), int(float(c.get("g"))), int(float(c.get("b")))
                        )
                        if c is not None
                        else "#888888"
                    ),
                }
            )
        elif tag == "edge":
            att = attvalues(el)
            value = next((float(att[k]) for k in ("r", "t", "value") if k in att), None)
            weight = float(el.get("weight", abs(value) if value is not None else 0.0))
            raw = (att.get("sign") or "").lower()
            if raw in ("+", "positive", "pos"):
                sign = "+"
            elif raw in ("-", "negative", "neg"):
                sign = "-"
            else:
                sign = "+" if (value or 0) >= 0 else "-"
            edges.append({"s": el.get("source"), "t": el.get("target"), "w": weight, "sign": sign})
    return {"nodes": nodes, "edges": edges, "description": description}


def _save(fig, out, name, written):
    path = out / f"{name}.png"
    if path.exists():
        raise FileExistsError(path)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    written.append(path)


# ---- joint-relation graphs -------------------------------------------------------------------
def draw_joint_graph(ax, g, top=TOP_EDGES, scale=None, label_size=10, used_labels_only=False):
    nodes = g["nodes"]
    xy = np.array([n["xy"] for n in nodes], dtype=float)
    xy = (xy - xy.mean(axis=0)) / np.abs(xy - xy.mean(axis=0)).max()
    where = {n["id"]: xy[k] for k, n in enumerate(nodes)}
    edges = sorted(g["edges"], key=lambda e: -e["w"])[:top]
    wmax = scale or max((e["w"] for e in edges), default=1.0) or 1.0
    for e in reversed(edges):
        a, b = where[e["s"]], where[e["t"]]
        f = e["w"] / wmax
        ax.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            color=POS if e["sign"] == "+" else NEG,
            lw=0.6 + 5.0 * f,
            alpha=0.35 + 0.55 * f,
            solid_capstyle="round",
            zorder=1,
        )
    used = {e["s"] for e in edges} | {e["t"] for e in edges}
    for n, p in zip(nodes, xy, strict=True):
        if used_labels_only and n["id"] not in used:
            ax.scatter(*p, s=30, color=n["color"], edgecolor="black", linewidth=0.4, zorder=3)
            continue
        ax.scatter(*p, s=110 if n["id"] in used else 45, color=n["color"], edgecolor="black",
                   linewidth=0.6, zorder=3)
        ang = np.arctan2(p[1], p[0])
        q = p * (1.09 + 0.05 * abs(np.sin(ang)))
        ax.text(
            q[0], q[1], joint_ko(n["label"]), fontsize=label_size,
            ha="left" if np.cos(ang) > 0.15 else ("right" if np.cos(ang) < -0.15 else "center"),
            va="center", rotation=0, zorder=4,
            color="black" if n["id"] in used else "#888888",
        )
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.22, 1.22)
    ax.set_aspect("equal")
    ax.axis("off")
    return len(edges), len(g["edges"])


def joint_legend(fig, regions, diff=False, y=0.02):
    from matplotlib.lines import Line2D

    # difference graphs: sign of t on Fisher z, i.e. r is higher/lower in failure (not |r|)
    pos = "실패 때 추종 오차 상관값(r)이 더 높음" if diff else (
        "두 관절의 추종 오차가 같은 방향으로 함께 변함")
    neg = "실패 때 추종 오차 상관값(r)이 더 낮음" if diff else "반대 방향"
    handles = [Line2D([], [], color=POS, lw=4, label=f"빨강: {pos}"),
               Line2D([], [], color=NEG, lw=4, label=f"파랑: {neg}")]
    handles += [
        Line2D([], [], marker="o", ls="", markersize=10, markerfacecolor=c, markeredgecolor="black",
               label=REGION_KO.get(r, r))
        for r, c in regions
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=11, frameon=False,
               bbox_to_anchor=(0.5, y))


def joint_graph_figures(run, out, written):
    gexfs = sorted((run / "gexf").glob("*.gexf"))
    graphs = {p.stem: read_gexf(p) for p in gexfs}
    graphs = {k: g for k, g in graphs.items() if g["nodes"] and g["nodes"][0]["xy"] is not None
              and g["nodes"][0]["region"]}
    if not graphs:
        return []
    shared = [k for k in graphs if "minus" not in k]
    scale = max((e["w"] for k in shared for e in graphs[k]["edges"]), default=1.0)
    info = []
    for stem, g in graphs.items():
        diff = "minus" in stem
        regions = list(dict.fromkeys((n["region"], n["color"]) for n in g["nodes"]))
        for nbs in ([False, True] if diff else [False]):
            gg = dict(g, edges=[e for e in g["edges"] if e["w"] > 3.0]) if nbs else g
            if nbs and not gg["edges"]:
                continue
            fig, ax = plt.subplots(figsize=(11, 9.5))
            shown, total = draw_joint_graph(ax, gg, top=len(gg["edges"]) if nbs else TOP_EDGES,
                                            scale=None if diff else scale, label_size=11)
            name = f"{stem}_nbs_t3" if nbs else stem
            ax.text(0.5, 1.07, graph_title(name), transform=ax.transAxes, ha="center",
                    fontsize=17)
            sub = (
                f"두 상태의 차이가 뚜렷한 관절 쌍만 표시({shown}쌍, 차이 점수 |t| > 3)"
                if nbs
                else (f"406쌍 중 차이가 큰 {shown}쌍만 표시. 굵을수록 차이가 큼" if diff
                      else f"관절 29개, 406쌍 중 상관이 가장 강한 {shown}쌍. 굵을수록 강함")
            )
            ax.set_title(sub, fontsize=12, pad=4)
            joint_legend(fig, regions, diff=diff)
            second = (
                f"차이 점수 |t| > 3인 {shown}쌍만 표시(쌍마다 실패와 다시 잡기를 짝지어 비교)"
                if nbs
                else (f"406쌍 중 차이가 가장 큰 {TOP_EDGES}쌍만 표시. 다른 그림과 고른 쌍이 "
                      "다르므로 선의 유무를 그림끼리 비교하지 않음" if diff else TOP_NOTE)
            )
            fig.text(0.5, -0.04, f"{WHAT}\n{second}\n{NOTE}", ha="center", fontsize=10.5,
                     color="#444444", linespacing=1.6)
            _save(fig, out, name, written)
            info.append({"figure": name, "edges_shown": shown, "edges_total": total})
    # one overview per run: group graphs side by side on a shared scale
    if len(shared) > 1:
        cols = min(4, len(shared))
        rows = int(np.ceil(len(shared) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(6.4 * cols, 5.0 * rows + 1.0))
        for ax, stem in zip(np.ravel(axes), shared, strict=False):
            draw_joint_graph(ax, graphs[stem], top=TOP_EDGES, scale=scale, label_size=9,
                             used_labels_only=True)
            ax.set_title(graph_title(stem).replace(" · ", "\n"), fontsize=13)
        for ax in np.ravel(axes)[len(shared):]:
            ax.axis("off")
        fig.suptitle(f"관절끼리 추종 오차가 함께 변하는 정도: 상태별 비교 "
                     f"(각 그림 가장 강한 {TOP_EDGES}쌍, 같은 굵기 기준)",
                     fontsize=16, y=1.0)
        fig.text(0.5, 0.94, f"{WHAT}\n{TOP_NOTE}\n선에 이어진 관절만 이름을 적음. "
                 "작은 점 = 상위 연결에 들지 않은 관절",
                 ha="center", fontsize=11.5, color="#444444", linespacing=1.5, va="top")
        fig.subplots_adjust(top=0.80, bottom=0.08, wspace=0.05, hspace=0.25)
        regions = list(dict.fromkeys((n["region"], n["color"]) for n in graphs[shared[0]]["nodes"]))
        joint_legend(fig, regions, y=-0.04)
        _save(fig, out, "overview_group_graphs", written)
    return info


# ---- null checks -----------------------------------------------------------------------------
def _verdict(p, z, ref="우연"):
    if p >= 0.05:
        return f"{ref}과 구분 안 됨", "#777777"
    return (f"{ref}보다 큼", POS) if z > 0 else (f"{ref}보다 작음", NEG)


def null_figure(path, key, title, explain, out, name, written, ref="우연"):
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    metrics = list(dict.fromkeys(r[key] for r in rows))
    groups = list(dict.fromkeys(r["group"] for r in rows))
    cols = min(4, len(metrics))
    nrow = int(np.ceil(len(metrics) / cols))
    fig, axes = plt.subplots(nrow, cols, figsize=(6.4 * cols, 3.6 * nrow + 1.4), squeeze=False)
    for ax, m in zip(axes.ravel(), metrics, strict=False):
        sel = {r["group"]: r for r in rows if r[key] == m}
        for i, gname in enumerate(groups):
            r = sel.get(gname)
            if r is None:
                continue
            mu, sd, obs = float(r["null_mean"]), float(r["null_sd"]), float(r["observed_mean"])
            ax.plot([mu - 2 * sd, mu + 2 * sd], [i, i], color="#bbbbbb", lw=9,
                    solid_capstyle="butt")
            ax.plot(obs, i, "o", color="black", markersize=8)
            text, color = _verdict(float(r["p_holm"]), float(r["z"]), ref)
            ax.text(1.02, i, text, transform=ax.get_yaxis_transform(), va="center", fontsize=10,
                    color=color)
        ax.set_yticks(range(len(groups)), [GROUP_KO.get(g, g.split("_")[0]) for g in groups],
                      fontsize=11)
        ax.set_ylim(len(groups) - 0.5, -0.5)
        ax.set_title(METRIC_KO.get(m, m), fontsize=13)
        ax.tick_params(axis="x", labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.ravel()[len(metrics):]:
        ax.axis("off")
    from matplotlib.lines import Line2D

    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color="black", markersize=8, label="실제 데이터"),
            Line2D([], [], color="#bbbbbb", lw=9, label=explain),
        ],
        loc="lower center", ncol=2, fontsize=11, frameon=False, bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(title, fontsize=16)
    fig.text(0.5, -0.06, f"판정: 여러 번 비교한 것을 보정(Holm)한 뒤 "
             f"{ref} 범위로 보기 어려운지(5% 기준). "
             + NOTE, ha="center", fontsize=9.5, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 0.93, 0.95))
    fig.subplots_adjust(wspace=0.95)
    _save(fig, out, name, written)


def contrast_table(run, out, written):
    rows = list(csv.DictReader((run / "contrasts.csv").open(encoding="utf-8")))
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    tests = [("uncontrolled", "보정 없이"), ("covariate", "전체 연동 세기를\n보정한 뒤"),
             ("strength_matched", "관절별 연결 강도를\n맞춘 뒤")]
    feats = list(dict.fromkeys(r["feature"] for r in rows if r["test"] == "uncontrolled"))
    feats = [f for f in feats if f != "mean_abs_r"]
    cell = {}
    for r in rows:
        if r["test"] in dict(tests):
            p = r.get("p_holm") or r.get("p")
            cell[(r["feature"], r["test"])] = float(p) if p not in ("", None) else None
    nbs, p1 = summary["nbs"], summary["p1"]
    extra = [
        ("관절 쌍 묶음 차이\n(NBS)", {"uncontrolled": nbs["uncontrolled"]["p_fwer"],
                                    "covariate": nbs["mean_abs_r_covariate"]["p_fwer"]}),
        ("구간끼리 닮음 패턴\n(P1)", {"uncontrolled": p1["uncontrolled"]["p"],
                                   "covariate": p1["mean_abs_r_residual"]["p"]}),
    ]
    labels = [METRIC_KO.get(f, f) for f in feats] + [e[0] for e in extra]
    values = [[cell.get((f, t)) for t, _ in tests] for f in feats]
    values += [[e[1].get(t) for t, _ in tests] for e in extra]
    fig, ax = plt.subplots(figsize=(11, 0.7 * len(labels) + 2.0))
    for i, vals in enumerate(values):
        for j, p in enumerate(vals):
            if p is None:
                text, face = "해당 없음", "#f2f2f2"
            elif p < 0.05:
                text, face = f"차이 있음\n(p {p:.3g})", "#f6c9c4"
            else:
                text, face = f"차이 없음\n(p {p:.2g})", "#ffffff"
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=face, edgecolor="#999999"))
            ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", fontsize=10.5)
    ax.set_xlim(0, len(tests))
    ax.set_ylim(len(labels), 0)
    ax.set_xticks([j + 0.5 for j in range(len(tests))], [t[1] for t in tests], fontsize=11.5)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.5 for i in range(len(labels))], labels, fontsize=11)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.suptitle("실패한 첫 시도 vs 다시 잡기: 보정해도 차이가 남는가", fontsize=16, y=1.0)
    fig.text(0.5, -0.02, "p = 차이가 우연일 가능성(작을수록 확실). 위 6개 지표는 Holm 보정 값, "
             "아래 두 줄은 순열 검정 값. 짝지은 에피소드 17개.\n" + NOTE,
             ha="center", fontsize=9.5, color="#555555")
    fig.tight_layout()
    _save(fig, out, "contrasts_table", written)


def null_check_figures(run, out, written):
    null_figure(run / "criterion2a_groups.csv", "metric",
                "실제 관절 관계가 우연(무작위로 섞은 신호)보다 뚜렷한가",
                "우연 범위: 각 관절 신호의 리듬은 두고 시점만 무작위로 섞은 신호(평균 ± 2SD)",
                out, "check1_vs_shuffled_signals", written)
    null_figure(run / "criterion2b_groups.csv", "feature",
                "관절별 연결 강도만으로 설명되는가",
                "비교 범위: 관절별 연결 강도는 그대로 두고 연결 상대만 바꾼 그래프(평균 ± 2SD)",
                out, "check2_vs_rewired_graphs", written, ref="비교 범위")
    contrast_table(run, out, written)


# ---- window similarity -----------------------------------------------------------------------
def window_similarity_figure(run, out, written):
    S = np.load(run / "similarity_matrix.npy")
    rows = [r for r in csv.DictReader((run / "windows.csv").open(encoding="utf-8"))]
    groups = [r["group"] for r in rows]
    units = [r["unit"] for r in rows]
    if len(groups) != S.shape[0]:
        raise ValueError("windows.csv and similarity_matrix.npy differ in length")
    D2 = 2 * (1 - np.clip(S, -1, 1))
    n = len(D2)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    w, v = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:2]
    xy = v[:, idx] * np.sqrt(np.maximum(w[idx], 0))
    for k in range(2):  # sign fixed so repeated runs draw the same picture
        if xy[np.argmax(np.abs(xy[:, k])), k] < 0:
            xy[:, k] *= -1
    colors = {"failure_first": "#c0392b", "regrasp_first": "#e67e22", "normal": "#2c6fbb",
              "natural": "#8e44ad", "failure": "#c0392b", "success": "#2c6fbb"}
    fig, ax = plt.subplots(figsize=(12, 10))
    k = 2
    np.fill_diagonal(S, -np.inf)
    for i in range(n):
        for j in np.argsort(S[i])[::-1][:k]:
            ax.plot(*zip(xy[i], xy[j], strict=True), color="#d0d0d0", lw=0.7, zorder=1)
    np.fill_diagonal(S, 1.0)
    if "failure_first" in groups:
        for i, (g, u) in enumerate(zip(groups, units, strict=True)):
            if g != "failure_first":
                continue
            for j, (g2, u2) in enumerate(zip(groups, units, strict=True)):
                if g2 == "regrasp_first" and u2 == u:
                    ax.plot(*zip(xy[i], xy[j], strict=True), color="black", lw=1.0, ls=":",
                            alpha=0.6, zorder=2)
    for g in dict.fromkeys(groups):
        m = np.array([x == g for x in groups])
        ax.scatter(xy[m, 0], xy[m, 1], s=70 if n < 200 else 25, color=colors.get(g, "#888888"),
                   edgecolor="black", linewidth=0.5, zorder=3,
                   label=f"{GROUP_KO.get(g, g)} ({int(m.sum())}개)")
    if "failure_first" in groups:
        ax.plot([], [], color="black", ls=":", label="같은 에피소드의 실패 ↔ 다시 잡기")
    ax.plot([], [], color="#d0d0d0", label=f"가장 닮은 구간 {k}개와 연결")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=12,
              frameon=False)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    src = "실측" if "normal" in groups else "시뮬"
    fig.suptitle(f"행동 구간 지도 ({src}): 점 하나 = 구간 하나", fontsize=17)
    ax.set_title("가까이 있을수록 관절 추종 오차의 상관 패턴이 닮음. "
                 "같은 색이 모여 있으면 그 상태끼리 패턴이 비슷함",
                 fontsize=12)
    fig.text(0.5, -0.04, "위치는 구간 사이 닮음 정도로만 정함(축 자체에는 뜻 없음). " + NOTE,
             ha="center", fontsize=9.5, color="#555555")
    _save(fig, out, "window_map", written)


# ---- failure types ---------------------------------------------------------------------------
def _contrast_ko(c):
    c = c.replace(" (paired)", "").replace(" (within family)", "")
    if c.startswith("NO_REACH - CONTACT"):
        return "유형끼리: 닿지 못함 vs 닿았지만 실패\n(각각 다시 잡기와의 차이를 비교)"
    head, _, rest = c.partition(":")
    if rest:
        t = TYPE_KO.get(head.strip(), head.strip())
        rest = rest.strip().replace("failure_first", "실패").replace("regrasp_first", "다시 잡기")
        rest = rest.replace("normal", "정상").replace(" - ", " vs ")
        return f"{t}: {rest}"
    a, _, b = c.partition(" - ")
    return f"{TYPE_KO.get(a.strip(), a.strip())} vs {TYPE_KO.get(b.strip(), b.strip())}"


def failure_type_table(run, out, written):
    rows = [r for r in csv.DictReader((run / "primary.csv").open(encoding="utf-8"))
            if r.get("family", "global") == "global"]
    contrasts = list(dict.fromkeys(r["contrast"] for r in rows))
    feats = list(dict.fromkeys(r["feature"] for r in rows))
    get = {(r["contrast"], r["feature"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(2.3 * len(feats) + 5, 0.9 * len(contrasts) + 2.6))
    for i, c in enumerate(contrasts):
        for j, f in enumerate(feats):
            r = get.get((c, f))
            if r is None:
                continue
            d, p, ph = float(r["difference"]), float(r["p"]), float(r["p_holm"])
            arrow = "▲ 앞쪽이 큼" if d > 0 else "▼ 앞쪽이 작음"
            if ph < 0.05:
                text, face = f"{arrow}\n(보정 후에도 뚜렷)", "#f6c9c4" if d > 0 else "#c9daf0"
            elif p < 0.05:
                text, face = f"{arrow}\n(약함: 보정 전만)", "#fbe8e5" if d > 0 else "#e6eef8"
            else:
                text, face = "차이 없음", "#ffffff"
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=face, edgecolor="#999999"))
            ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", fontsize=10)
    ax.set_xlim(0, len(feats))
    ax.set_ylim(len(contrasts), 0)
    ax.set_xticks([j + 0.5 for j in range(len(feats))], [METRIC_KO.get(f, f) for f in feats],
                  fontsize=11)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.5 for i in range(len(contrasts))], [_contrast_ko(c) for c in contrasts],
                  fontsize=10.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    src = "실측" if "NO_REACH" in " ".join(contrasts) else "시뮬"
    fig.suptitle(f"실패 유형별로 관절 관계 그래프가 어떻게 다른가 ({src})", fontsize=16, y=1.0)
    fig.text(0.5, -0.02, "\"앞쪽\" = 각 줄에서 vs 앞에 적힌 상태. "
             "보정 = 지표 6개를 함께 비교한 것을 "
             "고려(Holm). 정상과의 비교는 촬영 세션 차이가 섞인 보조 비교.\n" + NOTE,
             ha="center", fontsize=9.5, color="#555555")
    fig.tight_layout()
    _save(fig, out, "type_differences_table", written)


# ---- driver ----------------------------------------------------------------------------------
def kind_of(run):
    if (run / "criterion2a_groups.csv").exists():
        return "null-checks"
    if (run / "similarity_matrix.npy").exists():
        return "window-similarity"
    if (run / "type_structure.csv").exists():
        return "failure-types"
    if (run / "gexf").is_dir():
        return "graph-features"
    raise ValueError(f"{run}: not a known A04 run folder")


def git_commit():
    try:
        root = Path(__file__).resolve().parents[3]
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root,
                                    capture_output=True, text=True, check=True).stdout.strip())
        return sha, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def run(run_dir, out_name=OUT):
    run_dir = Path(run_dir)
    kind = kind_of(run_dir)
    out = run_dir / out_name
    out.mkdir(exist_ok=False)
    base._font()
    written, inputs, info = [], [], []
    if kind == "null-checks":
        inputs = ["criterion2a_groups.csv", "criterion2b_groups.csv", "contrasts.csv",
                  "summary.json"]
        null_check_figures(run_dir, out, written)
    elif kind == "window-similarity":
        inputs = ["similarity_matrix.npy", "windows.csv"]
        window_similarity_figure(run_dir, out, written)
    else:
        inputs = [str(p.relative_to(run_dir)) for p in sorted((run_dir / "gexf").glob("*.gexf"))]
        info = joint_graph_figures(run_dir, out, written)
        if kind == "failure-types":
            inputs.append("primary.csv")
            failure_type_table(run_dir, out, written)
    sha, dirty = git_commit()
    manifest = {
        "purpose": "easier-to-read redraw of existing run files; no new statistics",
        "module": "g1_failure.graph.readable_figures",
        "run_kind": kind,
        "git_commit": sha,
        "git_dirty": dirty,
        "output_folder": out_name,
        "settings": {"joint_graph_edges_shown": TOP_EDGES, "difference_graph_t_threshold": 3.0,
                     "window_map_neighbours": 2, "dpi": 200},
        "figures": info,
        "inputs": [{"path": p, "sha256": sha256(run_dir / p)} for p in inputs],
        "outputs": [{"path": str(p.relative_to(run_dir)), "sha256": sha256(p)} for p in written],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    return out, [p.name for p in written]


def main(argv):
    out_name = OUT
    if "--out" in argv:
        i = argv.index("--out")
        out_name = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    if not argv or "/" in out_name:
        print(__doc__)
        return 2
    for d in argv:
        out, names = run(d, out_name)
        print(out, len(names), "figures")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
