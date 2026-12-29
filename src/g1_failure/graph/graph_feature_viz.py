"""Static drawings of the A04 graph-feature GEXF files (visualisation only, no new statistics).

Reads gexf/*.gexf of one graph-feature run with networkx and draws them with the fixed circular
coordinates and region colours stored in the files (no layout is computed). Writes PNG (300 dpi)
and SVG into a new <run>/viz/ folder, plus numbers.json (every number printed on a figure,
read from the GEXF and cross-checked against nbs.json, primary_*.csv and sensitivity_nbs.csv)
and manifest.json (input and output SHA-256, git commit). Existing files are never overwritten.
"""

import csv
import hashlib
import json
import subprocess
from pathlib import Path

import networkx as nx
import numpy as np

from g1_failure.graph import failure_relation_figures as base

plt = base.plt
ALPHA = 0.05
POS_COLOR = "#c0392b"  # + : failure - comparison > 0
NEG_COLOR = "#2c6fbb"  # - : failure - comparison < 0
FEATURE_KO = {
    "strength": "강도",
    "betweenness": "매개 중심성",
    "participation": "참여 계수",
    "clustering": "군집 계수",
}
REGION_KO = {
    "left_leg": "왼다리",
    "right_leg": "오른다리",
    "waist": "허리",
    "left_arm": "왼팔",
    "right_arm": "오른팔",
}
DATASETS = {
    "real": {
        "pair": ("real_failure_first", "real_regrasp_first"),
        "pair_ko": ("실측 실패 첫 시도", "실측 첫 재파지"),
        "difference": "real_failure_minus_regrasp",
        "contrast_ko": "실패 첫 시도 - 첫 재파지 (같은 에피소드 짝)",
        "note": "실패 구간이 항상 재파지보다 먼저 옴(순서 교란), 보정 통과 지표 없음",
    },
    "sim": {
        "pair": ("sim_failure", "sim_success"),
        "pair_ko": ("시뮬 실패", "시뮬 성공"),
        "difference": "sim_failure_minus_success",
        "contrast_ko": "실패 - 성공 (같은 섭동 계열 안)",
        "note": "합성 데이터, one_hand_offset 계열 제외 시 노드 결과 소멸, NBS p {p_drop:.3f}",
    },
}
COMMON_NOTE = "프로필 합의 전 탐색 결과"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def short(label):
    return (
        label.replace("left_", "L ").replace("right_", "R ").replace("_joint", "").replace("_", " ")
    )


def read(path):
    g = nx.read_gexf(path)
    pos = {n: (d["viz"]["position"]["x"], d["viz"]["position"]["y"]) for n, d in g.nodes(data=True)}
    color = {
        n: tuple(d["viz"]["color"][k] / 255 for k in ("r", "g", "b")) for n, d in g.nodes(data=True)
    }
    return g, pos, color


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _canvas(title, notes, figsize=(10, 11)):
    fig = plt.figure(figsize=figsize)
    fig.suptitle(title, fontsize=12)
    fig.text(0.5, 0.012, "\n".join(notes), ha="center", va="bottom", fontsize=8.5, linespacing=1.6)
    return fig


def _nodes(ax, g, pos, color, size=None, labels=True):
    for n in g.nodes:
        x, y = pos[n]
        ax.scatter(
            x, y, s=(size or {}).get(n, 70), color=color[n], edgecolor="black", lw=0.6, zorder=3
        )
        if labels:
            ax.text(x * 1.13, y * 1.13, short(g.nodes[n]["label"]), fontsize=6.5, ha="center",
                    va="center", zorder=4)  # fmt: skip
    ax.set_aspect("equal")
    ax.set_xlim(-680, 680)
    ax.set_ylim(-680, 680)
    ax.axis("off")


def _region_legend(fig, g, color):
    seen = {}
    for n, d in g.nodes(data=True):
        seen.setdefault(d["region"], color[n])
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=c, mec="black", label=REGION_KO.get(r, r))
        for r, c in seen.items()
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=5,
               fontsize=8, frameon=False, title="노드 색: 부위 (GEXF 고정 색·좌표)",
               title_fontsize=8)  # fmt: skip


def _save(fig, stem, written):
    for ext in ("png", "svg"):
        path = stem.with_suffix(f".{ext}")
        with open(path, "xb") as f:
            fig.savefig(f, format=ext, dpi=300 if ext == "png" else None)
        written.append(path)
    plt.close(fig)


def draw_pair(run, viz, spec, written):
    (a, b), (a_ko, b_ko) = spec["pair"], spec["pair_ko"]
    graphs = [read(run / "gexf" / f"{name}.gexf") for name in (a, b)]
    for _, pos, color in graphs[1:]:
        assert pos == graphs[0][1] and color == graphs[0][2], "node positions or colours differ"
    w_max = max(abs(d["r"]) for g, _, _ in graphs for *_, d in g.edges(data=True))
    fig = _canvas(
        f"{a_ko} / {b_ko}: 관절 관계 그래프 (|r|, 406쌍 전체)",
        [
            "엣지 굵기·진하기 = |r| (두 그림 같은 척도, 최대 |r| "
            f"{w_max:.2f}), 엣지 색: 빨강 r > 0, 파랑 r < 0. 노드 위치·색은 GEXF 그대로.",
            f"{COMMON_NOTE}. {spec['note_text']}",
        ],
        figsize=(14, 7.8),
    )
    for k, ((g, pos, color), ko) in enumerate(zip(graphs, (a_ko, b_ko), strict=True)):
        ax = fig.add_axes([0.02 + 0.49 * k, 0.1, 0.47, 0.76])
        ax.set_title(ko, fontsize=11)
        for u, v, d in sorted(g.edges(data=True), key=lambda e: abs(e[2]["r"])):
            s = abs(d["r"]) / w_max
            ax.plot(*zip(pos[u], pos[v], strict=True), color=POS_COLOR if d["r"] > 0 else NEG_COLOR,
                    lw=0.15 + 3.0 * s, alpha=0.05 + 0.85 * s, zorder=1)  # fmt: skip
        _nodes(ax, g, pos, color)
    _region_legend(fig, graphs[0][0], graphs[0][2])
    _save(fig, viz / f"{a}_vs_{b}", written)
    return {"pair": [a, b], "max_abs_r_shared_scale": w_max}


def nbs_numbers(run, spec):
    g, pos, color = read(run / "gexf" / f"{spec['difference']}.gexf")
    nbs = json.loads((run / "nbs.json").read_text("utf-8"))["3.0"]
    supra = [(u, v, d) for u, v, d in g.edges(data=True) if abs(d["t"]) > nbs["threshold"]]
    comp0 = [e for e in supra if e[2]["nbs_component"] == 0]
    # cross-check against nbs.json: the same edge sets and t values
    json_supra = {
        frozenset(p): t for c in nbs["components"] for p, t in zip(c["joints"], c["t"], strict=True)
    }
    assert {frozenset((u, v)) for u, v, _ in supra} == set(json_supra), (
        "supra-threshold sets differ"
    )
    for u, v, d in supra:
        assert np.isclose(d["t"], json_supra[frozenset((u, v))]), "t differs from nbs.json"
    assert len(comp0) == nbs["components"][0]["size"]
    numbers = {
        "threshold": nbs["threshold"],
        "supra_edges": len(supra),
        "supra_positive": sum(d["t"] > 0 for *_, d in supra),
        "supra_negative": sum(d["t"] < 0 for *_, d in supra),
        "largest_component_edges": len(comp0),
        "largest_positive": sum(d["t"] > 0 for *_, d in comp0),
        "largest_negative": sum(d["t"] < 0 for *_, d in comp0),
        "components": [{"size": c["size"], "p_fwer": c["p_fwer"]} for c in nbs["components"]],
    }
    return g, pos, color, supra, numbers


def abs_r_change(run, spec, supra):
    """For each supra-threshold pair: does |r| of the group graphs rise or fall from b to a?"""
    (a, b) = spec["pair"]
    ga, _, _ = read(run / "gexf" / f"{a}.gexf")
    gb, _, _ = read(run / "gexf" / f"{b}.gexf")
    rise = sum(abs(ga.edges[u, v]["r"]) > abs(gb.edges[u, v]["r"]) for u, v, _ in supra)
    agree = sum(
        (d["t"] > 0) == (abs(ga.edges[u, v]["r"]) > abs(gb.edges[u, v]["r"])) for u, v, d in supra
    )
    return {"abs_r_higher_in_failure_group": rise, "sign_agrees_with_abs_r_change": agree}


def fmt_p(p, n_perm=5000):
    return f"≤ 1/{n_perm + 1}" if p <= 1.0 / (n_perm + 1) + 1e-12 else f"= {p:.3f}"


def draw_nbs(run, viz, spec, written, numbers):
    g, pos, color, supra, nb = numbers["_nbs_raw"]
    comps = ", ".join(f"{c['size']}개 엣지 FWER p {fmt_p(c['p_fwer'])}" for c in nb["components"])
    fig = _canvas(
        f"NBS 차이 그래프: {spec['contrast_ko']}, |t| > {nb['threshold']:.1f}인 관절 쌍 "
        f"{nb['supra_edges']}개",
        [
            f"성분: {comps}. 실선 = 최대 성분, 점선 = 그 밖의 임계 초과 쌍. 굵기 ∝ |t|.",
            "부호는 Fisher z(부호 있는 r)의 차이다. + 는 실패에서 r이 더 큼, - 는 더 작음이며 "
            "|r| 강약과 항상 같지는 않다(같은 방향 "
            f"{numbers['abs_r']['sign_agrees_with_abs_r_change']}/{nb['supra_edges']}쌍).",
            "관절 쌍 중 어딘가에 차이가 있다는 근거일 뿐, 묶음이나 개별 관절 쌍은 해석하지 않음. "
            f"연결 방향 혼재(최대 성분 +{nb['largest_positive']}/-{nb['largest_negative']}).",
            f"{COMMON_NOTE}. {spec['note_text']}",
        ],
    )
    ax = fig.add_axes([0.02, 0.15, 0.96, 0.75])
    t_max = max(abs(d["t"]) for *_, d in supra)
    for u, v, d in supra:
        ax.plot(*zip(pos[u], pos[v], strict=True), color=POS_COLOR if d["t"] > 0 else NEG_COLOR,
                lw=1.0 + 3.0 * abs(d["t"]) / t_max, ls="-" if d["nbs_component"] == 0 else "--",
                alpha=0.9, zorder=1)  # fmt: skip
    _nodes(ax, g, pos, color)
    _region_legend(fig, g, color)
    handles = [
        plt.Line2D(
            [], [], color=POS_COLOR, lw=3, label=f"+ 실패에서 r이 더 큼 ({nb['supra_positive']}쌍)"
        ),
        plt.Line2D(
            [],
            [],
            color=NEG_COLOR,
            lw=3,
            label=f"- 실패에서 r이 더 작음 ({nb['supra_negative']}쌍)",
        ),
        plt.Line2D([], [], color="gray", lw=2, ls="-", label="최대 성분"),
        plt.Line2D([], [], color="gray", lw=2, ls="--", label="그 밖의 임계 초과 쌍"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8, frameon=True)
    _save(fig, viz / f"{spec['difference']}_nbs_t3", written)


def holm_nodes(run, spec):
    g, pos, color = read(run / "gexf" / f"{spec['difference']}.gexf")
    from_gexf = {
        f"{feat}:{n}": d[f"{feat}_difference"]
        for n, d in g.nodes(data=True)
        for feat in FEATURE_KO
        if d[f"{feat}_p_holm"] < ALPHA
    }
    rows = {r["feature"]: r for r in read_csv(run / "primary_nodes.csv")}
    from_csv = {k for k, r in rows.items() if float(r["p_holm"]) < ALPHA}
    assert set(from_gexf) == from_csv, "Holm nodes differ between GEXF and primary_nodes.csv"
    picked = [
        {
            "feature": k,
            "t": float(rows[k]["t"]),
            "p_holm": float(rows[k]["p_holm"]),
            "difference": from_gexf[k],
        }
        for k in sorted(from_gexf)
    ]
    return g, pos, color, picked


def draw_holm_nodes(run, viz, spec, written, picked_raw):
    g, pos, color, picked = picked_raw
    by_node = {}
    for p in picked:
        feat, node = p["feature"].split(":")
        by_node.setdefault(node, []).append(p | {"feat": feat})
    fig = _canvas(
        f"시뮬(합성) 노드 지표: Holm p < 0.05인 노드 지표 {len(picked)}개 ({spec['contrast_ko']})",
        [
            "노드 지표 116개(29관절 × 4) 중 지표별 29관절 Holm을 통과한 것. 큰 원 = 해당 관절, "
            "글자 = 지표·t (+ 실패에서 큼 / - 실패에서 작음).",
            "post-hoc 선택, 탐색적 결과. 민감도 14가지에서 유지 3–8개.",
            f"{COMMON_NOTE}. {spec['note_text']}",
        ],
    )
    ax = fig.add_axes([0.02, 0.13, 0.96, 0.77])
    size = {n: 260 for n in by_node}
    _nodes(ax, g, pos, color, size=size)
    for n, items in by_node.items():
        x, y = pos[n]
        ax.scatter(x, y, s=520, facecolor="none", edgecolor="black", lw=1.4, zorder=2)
        text = "\n".join(
            f"{FEATURE_KO[p['feat']]} {'+' if p['t'] > 0 else '-'} "
            f"(t {p['t']:+.1f}, Holm {p['p_holm']:.3f})"
            for p in items
        )
        ax.annotate(text, (x, y), xytext=(x * 0.45, y * 0.45),
                    fontsize=7.5, ha="center", va="center", zorder=5,
                    bbox={"boxstyle": "round", "fc": "white", "ec": "0.5", "alpha": 0.9},
                    arrowprops={"arrowstyle": "-", "color": "0.4", "lw": 0.8})  # fmt: skip
    _region_legend(fig, g, color)
    _save(fig, viz / "sim_holm_nodes", written)


def git_commit():
    root = Path(__file__).resolve().parents[3]
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True
    )
    return head.stdout.strip(), bool(dirty.stdout.strip())


def run(run_dir, dataset):
    base._font()
    run = Path(run_dir)
    spec = dict(DATASETS[dataset])
    viz = run / "viz"
    viz.mkdir()  # fails when viz/ exists: never overwrite
    numbers = {"dataset": dataset, "run": run.name}
    if dataset == "sim":
        sens = {r["variant"]: r for r in read_csv(run / "sensitivity_nbs.csv")}
        numbers["nbs_p_without_one_hand_offset"] = float(
            sens["leave_out_family_one_hand_offset"]["p_fwer_largest"]
        )
        spec["note_text"] = spec["note"].format(p_drop=numbers["nbs_p_without_one_hand_offset"])
    else:
        passed = [
            r["feature"]
            for f in ("primary_global.csv", "primary_nodes.csv")
            for r in read_csv(run / f)
            if float(r["p_holm"]) < ALPHA or float(r["q_bh"]) < ALPHA
        ]
        assert not passed, f"some feature passes correction: {passed}"
        numbers["features_passing_holm_or_bh"] = 0
        spec["note_text"] = spec["note"]
    written = []
    numbers["pair_figure"] = draw_pair(run, viz, spec, written)
    *raw, nb = nbs_numbers(run, spec)
    numbers["nbs"] = nb
    numbers["abs_r"] = abs_r_change(run, spec, raw[3])
    numbers["_nbs_raw"] = (*raw, nb)
    draw_nbs(run, viz, spec, written, numbers)
    del numbers["_nbs_raw"]
    if dataset == "sim":
        picked = holm_nodes(run, spec)
        numbers["holm_nodes"] = picked[3]
        draw_holm_nodes(run, viz, spec, written, picked)
    with open(viz / "numbers.json", "x", encoding="utf-8") as f:
        json.dump(numbers, f, ensure_ascii=False, indent=2)
    commit, dirty = git_commit()
    inputs = sorted((run / "gexf").glob("*.gexf")) + [
        run / n
        for n in ("nbs.json", "primary_nodes.csv", "primary_global.csv", "sensitivity_nbs.csv")
    ]
    manifest = {
        "purpose": "visualisation of existing GEXF files; no new statistics; layout from GEXF",
        "module": "g1_failure.graph.graph_feature_viz",
        "git_commit": commit,
        "git_dirty": dirty,
        "inputs": [{"path": str(p.relative_to(run)), "sha256": sha256(p)} for p in inputs],
        "outputs": [
            {"path": str(p.relative_to(run)), "sha256": sha256(p)}
            for p in [*written, viz / "numbers.json"]
        ],
    }
    with open(viz / "manifest.json", "x", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return viz, written, numbers


if __name__ == "__main__":
    import sys

    out, files, nums = run(sys.argv[1], sys.argv[2])
    print(out)
    for p in files:
        print(" ", p.name)
