"""graph_feature_viz on a tiny SYNTHETIC_FIXTURE run folder (4 joints, 2 regions)."""

import csv
import json

import networkx as nx
import pytest

from g1_failure.graph import graph_feature_viz as viz

JOINTS = ["a_joint", "b_joint", "c_joint", "d_joint"]
REGION = {
    "a_joint": "left_arm",
    "b_joint": "left_arm",
    "c_joint": "right_arm",
    "d_joint": "right_arm",
}
POS = {"a_joint": (500, 0), "b_joint": (0, 500), "c_joint": (-500, 0), "d_joint": (0, -500)}
PAIRS = [(u, v) for i, u in enumerate(JOINTS) for v in JOINTS[i + 1 :]]
T = {("a_joint", "b_joint"): 4.0, ("b_joint", "c_joint"): -3.5}  # one component of 2 edges


def node_graph(node_attrs, edge_attrs):
    g = nx.Graph()
    for n in JOINTS:
        g.add_node(n, label=n.removesuffix("_joint"), region=REGION[n], **node_attrs(n))
        x, y = POS[n]
        g.nodes[n]["viz"] = {
            "position": {"x": x, "y": y, "z": 0.0},
            "color": {"r": 10, "g": 20, "b": 30},
        }
    for k, (u, v) in enumerate(PAIRS):
        attrs = edge_attrs(u, v, k)
        g.add_edge(u, v, weight=abs(next(iter(attrs.values()))), **attrs)
    return g


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fixture_run(tmp_path, holm_node=None):
    run = tmp_path / "run"
    (run / "gexf").mkdir(parents=True)
    group = node_graph(lambda n: {}, lambda u, v, k: {"r": 0.1 * (k + 1) * (-1) ** k})
    for name in ("sim_failure", "sim_success"):
        nx.write_gexf(group, run / "gexf" / f"{name}.gexf")
    feats = viz.FEATURE_KO

    def node_attrs(n):
        out = {}
        for f in feats:
            out[f"{f}_difference"] = -0.5
            out[f"{f}_p_holm"] = 0.01 if (f"{f}:{n}" == holm_node) else 1.0
        return out

    def edge_attrs(u, v, k):
        t = T.get((u, v), 0.5)
        comp = 0 if (u, v) in T else -1
        return {"t": t, "mean_dz": t / 10, "nbs_component": comp}

    nx.write_gexf(
        node_graph(node_attrs, edge_attrs), run / "gexf" / "sim_failure_minus_success.gexf"
    )
    comp = {"edges": [], "t": list(T.values()), "size": 2, "p_fwer": 0.01,
            "joints": [list(p) for p in T]}  # fmt: skip
    (run / "nbs.json").write_text(json.dumps({"3.0": {"threshold": 3.0, "components": [comp]}}))
    rows = [
        {
            "feature": f"{f}:{n}",
            "t": -4.0,
            "p_holm": 0.01 if f"{f}:{n}" == holm_node else 1.0,
            "q_bh": 0.5,
        }  # fmt: skip
        for f in feats
        for n in JOINTS
    ]
    write_csv(run / "primary_nodes.csv", rows)
    write_csv(run / "primary_global.csv", [{"feature": "x", "t": 0, "p_holm": 1.0, "q_bh": 1.0}])
    write_csv(
        run / "sensitivity_nbs.csv",
        [{"variant": "leave_out_family_one_hand_offset", "p_fwer_largest": 0.085}],
    )
    return run


def test_viz_writes_figures_and_numbers_match_inputs(tmp_path):
    run = fixture_run(tmp_path, holm_node="strength:c_joint")
    out, written, numbers = viz.run(run, "sim")
    names = sorted(p.name for p in written)
    assert names == sorted(
        f"{stem}.{ext}"
        for stem in (
            "sim_failure_vs_sim_success",
            "sim_failure_minus_success_nbs_t3",
            "sim_holm_nodes",
        )
        for ext in ("png", "svg")
    )
    assert numbers["nbs"]["supra_edges"] == 2
    assert (numbers["nbs"]["largest_positive"], numbers["nbs"]["largest_negative"]) == (1, 1)
    assert [p["feature"] for p in numbers["holm_nodes"]] == ["strength:c_joint"]
    assert numbers["nbs_p_without_one_hand_offset"] == pytest.approx(0.085)
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    assert len(manifest["outputs"]) == len(written) + 1


def test_viz_refuses_existing_folder_and_mismatched_nbs(tmp_path):
    run = fixture_run(tmp_path)
    viz.run(run, "sim")
    with pytest.raises(FileExistsError):
        viz.run(run, "sim")
    other = fixture_run(tmp_path / "x")
    data = json.loads((other / "nbs.json").read_text())
    data["3.0"]["components"][0]["joints"] = [["a_joint", "d_joint"], ["b_joint", "c_joint"]]
    (other / "nbs.json").write_text(json.dumps(data))
    with pytest.raises(AssertionError, match="supra-threshold"):
        viz.run(other, "sim")
