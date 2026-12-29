"""readable_figures on tiny SYNTHETIC_FIXTURE run folders (4 joints, 2 regions; small CSVs)."""

import csv
import json

import networkx as nx
import numpy as np
import pytest

from g1_failure.graph import readable_figures as rf

JOINTS = ["left_hip_pitch_joint", "left_knee_joint", "right_elbow_joint", "waist_yaw_joint"]
REGION = {
    "left_hip_pitch_joint": "left_leg",
    "left_knee_joint": "left_leg",
    "right_elbow_joint": "right_arm",
    "waist_yaw_joint": "waist",
}
POS = [(500, 0), (0, 500), (-500, 0), (0, -500)]


def write_gexf(path, signed_key="r"):
    g = nx.Graph()
    for (x, y), n in zip(POS, JOINTS, strict=True):
        g.add_node(n, label=n.removesuffix("_joint"), region=REGION[n])
        g.nodes[n]["viz"] = {"position": {"x": x, "y": y, "z": 0.0},
                             "color": {"r": 10, "g": 20, "b": 30}}
    vals = [0.6, -0.4, 0.2, -0.1, 0.05, 0.3]
    pairs = [(u, v) for i, u in enumerate(JOINTS) for v in JOINTS[i + 1:]]
    for (u, v), r in zip(pairs, vals, strict=True):
        val = r * 10 if signed_key == "t" else r
        g.add_edge(u, v, weight=abs(val), sign="positive" if val > 0 else "negative",
                   **{signed_key: val})
    nx.write_gexf(g, path)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_joint_names_in_korean():
    assert rf.joint_ko("left_hip_pitch") == "왼 엉덩이·앞뒤"
    assert rf.joint_ko("right_knee_joint") == "오른 무릎"
    assert rf.joint_ko("waist_yaw") == "허리·돌림"
    assert rf.graph_title("real_NO_REACH_failure_first") == "실측 · 실패한 첫 시도: 손이 닿지 못함"
    assert rf.graph_title("sim_success") == "시뮬 · 시뮬 성공"


def test_read_gexf_sign_and_weight(tmp_path):
    write_gexf(tmp_path / "x.gexf")
    g = rf.read_gexf(tmp_path / "x.gexf")
    assert len(g["nodes"]) == 4 and len(g["edges"]) == 6
    assert {n["region"] for n in g["nodes"]} == set(REGION.values())
    signs = sorted(e["sign"] for e in g["edges"])
    assert signs == ["+", "+", "+", "+", "-", "-"]
    assert max(e["w"] for e in g["edges"]) == pytest.approx(0.6)


def test_graph_run_writes_new_folder_only(tmp_path):
    run = tmp_path / "run"
    (run / "gexf").mkdir(parents=True)
    write_gexf(run / "gexf" / "real_normal.gexf")
    write_gexf(run / "gexf" / "real_failure_first.gexf")
    write_gexf(run / "gexf" / "real_failure_minus_regrasp.gexf", signed_key="t")
    out, names = rf.run(run)
    assert out == run / "viz_readable"
    assert "overview_group_graphs.png" in names
    assert "real_failure_minus_regrasp_nbs_t3.png" in names  # |t| > 3 edges exist
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["outputs"]) == len(names) and len(manifest["inputs"]) == 3
    with pytest.raises(FileExistsError):
        rf.run(run)  # never overwrites an earlier redraw
    out2, names2 = rf.run(run, "viz_readable_v2")  # a new folder beside the first one
    assert out2 == run / "viz_readable_v2" and sorted(names2) == sorted(names)
    assert json.loads((out2 / "manifest.json").read_text(encoding="utf-8"))["output_folder"] == (
        "viz_readable_v2"
    )


def test_null_check_and_window_runs(tmp_path):
    run = tmp_path / "null"
    run.mkdir()
    rows = [
        {"group": g, "metric": m, "n_windows": 5, "observed_mean": 0.3, "null_mean": 0.2,
         "null_sd": 0.01, "z": 10, "p": 0.001, "fraction_windows_outside_95": 1, "p_holm": 0.007}
        for g in ("failure_first", "normal") for m in ("mean_clustering", "global_efficiency")
    ]
    write_csv(run / "criterion2a_groups.csv", rows)
    write_csv(run / "criterion2b_groups.csv",
              [dict(r, feature=r.pop("metric")) for r in [dict(x) for x in rows]])
    write_csv(run / "contrasts.csv", [
        {"test": t, "feature": "mean_clustering", "p": 0.2, "p_holm": 0.4}
        for t in ("uncontrolled", "covariate", "strength_matched")
    ])
    (run / "summary.json").write_text(json.dumps({
        "nbs": {"uncontrolled": {"p_fwer": 0.001}, "mean_abs_r_covariate": {"p_fwer": 0.01}},
        "p1": {"uncontrolled": {"p": 0.001}, "mean_abs_r_residual": {"p": 0.002}},
    }), encoding="utf-8")
    _, names = rf.run(run)
    assert sorted(names) == sorted(["check1_vs_shuffled_signals.png",
                                    "check2_vs_rewired_graphs.png", "contrasts_table.png"])

    win = tmp_path / "win"
    win.mkdir()
    groups = ["failure_first", "regrasp_first", "normal", "normal", "normal"]
    write_csv(win / "windows.csv", [
        {"group": g, "unit": u, "n_frames": 200, "mean_similarity": 0.1}
        for g, u in zip(groups, ["1", "1", "2", "3", "4"], strict=True)
    ])
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 8))
    np.save(win / "similarity_matrix.npy", np.corrcoef(a))
    _, names = rf.run(win)
    assert names == ["window_map.png"]
