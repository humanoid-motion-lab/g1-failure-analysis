"""Graph-feature functions on small synthetic graphs (SYNTHETIC_FIXTURE)."""

import numpy as np
import pytest

from g1_failure.graph import graph_features as gf


def star(n):
    w = np.zeros((n, n))
    w[0, 1:] = w[1:, 0] = 1.0
    return w


def test_betweenness_path_and_star():
    path = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
    _, bc = gf.paths(path)
    assert bc == pytest.approx([0, 1, 0])
    _, bc = gf.paths(star(5))
    assert bc[0] == pytest.approx(1.0) and bc[1:] == pytest.approx(0.0)


def test_betweenness_ties_split_between_equal_paths():
    # square 0-1-2-3-0: the pair (0, 2) has two shortest paths, through 1 and through 3
    w = np.zeros((4, 4))
    for i, j in ((0, 1), (1, 2), (2, 3), (3, 0)):
        w[i, j] = w[j, i] = 1.0
    _, bc = gf.paths(w)
    assert bc == pytest.approx([1 / 6] * 4)  # 0.5 + 0.5 pair shares / 3


def test_weighted_paths_use_inverse_weight():
    # strong 0-1-2 chain (weights 1) beats a weak direct 0-2 edge (weight 0.1: length 10)
    w = np.array([[0, 1, 0.1], [1, 0, 1], [0.1, 1, 0]], float)
    dist, bc = gf.paths(w)
    assert dist[0, 2] == pytest.approx(2.0) and bc[1] == pytest.approx(1.0)


def test_clustering_efficiency_complete_and_star():
    full = np.ones((5, 5)) - np.eye(5)
    assert gf.clustering(full) == pytest.approx(1.0)
    assert gf.efficiency(gf.paths(full)[0]) == pytest.approx(1.0)
    assert gf.clustering(star(5)) == pytest.approx(0.0)


def test_communities_find_two_cliques_and_ari():
    w = np.zeros((8, 8))
    w[:4, :4] = 1.0
    w[4:, 4:] = 1.0
    w[3, 4] = w[4, 3] = 0.1
    np.fill_diagonal(w, 0.0)
    labels = gf.communities(w)
    truth = [0] * 4 + [1] * 4
    assert labels.max() == 1 and gf.adjusted_rand(labels, truth) == pytest.approx(1.0)
    assert gf.modularity_q(w, labels) > 0.4
    assert gf.adjusted_rand([0, 0, 1, 1], [1, 1, 0, 0]) == pytest.approx(1.0)


def test_participation_and_binarize():
    w = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]], float)
    assert gf.participation(w, ["a", "a", "b"])[0] == pytest.approx(0.5)
    r = np.array([[1, 0.9, 0.1], [0.9, 1, -0.5], [0.1, -0.5, 1]])
    b = gf.binarize(gf.weights(r), 1 / 3)
    assert b[0, 1] == 1 and b[1, 2] == 0 and b.sum() == 2


def test_window_features_keys_and_template_distance():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 6))
    r = np.corrcoef(x, rowvar=False)
    joints = [f"j{k}" for k in range(6)]
    out = gf.window_features(r, joints, ["a"] * 3 + ["b"] * 3, gf.fisher_z(r))
    assert set(gf.GLOBAL_FEATURES) <= set(out)
    assert out["template_distance"] == pytest.approx(0.0)
    assert sum(k.startswith("betweenness:") for k in out) == 6


def test_nbs_paired_finds_a_changed_triangle():
    rng = np.random.default_rng(1)
    n_nodes, units = 6, 15
    iu = np.triu_indices(n_nodes, k=1)
    d = 0.3 * rng.standard_normal((units, len(iu[0])))
    tri = [k for k, (i, j) in enumerate(zip(*iu, strict=True)) if i < 3 and j < 3]
    d[:, tri] += 1.0
    res = gf.nbs_paired(d, n_nodes, 3.0, 199, 0)
    top = res["components"][0]
    assert {(0, 1), (0, 2), (1, 2)} <= set(top["edges"]) and top["p_fwer"] < 0.05


def test_nbs_stratified_runs_and_detects_effect():
    rng = np.random.default_rng(2)
    n_nodes = 5
    pairs = len(np.triu_indices(n_nodes, k=1)[0])
    strata = np.repeat(["a", "b"], 20)
    is_fail = np.tile(np.r_[np.zeros(10), np.ones(10)], 2).astype(bool)
    x = rng.standard_normal((40, pairs)) + np.repeat([0.0, 4.0], 20)[:, None]
    x[is_fail, :2] += 2.0  # edges (0,1) and (0,2): one component of 2 edges
    res = gf.nbs_stratified(x, is_fail, strata, n_nodes, 3.0, 199, 0)
    assert res["components"][0]["size"] >= 2 and res["components"][0]["p_fwer"] < 0.05


def test_graph_feature_configs_are_schema_valid_and_v2_extends_v1():
    import json
    from pathlib import Path

    from g1_failure.validation import validate

    root = Path(__file__).resolve().parents[1] / "configs"
    v1 = json.loads((root / "a04_graph_features_exploratory.json").read_text("utf-8"))
    v2 = json.loads((root / "a04_graph_features_exploratory_v2.json").read_text("utf-8"))
    for c in (v1, v2):
        validate("graph-features-config", c)
    assert v2["extended_sensitivity"] is True and "extended_sensitivity" not in v1
    for key in ("base_configs", "features", "nbs", "gexf"):
        assert v1[key] == v2[key]
