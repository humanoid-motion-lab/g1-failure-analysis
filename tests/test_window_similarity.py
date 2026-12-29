"""Window-similarity functions on synthetic windows (SYNTHETIC_FIXTURE)."""

import json
from pathlib import Path

import numpy as np
import pytest

from g1_failure.graph import window_similarity as ws
from g1_failure.validation import validate


def make_windows(seed, n_ep, state_effect, episode_effect, n=8):
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=(200, n))
    fail_pattern = rng.normal(size=(200, n))
    rs = []
    for _ in range(n_ep):
        ep = rng.normal(size=(200, n))
        for state in (1.0, 0.0):
            x = rng.normal(size=(200, n)) + shared + episode_effect * ep
            x = x + state_effect * state * fail_pattern
            rs.append(np.corrcoef(x, rowvar=False))
    return rs


def test_similarity_matrix_is_symmetric_with_unit_diagonal_and_skips_nan():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(5, 40))
    z[0, :3] = np.nan
    s = ws.similarity_matrix(z, min_pairs=30)
    assert np.allclose(s, s.T) and np.allclose(np.diag(s), 1.0)
    m = np.isfinite(z[0]) & np.isfinite(z[1])
    assert s[0, 1] == pytest.approx(np.corrcoef(z[0, m], z[1, m])[0, 1])
    assert np.isnan(ws.similarity_matrix(z, min_pairs=39)[0, 1])


@pytest.mark.parametrize(
    ("state", "episode", "p1_small", "p2_small"),
    [(2.0, 0.0, True, False), (0.0, 2.0, False, True)],
)
def test_paired_state_test_separates_state_and_episode_signal(state, episode, p1_small, p2_small):
    rs = make_windows(3, 10, state, episode)
    s = ws.similarity_matrix(ws.z_vectors(rs), min_pairs=10)
    f_idx, r_idx = list(range(0, 20, 2)), list(range(1, 20, 2))
    out = ws.paired_state_test(s, f_idx, r_idx, 500, 0)
    assert (out["p_p1"] < 0.05) == p1_small
    assert (out["p_p2"] < 0.05) == p2_small


def test_stratified_and_signature_tests_detect_planted_structure():
    rng = np.random.default_rng(5)
    n = 30
    is_fail = np.array([i % 2 == 0 for i in range(n)])
    fam = np.array(["a"] * 15 + ["b"] * 15)
    s = 0.2 + 0.01 * rng.normal(size=(n, n))
    s = (s + s.T) / 2
    s[np.ix_(is_fail, is_fail)] += 0.2
    np.fill_diagonal(s, 1.0)
    assert ws.stratified_label_test(s, is_fail, fam, 500, 0)["p"] < 0.05
    sig = ws.group_signature_test(s, fam, 500, 0)
    assert sig["p"] > 0.05


def test_two_group_test_and_holm():
    s = np.full((6, 6), 0.1)
    s[:3, :3] = 0.9
    np.fill_diagonal(s, 1.0)
    out = ws.two_group_test(s, ["a"] * 3 + ["b"] * 3, "a", "b", 200, 0)
    assert out["difference"] == pytest.approx(0.8)
    assert ws.holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert ws.holm([0.04, 0.01]) == pytest.approx([0.04, 0.02])


def test_knn_mds_and_spearman():
    s = np.array([[1, 0.9, 0.1, 0.0], [0.9, 1, 0.2, 0.1], [0.1, 0.2, 1, 0.8], [0.0, 0.1, 0.8, 1]])
    e = ws.knn_edges(s, 1)
    assert set(e) == {(0, 1), (2, 3)}
    assert ws.same_group_fraction(e, ["x", "x", "y", "y"]) == 1.0
    xy = ws.classical_mds(s, 500.0)
    assert np.max(np.hypot(xy[:, 0], xy[:, 1])) == pytest.approx(500.0)
    assert np.hypot(*(xy[0] - xy[1])) < np.hypot(*(xy[0] - xy[2]))
    assert np.allclose(xy, ws.classical_mds(s, 500.0))
    assert ws.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)


def test_config_is_schema_valid_and_pins_the_graph_feature_bases():
    root = Path(__file__).resolve().parents[1] / "configs"
    c = json.loads((root / "a04_window_similarity_exploratory.json").read_text("utf-8"))
    validate("window-similarity-config", c)
    gf = json.loads((root / "a04_graph_features_exploratory_v2.json").read_text("utf-8"))
    assert c["base_configs"] == gf["base_configs"]
