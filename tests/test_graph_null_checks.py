"""Null-model and mean |r| check helpers on synthetic inputs (SYNTHETIC_FIXTURE)."""

import json
from pathlib import Path

import numpy as np
import pytest

from g1_failure.graph import graph_features as gf
from g1_failure.graph import graph_null_checks as gnc
from g1_failure.validation import validate


def test_phase_surrogate_keeps_spectrum_and_removes_cross_correlation():
    rng = np.random.default_rng(0)
    n = 400
    common = np.cumsum(rng.standard_normal(n))
    x = np.column_stack([common + 0.1 * rng.standard_normal(n) for _ in range(4)])
    x -= x.mean(axis=0)
    x[:, 3] = np.nan
    s = gnc.phase_surrogate(x, rng)
    assert np.all(np.isnan(s[:, 3]))
    amp = np.abs(np.fft.rfft(x[:, :3], axis=0))
    amp_s = np.abs(np.fft.rfft(s[:, :3], axis=0))
    assert np.allclose(amp, amp_s, atol=1e-8)
    assert np.corrcoef(x[:, :3].T)[0, 1] > 0.9
    # over many surrogates the cross-correlation averages out
    rs = [np.corrcoef(gnc.phase_surrogate(x, rng)[:, :2].T)[0, 1] for _ in range(200)]
    assert abs(np.mean(rs)) < 0.1


def test_features_from_w_match_window_features():
    rng = np.random.default_rng(1)
    r = np.corrcoef(rng.standard_normal((300, 12)).T)
    labels = [k // 4 for k in range(12)]
    full = gf.window_features(r, list(range(12)), labels, None)
    part = gnc.features_from_w(gf.weights(r), labels)
    for k, v in part.items():
        assert v == pytest.approx(full[k])
    m = gnc.metrics_from_r(r, labels, gf.fisher_z(r))
    assert m[gnc.METRICS.index("template_distance")] == pytest.approx(0.0)
    assert m[gnc.METRICS.index("mean_abs_r")] == pytest.approx(gnc.mean_abs_r(r))


def test_strength_null_keeps_strengths_and_bounds():
    rng = np.random.default_rng(2)
    w = gf.weights(np.corrcoef(rng.standard_normal((200, 10)).T))
    w[3, :] = w[:, 3] = 0.0  # an isolated node stays isolated
    nulls = gnc.strength_null(w, 8, 2000, rng)
    assert nulls.shape == (8, 10, 10)
    assert np.allclose(nulls.sum(axis=2), w.sum(axis=1)[None], atol=1e-9)
    assert np.all((nulls >= 0) & (nulls <= 1))
    assert np.allclose(nulls, np.transpose(nulls, (0, 2, 1)))
    assert np.allclose(np.diagonal(nulls, axis1=1, axis2=2), 0.0)
    assert np.all(nulls[:, 3, :] == 0.0)
    iu = np.triu_indices(10, k=1)
    assert np.corrcoef(nulls[0][iu], w[iu])[0, 1] < 0.9  # weights were moved


def test_group_null_test_detects_shift():
    rng = np.random.default_rng(3)
    null = rng.standard_normal((20, 300))
    far = gnc.group_null_test(np.full(20, 2.0), null)
    near = gnc.group_null_test(null[:, 0] * 0 + null.mean(axis=1), null)
    assert far["p"] < 0.01 and far["z"] > 3
    assert near["p"] > 0.2
    d = gnc.diff_null_test(5.0, rng.standard_normal(500))
    assert d["outside_95"] and d["p"] < 0.01


def test_intercept_tests_remove_covariate_driven_difference():
    rng = np.random.default_rng(4)
    dm = rng.standard_normal(17)
    explained = 2.0 * dm  # difference fully carried by the covariate
    res = gnc.paired_intercept_test(explained, dm, 2000, 0)
    assert res["slope"] == pytest.approx(2.0)
    assert abs(res["intercept"]) < 1e-9
    shifted = 0.8 + 0.1 * rng.standard_normal(17)
    assert gnc.paired_intercept_test(shifted, dm, 2000, 0)["p"] < 0.01
    noisy = explained + 0.1 * rng.standard_normal(17)
    D = np.column_stack([noisy, shifted, rng.standard_normal(17)])
    t = gnc.intercept_t(D, dm)
    assert abs(t[0]) < 3 and t[1] > 5


def test_residual_similarity_removes_mean_abs_r_effect():
    rng = np.random.default_rng(5)
    m = rng.uniform(0.1, 0.4, 12)
    s = 0.5 * (m[:, None] + m[None, :]) + 0.01 * rng.standard_normal((12, 12))
    s = (s + s.T) / 2
    np.fill_diagonal(s, 1.0)
    res, beta = gnc.residual_similarity(s, m)
    assert beta[1] == pytest.approx(0.5, abs=0.05)
    iu = np.triu_indices(12, k=1)
    assert np.std(res[iu]) < 0.02
    assert np.all(np.isnan(np.diag(res)))


def test_config_validates():
    path = Path(__file__).parents[1] / "configs" / "a04_graph_null_checks_exploratory.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    validate("graph-null-checks-config", cfg)
    assert cfg["status"] == "EXPLORATORY_BEFORE_PROFILE_AGREEMENT"
