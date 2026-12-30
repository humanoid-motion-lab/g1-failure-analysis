"""A07 stage-1 helpers on synthetic inputs (SYNTHETIC_FIXTURE)."""

import json
from pathlib import Path

import numpy as np
import pytest

from g1_failure.graph import graph_null_checks as gnc
from g1_failure.graph import motion_coordination as mc
from g1_failure.validation import validate

ROOT = Path(__file__).parents[1]
CFG = ROOT / "configs" / "a07_motion_coordination_stage1.json"


def test_config_validates_and_matches_the_base():
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    validate("motion-coordination-config", cfg)
    base = json.loads(
        (ROOT / "configs" / "a04_failure_relations_exploratory.json").read_text(encoding="utf-8")
    )
    assert sorted(cfg["cohort"]["exclude_episodes"]) == sorted(base["normal"]["exclude_episodes"])
    assert cfg["signal"]["kind"] == "joint_velocity"
    assert "NOT the tracking deviation" in cfg["description"]
    assert len(cfg["triangles"]["tau_sensitivity"]) >= 2
    assert cfg["triangles"]["tau_primary"] not in cfg["triangles"]["tau_sensitivity"]
    assert cfg["verdict"]["effect_min"] > 0 and cfg["verdict"]["half_effect_min"] > 0
    assert len(cfg["phases"]["keys"]) == len(cfg["phases"]["expected_tasks"]) == 5


def test_joint_velocity_of_a_ramp_and_with_a_frame_gap():
    frame = np.array([0, 1, 2, 3, 5, 6])
    pos = np.stack([frame * 0.02, np.full(6, 1.0)], axis=1)
    v = mc.joint_velocity(pos, frame, 50)
    assert np.allclose(v[:, 0], 1.0) and np.allclose(v[:, 1], 0.0)


def test_phase_edges_and_window_variants():
    spans = mc.phase_edges([1.0, 2.0, 2.5, 4.0], 0, 299, 50)
    assert spans == [(0, 50), (50, 100), (100, 125), (125, 200), (200, 300)]
    with pytest.raises(ValueError):
        mc.phase_edges([2.0, 1.0, 2.5, 4.0], 0, 299, 50)
    f = np.arange(300)
    assert mc.window_mask(f, 125, 200, "full", 50).sum() == 75
    assert np.flatnonzero(mc.window_mask(f, 125, 200, "trim", 50, trim_s=0.2))[
        [0, -1]
    ].tolist() == [
        135,
        189,
    ]
    eq = mc.window_mask(f, 100, 300, "equal", 50, length_s=1.0)
    assert eq.sum() == 50 and np.flatnonzero(eq)[0] == 175
    assert mc.window_mask(f, 100, 125, "equal", 50, length_s=1.0).sum() == 0


def test_static_columns():
    v = np.stack([np.sin(np.arange(100)), np.full(100, 0.3), np.r_[np.nan, np.ones(99)]], axis=1)
    assert mc.static_columns(v, 1e-3).tolist() == [False, True, True]


def test_group_graph_min_fraction():
    z = np.zeros((5, 3, 3))
    z[:, 0, 1] = z[:, 1, 0] = 0.5
    z[:2, 0, 2] = z[:2, 2, 0] = np.nan  # 3 of 5 finite
    r, count, valid = mc.group_graph(z, 0.8)
    assert np.isclose(r[0, 1], np.tanh(0.5)) and count[0, 2] == 3
    assert np.isnan(r[0, 2]) and not valid[0, 2] and r[0, 0] == 1.0


def test_batch_surrogates_match_the_a04_method_and_keep_spectra():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((128, 4))
    x[:, 2] = np.nan
    a = mc.batch_phase_surrogates(x, np.random.default_rng(5), 1)[0]
    b = gnc.phase_surrogate(x, np.random.default_rng(5))
    assert np.allclose(a, b, equal_nan=True)
    many = mc.batch_phase_surrogates(x, np.random.default_rng(6), 3)
    amp = np.abs(np.fft.rfft(x[:, [0, 1, 3]], axis=0))
    for s in many:
        assert np.allclose(np.abs(np.fft.rfft(s[:, [0, 1, 3]], axis=0)), amp)
        assert np.all(np.isnan(s[:, 2]))


def test_batch_pearson_equals_corrcoef():
    rng = np.random.default_rng(1)
    xs = rng.standard_normal((3, 60, 4))
    xs[:, :, 3] = np.nan
    r = mc.batch_pearson(xs)
    for i in range(3):
        assert np.allclose(r[i, :3, :3], np.corrcoef(xs[i, :, :3].T))
    assert np.all(np.isnan(r[:, 3, :3]))


def _signed(n, edges):
    r = np.eye(n)
    for (i, j), v in edges.items():
        r[i, j] = r[j, i] = v
    return r


def test_triangle_types_and_balance():
    tri = mc.triangle_index(4)
    # 0-1-2: +++ ; 0-1-3: + - - ; 0-2-3: + - - ; 1-2-3: + - -  (3 is opposite to 0, 1, 2)
    r = _signed(
        4, {(0, 1): 0.6, (1, 2): 0.5, (0, 2): 0.4, (0, 3): -0.5, (1, 3): -0.6, (2, 3): -0.4}
    )
    c = mc.triangles(r, 0.3, tri)
    assert (c["+++"], c["+--"], c["++-"], c["---"], c["total"]) == (1, 3, 0, 0, 4)
    assert c["balance"] == 1.0
    r2 = _signed(3, {(0, 1): 0.6, (1, 2): 0.5, (0, 2): -0.4})
    assert mc.triangles(r2, 0.3, mc.triangle_index(3))["++-"] == 1
    r3 = _signed(3, {(0, 1): -0.6, (1, 2): -0.5, (0, 2): -0.4})
    c3 = mc.triangles(r3, 0.3, mc.triangle_index(3))
    assert c3["---"] == 1 and c3["balance"] == 0.0
    assert mc.triangles(r3, 0.45, mc.triangle_index(3))["total"] == 0
    assert mc.triangles(r3, 0.45, mc.triangle_index(3))["balance"] is None


def test_spectrum_rotation_gives_a_correlation_matrix_with_nan_rows_kept():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((200, 6))
    x[:, 1] += x[:, 0]
    r = np.corrcoef(x.T)
    r[5, :] = r[:, 5] = np.nan
    r[5, 5] = 1.0
    m = mc.spectrum_rotation(r, np.random.default_rng(3))
    sub = m[:5, :5]
    assert np.allclose(np.diag(sub), 1.0) and np.allclose(sub, sub.T)
    assert np.linalg.eigvalsh(sub).min() > -1e-9
    assert np.all(np.isnan(m[5, :5]))


def test_sign_shuffle_keeps_sizes_and_sign_counts():
    r = _signed(4, {(0, 1): 0.6, (1, 2): 0.5, (0, 2): -0.4, (0, 3): 0.1, (1, 3): -0.6, (2, 3): 0.2})
    s = mc.sign_shuffle(r, 0.3, np.random.default_rng(4))
    iu = np.triu_indices(4, 1)
    assert np.allclose(np.abs(s[iu]), np.abs(r[iu]))
    kept = np.abs(r[iu]) >= 0.3
    assert sorted(np.sign(s[iu][kept])) == sorted(np.sign(r[iu][kept]))
    assert np.allclose(s[iu][~kept], r[iu][~kept])


def test_stable_triangles_need_both_halves_and_the_surrogate_level():
    tri = mc.triangle_index(3)
    full = _signed(3, {(0, 1): 0.6, (1, 2): 0.5, (0, 2): 0.4})
    h1 = _signed(3, {(0, 1): 0.6, (1, 2): 0.5, (0, 2): 0.45})
    h2 = _signed(3, {(0, 1): 0.6, (1, 2): 0.5, (0, 2): 0.35})
    rows, codes = mc.stable_triangles(full, h1, h2, 0.1, 0.1, 0.3, tri)
    assert len(rows) == 1 and mc.TYPES[codes[0]] == "+++"
    assert len(mc.stable_triangles(full, h1, h2, 0.1, 0.4, 0.3, tri)[0]) == 0  # level of half 2
    flip = _signed(3, {(0, 1): 0.6, (1, 2): 0.5, (0, 2): -0.35})
    assert len(mc.stable_triangles(full, h1, flip, 0.1, 0.1, 0.3, tri)[0]) == 0


def _stats(balance=0.95, rot=0.7, halves=(0.9, 0.9), total=50, surr=2, stable=3, sens=0.9):
    return {
        "n_windows": 64,
        "full": {"total": total, "balance": balance},
        "surrogate_total_q95": surr,
        "rot_median": rot,
        "rot_lo": rot - 0.1,
        "rot_hi": rot + 0.1,
        "halves": [{"total": 40, "balance": h, "rot_median": rot} for h in halves],
        "n_stable": stable,
        "tau_sensitivity": [{"total": 80, "balance": sens, "rot_median": rot}],
    }


def test_decide_rules():
    vc = {"effect_min": 0.10, "half_effect_min": 0.05}
    assert mc.decide(_stats(), vc, 20, 10)[0] == "COORDINATION_STRUCTURE_TENTATIVE"
    # effect floor: outside the band (0.81 > 0.80) but effect 0.08 < 0.10
    assert mc.decide(_stats(balance=0.81, rot=0.73), vc, 20, 10)[0] == "NOT_DISTINGUISHED"
    assert mc.decide(_stats(halves=(0.9, 0.72)), vc, 20, 10)[0] == "NOT_DISTINGUISHED"
    assert mc.decide(_stats(surr=60), vc, 20, 10)[0] == "NOT_DISTINGUISHED"
    assert mc.decide(_stats(stable=0), vc, 20, 10)[0] == "NOT_DISTINGUISHED"
    assert mc.decide(_stats(sens=0.6), vc, 20, 10)[0] == "NOT_DISTINGUISHED"
    assert mc.decide(_stats(total=5), vc, 20, 10)[0] == "UNDETERMINED"
    low = _stats(balance=0.4, rot=0.7, halves=(0.5, 0.5), sens=0.5)
    assert mc.decide(low, vc, 20, 10)[0] == "IMBALANCE_TENTATIVE"
