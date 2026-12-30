"""A07 stage-2 helpers on synthetic inputs (SYNTHETIC_FIXTURE)."""

import hashlib
import json
from pathlib import Path

import numpy as np

from g1_failure.graph import motion_coordination_stage2 as m2
from g1_failure.validation import validate

ROOT = Path(__file__).parents[1]


def test_config_validates_and_pins_existing_configs():
    cfg = json.loads((ROOT / "configs/a07_motion_coordination_stage2.json").read_text("utf-8"))
    validate("motion-coordination-stage2-config", cfg)
    for key in ("stage1_config", "stage1b_config", "interaction_config"):
        data = (ROOT / cfg[key]["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == cfg[key]["sha256"]
    assert cfg["failure_exclude_manner"] == ["INDUCED_RELEASE"]


def test_label_permutation_finds_a_shift_and_not_noise():
    rng = np.random.default_rng(1)  # SYNTHETIC_FIXTURE
    a = rng.normal(1.0, 0.3, 20)
    b = rng.normal(0.0, 0.3, 40)
    diff, p = m2.label_permutation(a, b, 999, np.random.default_rng(2))
    assert diff > 0.5 and p < 0.01
    diff, p = m2.label_permutation(b[:20], b[20:], 999, np.random.default_rng(3))
    assert p > 0.05
    assert m2.label_permutation([1.0], b, 99, rng) == (None, None)


def test_sign_flip_paired():
    d = np.full(10, 0.4) + np.random.default_rng(4).normal(0, 0.05, 10)  # SYNTHETIC_FIXTURE
    mean, p = m2.sign_flip(d, 999, np.random.default_rng(5))
    assert mean > 0.3 and p < 0.01


def test_metric_verdict_rules():
    assert m2.metric_verdict(0.01, 0.2, 0.1, [0.1, 0.3], 0.05) == m2.DIFF
    assert m2.metric_verdict(0.01, 0.05, 0.1, [0.1], 0.05) == m2.UNSTABLE  # below the floor
    assert m2.metric_verdict(0.01, 0.2, 0.1, [0.1, -0.01], 0.05) == m2.UNSTABLE  # sign flips
    assert m2.metric_verdict(0.01, 0.2, 0.1, [None], 0.05) == m2.UNSTABLE
    assert m2.metric_verdict(0.2, 0.2, 0.1, [0.1], 0.05) == m2.NONE
    assert m2.metric_verdict(None, None, 0.1, [], 0.05) == m2.NONE


def test_joint_reading_and_d_rule():
    assert m2.joint_reading(m2.DIFF, 0.2, m2.NONE, 0.01) == m2.FAILURE_RELATED
    assert m2.joint_reading(m2.DIFF, 0.2, m2.DIFF, -0.2) == m2.FAILURE_RELATED
    assert m2.joint_reading(m2.DIFF, 0.2, m2.DIFF, 0.15) == m2.SESSION_MIXED
    assert m2.joint_reading(m2.DIFF, 0.2, m2.UNSTABLE, 0.15) == m2.SESSION_MIXED
    assert m2.joint_reading(m2.NONE, 0.2, m2.NONE, 0.1) == m2.NONE
    assert m2.d_rule(m2.FAILURE_RELATED, 0.2) == m2.SUCCESS_CANDIDATE
    assert m2.d_rule(m2.FAILURE_RELATED, -0.2) == m2.STYLE_ONLY
    assert m2.d_rule(m2.SESSION_MIXED, 0.2) == m2.STYLE_ONLY
    assert m2.d_rule(m2.NONE, None) == m2.STYLE_ONLY


def test_first_frames_and_descriptive_shares():
    mask = np.array([False, True, True, False, True, True])
    out = m2.first_frames(mask, 3)
    assert out.tolist() == [False, True, True, False, True, False]
    assert m2.first_frames(mask, 5) is None
    assert m2.first_frames(mask, None) is mask
    assert m2.exceed_share([0.1, 0.5, None], 0.3) == 0.5
    v = list(np.linspace(0, 1, 40))  # SYNTHETIC_FIXTURE
    fa = m2.loo_false_alarm(v, 0.95)
    assert 0 < fa <= 0.1
    assert m2.in_range(2.0, 1.46, 4.82) and not m2.in_range(None, 0, 1)
