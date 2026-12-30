"""SYNTHETIC_FIXTURE: pure helpers of the stage-0 replay gate and its frozen config."""

import json
from pathlib import Path

import numpy as np
import pytest

from g1_failure.simfail import replay_stage0 as rs
from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_config_validates():
    c = json.loads((ROOT / "configs/real_action_replay_stage0.json").read_text(encoding="utf-8"))
    validate("real-action-replay-stage0-config", c)
    assert set(c["methods"]) == set(rs.METHODS)
    assert c["gate"]["max_m"] == 0.03 and c["sources"]["n"] == 10 and c["pelvis"] == "fixed"


def test_select_sources_is_seeded_and_skips_flags():
    ref = list(range(1, 31))
    flags = {"3": ["multi_close_edge"], "4": ["other"]}
    a = rs.select_sources(ref, flags, ["multi_close_edge"], 10, 7)
    assert a == rs.select_sources(ref, flags, ["multi_close_edge"], 10, 7)
    assert 3 not in a and len(a) == 10 and a == sorted(a)
    with pytest.raises(ValueError):
        rs.select_sources([1, 2], {}, [], 3, 0)


def test_name_index_maps_by_name_not_order():
    data = ["a", "hand_index", "hand_thumb"]
    model = ["a", "hand_thumb", "hand_index"]
    idx = rs.name_index(data, model)
    v = np.array([10, 20, 30])
    assert list(v[idx]) == [10, 30, 20]
    with pytest.raises(ValueError):
        rs.name_index(["a"], ["b"])


def test_gate_and_rmse():
    assert rs.gate_verdict([0.01, 0.02, 0.05], 0.03)["pass"] is True
    assert rs.gate_verdict([0.04, 0.02, 0.05], 0.03)["pass"] is False
    assert np.allclose(rs.rmse(np.zeros((4, 2)), np.ones((4, 2))), [1, 1])


def test_close_frame_picks_longest_edge_in_window():
    h = np.zeros((40, 7))
    h[5:8, 1] = 1  # short closure
    h[12:30, 1] = 1  # long closure
    h[35:39, 1] = 1  # outside the window
    assert rs.close_frame(h, 0, 32, 2) == 12
    assert rs.close_frame(np.zeros((10, 7)), 0, 10, 2) is None
