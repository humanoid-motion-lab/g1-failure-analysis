"""Cause-feature helpers on SYNTHETIC_FIXTURE arrays only."""

import json
from pathlib import Path

import numpy as np

from g1_failure.causes import features as ft
from g1_failure.validation import validate

FPS = 50


def test_hold_mask_counts_from_latest_edge():
    closed = np.array([0] * 10 + [1] * 120 + [0] * 5 + [1] * 60, bool)
    mask = ft.hold_mask(closed, FPS, 1.0)
    assert mask[:60].sum() == 0
    assert mask[60:130].all() and not mask[130:135].any()
    assert mask[135:].sum() == 10  # second run: 60 frames, hold from frame 50
    limited = ft.hold_mask(closed, FPS, 1.0, 0.5)
    assert limited.sum() == 25 + 10


def synthetic(n=200, residual=0.05):
    position = np.zeros((n, 5))
    target = np.zeros((n, 5))
    closed = np.zeros(n, bool)
    closed[50:] = True
    target[:, :3] = 1.0
    position[:, :3] = 1.0 - residual
    gravity = np.tile([0.0, 0.0, -1.0], (n, 1))
    return {
        "position": position,
        "target": target,
        "closed": closed,
        "exceeds": np.zeros((n, 5), bool),
        "eef_z": np.linspace(0.1, 0.3, n),
        "gravity": gravity,
        "stream_mode": np.ones(n, int),
        "fingers": [0, 1, 2],
        "wrist_roll": 3,
        "wrist_pitch": 4,
    }


def test_window_features_residual_and_close_point():
    f = ft.window_features(synthetic(residual=0.07), 0, 200, FPS, 1.0)
    assert f["close_edges"] == 1 and f["open_edges"] == 0
    assert abs(f["F1_finger_residual_hold"] - 0.07) < 1e-9
    assert abs(f["F4_tilt_close_deg"]) < 1e-6
    assert f["modes"] == [1]


def test_window_without_closure_has_no_close_features():
    arrays = synthetic()
    f = ft.window_features(arrays, 0, 40, FPS, 1.0)
    assert "F1_finger_residual_hold" not in f and "F3_wrist_z_close" not in f


def test_sign_test_one_sided():
    result = ft.sign_test([(0.01, 0.07)] * 6)
    assert result["positive"] == 6 and abs(result["p"] - 1 / 64) < 1e-12
    tied = ft.sign_test([(0.05, 0.05), (0.01, 0.02)])
    assert tied["ties"] == 1 and tied["n"] == 1


def test_frozen_config_validates():
    config = json.loads(Path("configs/causes/cause_features_v1.json").read_text(encoding="utf-8"))
    validate("cause-features-config", config)
    assert len(config["exploratory_clips"]) == 25
