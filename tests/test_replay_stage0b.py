"""SYNTHETIC_FIXTURE: pure helpers of the stage-0b fall gate and its frozen config."""

import json
from pathlib import Path

import numpy as np

from g1_failure.simfail import replay_stage0b as rb
from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_config_validates_and_pins_stage0():
    c = json.loads((ROOT / "configs/real_action_replay_stage0b.json").read_text(encoding="utf-8"))
    validate("real-action-replay-stage0b-config", c)
    assert set(c["methods"]) == set(rb.METHODS)
    assert c["gate"]["min_standing"] == 9
    assert c["stage0_config"]["path"] == "configs/real_action_replay_stage0.json"


def test_fall_frame_needs_a_sustained_run():
    bad = [0, 1, 1, 0, 1, 1, 1, 1, 1, 0]
    z = np.full(10, 0.7)
    assert rb.fall_frame(bad, z, 0.3, 5) == 4
    assert rb.fall_frame(bad, z, 0.3, 6) is None
    z[7:] = 0.2
    assert rb.fall_frame(np.zeros(10), z, 0.3, 3) == 7


def test_quat_aligning_rotates_vector_onto_target():
    v = np.array([0.3, -0.2, 0.9])
    w, x, y, z = rb.quat_aligning(v)
    r = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    assert np.allclose(r @ (v / np.linalg.norm(v)), [0, 0, 1])
    assert np.allclose(rb.quat_aligning([0, 0, 1]), [1, 0, 0, 0])


def test_gate_count():
    assert rb.gate_count([False] * 9 + [True], 9) == {"standing": 9, "n": 10, "pass": True}
    assert rb.gate_count([False] * 8 + [True] * 2, 9)["pass"] is False
