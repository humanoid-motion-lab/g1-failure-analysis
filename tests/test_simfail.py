"""SYNTHETIC_FIXTURE tests for synthetic-failure labels, sampling and penalty calibration.
No simulator or model files are needed: every series below is hand-made."""

import json
from pathlib import Path

import numpy as np
import pytest

from g1_failure.simfail import calibrate, generate, labels
from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]
PHASES = [
    ("settle", 10),
    ("squeeze", 20),
    ("lift", 20),
    ("hold", 40),
    ("lower", 10),
    ("release", 10),
]
REST_Z, LIFT = 0.78, 0.15


def fixture_series(kind):
    """SYNTHETIC_FIXTURE: one grasp run with an injected outcome."""
    ph = np.array([p for p, n in PHASES for _ in range(n)])
    n = len(ph)
    up = np.isin(ph, ["lift", "hold"])
    box_z = np.full(n, REST_Z)
    box_z[up] = REST_Z + LIFT
    f_l, f_r = np.zeros(n), np.zeros(n)
    f_l[np.isin(ph, ["squeeze", "lift", "hold", "lower"])] = 10.0
    f_r[:] = f_l
    pelvis, tilt, box_tilt = np.full(n, 0.75), np.full(n, 1.0), np.zeros(n)
    hold = np.where(ph == "hold")[0]
    if kind == "no_contact":
        f_l[:] = f_r[:] = 0.0
        box_z[:] = REST_Z
    elif kind == "drop":
        box_z[hold[10] :] = REST_Z
        f_l[hold[10] :] = f_r[hold[10] :] = 0.0
    elif kind == "fall":
        pelvis[hold[5] :] = 0.3
    elif kind == "one_hand":
        f_l[hold[0] :] = 0.0
        box_z[hold[30] :] = REST_Z
    return {
        "phase": ph,
        "box_z": box_z,
        "f_L": f_l,
        "f_R": f_r,
        "pelvis_z": pelvis,
        "tilt": tilt,
        "box_tilt": box_tilt,
    }


@pytest.mark.parametrize(
    "kind, expected",
    [
        ("success", "SUCCESS"),
        ("no_contact", "NO_CONTACT"),
        ("drop", "DROP"),
        ("fall", "FALL"),
        ("one_hand", "ONE_HAND"),
    ],
)
def test_label_priorities(kind, expected):
    primary, events = labels.label(fixture_series(kind), REST_Z, LIFT)
    assert primary == expected
    if expected != "SUCCESS":
        assert expected in events


def test_events_after_release_are_ignored():
    s = fixture_series("success")
    s["box_tilt"][s["phase"] == "release"] = 90.0
    assert labels.label(s, REST_Z, LIFT) == ("SUCCESS", {})


def test_draw_specs_are_deterministic():
    spec = {
        "a": {"uniform": [0, 1]},
        "b": {"choice": ["x", "y"]},
        "c": {"signed_uniform": [1, 2]},
        "d": {"unit_vector_2d": True},
        "e": [{"uniform": [0, 1]}, 0.5],
    }
    one = {k: generate.draw(v, np.random.default_rng(3)) for k, v in spec.items()}
    two = {k: generate.draw(v, np.random.default_rng(3)) for k, v in spec.items()}
    assert one == two
    assert 1 <= abs(one["c"]) <= 2 and abs(np.hypot(*one["d"]) - 1) < 1e-9 and one["e"][1] == 0.5
    with pytest.raises(ValueError):
        generate.draw({"bogus": 1}, np.random.default_rng(0))


def test_generation_config_validates_and_samples_every_family():
    config = json.loads((ROOT / "configs" / "sim_box_squeeze.json").read_text())
    validate("sim-failure-config", config)
    for fam in config["families"]:
        p = generate.sample(config, fam, 7)
        assert set(config["task"]) <= set(p) and p["seed"] == 7


def calib_arrays(kind):
    """SYNTHETIC_FIXTURE: arrays in the generator's npz layout."""
    ph = np.array([p for p, n in PHASES for _ in range(n)])
    n = len(ph)
    up = np.isin(ph, ["squeeze", "lift", "hold", "lower"])
    arm_target, arm_q = np.zeros((n, 14)), np.zeros((n, 14))
    arm_target[up, 1] = 0.2  # loaded arms: target - measured residual of 0.2 rad
    arm_target[up, 8] = 0.2
    palm = np.zeros((n, 3))
    palm[:, 2] = 0.8
    box = np.zeros((n, 3))
    box[:, 2] = 0.8
    f = np.where(up, 10.0, 0.0)
    a = {
        "phase": ph,
        "arm_target": arm_target,
        "arm_q": arm_q,
        "palm_L": palm.copy(),
        "palm_R": palm.copy(),
        "box_pos": box,
        "tilt": np.full(n, 1.0),
        "f_L": f.copy(),
        "f_R": f.copy(),
    }
    hold = np.where(ph == "hold")[0]
    if kind == "one_hand":
        a["arm_target"][hold[0] :, 1] = 0.0
        a["f_L"][hold[0] :] = 0.0
        a["box_pos"][hold[5] :, 2] = 0.7
    return a


CAL = {
    "low_pct": 1,
    "high_pct": 99,
    "sustain_steps": 5,
    "tilt_sustain_steps": 3,
    "squeeze_end_steps": 5,
    "contact_force_factor": 0.5,
    "slip_fixed_m": 0.02,
}


def test_detection_on_fixture():
    rng = np.random.default_rng(0)
    succ = []
    for _ in range(6):
        a = calib_arrays("success")
        a["arm_target"][:, [1, 8]] += rng.normal(0, 0.005, (len(a["phase"]), 2)) * (
            a["arm_target"][:, [1, 8]] > 0
        )
        succ.append(calibrate.series(a))
    t = calibrate.thresholds(succ, CAL)
    ok = calibrate.detect(calibrate.series(calib_arrays("success")), t, CAL)
    bad = calibrate.detect(calibrate.series(calib_arrays("one_hand")), t, CAL)
    assert all(v is None for k, v in ok.items() if k != "R5_body_tilt")
    for k in ("R1_object_slip_in_hand", "R2_hand_contact_loss", "R3_load_loss_arm_residual"):
        assert bad[k] is not None
    assert bad["R4_empty_grasp_residual"] is None
    assert t["slip_m"] == -0.02


def test_calibration_config_validates():
    path = ROOT / "configs" / "sim_penalty_calibration.json"
    config = json.loads(path.read_text())
    validate("sim-penalty-calibration-config", config)
    assert config["slip_fixed_m"] > 0 and len(config["candidates"]) >= 5
