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


def normal_fixture(load_loss=False, empty=False):
    """SYNTHETIC_FIXTURE: one real-format normal episode (43 joints, 50 fps, 4 phase bounds)."""
    from g1_failure.simfail import real_normal as rn

    n = 600
    state = np.zeros((n, 43))
    target = np.zeros((n, 43))
    hand = np.zeros((n, 7))
    hand[150:450] = 0.5  # left hand closed 3.0-9.0 s
    target[:, 15] = 0.1  # loaded arm: 0.1 rad residual
    target[150:450, 22] = 0.4  # fingers blocked by the object
    if load_loss:
        target[300:, 15] = 0.0
    if empty:
        target[150:450, 22] = 0.0
    grav = np.tile([0.0, 0.0, -1.0], (n, 1))
    table = {
        "observation.state": list(state),
        "action.wbc": list(target),
        "observation.projected_gravity": list(grav),
        "teleop.left_hand_joints": list(hand),
        "teleop.stream_mode": [[1]] * n,
    }
    c = json.loads((ROOT / "configs" / "penalty_trash_normal.json").read_text())
    return rn.features(rn.episode_series(table, [2.0, 6.0, 8.0, 10.0], c), c), c


def test_normal_recalibration_fixture():
    from g1_failure.simfail import real_normal as rn

    ok, c = normal_fixture()
    validate("penalty-normal-recalibration-config", c)
    t = rn.fit([ok, normal_fixture()[0]], c, [1])
    assert abs(ok["hold_s"] - 6.0) < 1e-9 and ok["n_edges"] == 1
    t["R3_load_loss_arm_residual"]["all"] = 0.05
    t["R4_empty_grasp_residual"]["all"] = 0.2
    fired_ok = rn.fires(ok, t, c)
    assert not fired_ok["R3_load_loss_arm_residual"] and not fired_ok["R4_empty_grasp_residual"]
    assert rn.fires(normal_fixture(load_loss=True)[0], t, c)["R3_load_loss_arm_residual"]
    assert rn.fires(normal_fixture(empty=True)[0], t, c)["R4_empty_grasp_residual"]
    assert (
        abs(rn.tilt_deg(np.array([[0.0, np.sin(0.3), -np.cos(0.3)]]))[0] - np.degrees(0.3)) < 1e-6
    )


def test_reference_exclude_restricts_reference_only():
    from g1_failure.simfail import real_normal as rn

    split = {"reference": [1, 2, 3, 4], "confirm": [9], "forbidden_range": [81, 117]}
    assert rn.restrict_reference(split, {}) is split
    out = rn.restrict_reference(split, {"reference_exclude": {"episodes": [2, 4], "reason": "x"}})
    assert out["reference"] == [1, 3] and out["confirm"] == [9]
    assert split["reference"] == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="not in the reference role"):
        rn.restrict_reference(split, {"reference_exclude": {"episodes": [9], "reason": "x"}})


def test_normal64_configs_change_only_the_reference_set():
    old = json.loads((ROOT / "configs" / "penalty_trash_normal.json").read_text())
    new = json.loads((ROOT / "configs" / "penalty_trash_normal_ref64.json").read_text())
    validate("penalty-normal-recalibration-config", new)
    assert new["reference_exclude"]["episodes"] == [6, 7, 24, 36, 53, 56, 73, 76]
    same = ("run_label", "description", "reference_exclude", "limitations")
    assert {k: v for k, v in old.items() if k not in same} == {
        k: v for k, v in new.items() if k not in same
    }


def test_failure_check_ref64_changes_only_the_normal_side():
    old = json.loads((ROOT / "configs" / "penalty_trash_failure_check_v4.json").read_text())
    new = json.loads((ROOT / "configs" / "penalty_trash_failure_check_v4_ref64.json").read_text())
    validate("penalty-failure-check-config", new)
    assert new["judgements"]["sha256"] == old["judgements"]["sha256"]
    assert new["normal_config"]["path"] == "configs/penalty_trash_normal_ref64.json"
    same = ("run_label", "description", "judgements", "normal_config", "normal_summary")
    keep = {k: v for k, v in old.items() if k not in same + ("limitations",)}
    assert keep == {k: v for k, v in new.items() if k not in same + ("limitations",)}


def test_failure_attempt_eval_and_holm():
    from g1_failure.simfail import real_failure as rf

    c = json.loads((ROOT / "configs" / "penalty_trash_failure_check.json").read_text())
    validate("penalty-failure-check-config", c)
    nc = json.loads((ROOT / "configs" / "penalty_trash_normal.json").read_text())
    n = 400
    state, target, hand = np.zeros((n, 43)), np.zeros((n, 43)), np.zeros((n, 7))
    hand[100:300] = 0.5
    target[:, 15] = 0.02  # SYNTHETIC_FIXTURE: unloaded arm, open fingers -> empty grasp
    table = {
        "observation.state": list(state),
        "action.wbc": list(target),
        "observation.projected_gravity": list(np.tile([0.0, 0.0, -1.0], (n, 1))),
        "teleop.left_hand_joints": list(hand),
        "teleop.stream_mode": [[1]] * n,
    }
    s = rf.raw_series(table, nc)
    t = {"R4_empty_grasp_residual": {"all": 0.19}}
    ev = rf.attempt_eval(s, 50, 350, nc, t, 25, {"all": 0.15})
    assert ev["closure"] and ev["R3"] and ev["R4"]
    assert rf.attempt_eval(s, 320, 390, nc, t, 25, {"all": 0.15})["closure"] is False
    assert rf.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_carried_closure_window_and_r7():
    from g1_failure.simfail import real_failure as rf

    c = json.loads((ROOT / "configs" / "penalty_trash_failure_check_v2.json").read_text())
    validate("penalty-failure-check-config", c)
    nc = json.loads((ROOT / "configs" / "penalty_trash_normal.json").read_text())
    n = 400
    state, target, hand = np.zeros((n, 43)), np.zeros((n, 43)), np.zeros((n, 7))
    hand[50:350] = 0.5
    target[:, 15] = 0.3  # SYNTHETIC_FIXTURE: loaded arm
    target[50:250, 22] = 0.4  # fingers blocked by the object, then it slips out at 250
    table = {
        "observation.state": list(state),
        "action.wbc": list(target),
        "observation.projected_gravity": list(np.tile([0.0, 0.0, -1.0], (n, 1))),
        "teleop.left_hand_joints": list(hand),
        "teleop.stream_mode": [[1]] * n,
    }
    s = rf.raw_series(table, nc)
    t = {"R4_empty_grasp_residual": {"all": 0.19}}
    assert rf.attempt_eval(s, 150, 340, nc, t, 25, {"all": 0.15})["closure"] is False
    ev = rf.attempt_eval(s, 150, 340, nc, t, 25, {"all": 0.15}, "active_or_rise")
    assert ev["carried"] and ev["R4"] is None and ev["R7"] and not ev["R3"]
    assert ev["r3_frames"] == 191
    early = rf.attempt_eval(s, 150, 240, nc, t, 25, {"all": 0.15}, "active_or_rise")
    assert early["R7"] is False


def test_r7_threshold_from_normal_hold_floor():
    from g1_failure.simfail import real_failure as rf

    c = json.loads((ROOT / "configs" / "penalty_trash_failure_check_v3.json").read_text())
    validate("penalty-failure-check-config", c)
    # SYNTHETIC_FIXTURE: finger residual 0.4 with one dip to 0.1 lasting 20 frames
    x = np.full(200, 0.4)
    x[100:120] = 0.1
    idx = np.arange(200)
    assert rf.hold_floor(x, idx, 15) == pytest.approx(0.1)
    assert rf.hold_floor(x, idx, 25) == pytest.approx(0.4)
    holds = [(None, None, idx, None, x * k, "reference") for k in (1.0, 2.0, 3.0)]
    holds.append((None, None, idx, None, x * 0.01, "confirm"))  # confirm never used for fitting
    assert rf.r7_threshold(holds, 15, 50) == pytest.approx(0.2)


def test_failure_types_cover_every_label_once():
    from g1_failure.simfail import typemap as tm

    cfg = json.loads((ROOT / "configs" / "failure_penalty_types.json").read_text())
    validate("failure-penalty-types-config", cfg)
    taxonomy = json.loads((ROOT / "configs" / "taxonomy" / "failure_mode.json").read_text())
    axes = {
        a["id"]: [c["code"] for c in a["categories"]]
        for a in taxonomy["axes"]
        if a["id"] in ("stage", "manner")
    }
    for stage in axes["stage"]:
        for manner in axes["manner"]:
            label = {"stage": stage, "manner": manner}
            if tm.excluded(cfg, "taxonomy_v1", label):
                continue
            assert len(tm.assign(cfg["types"], "taxonomy_v1", label)) == 1, label
    for lab in ("NO_CONTACT", "LIFT_SLIP", "DROP", "ONE_HAND", "FALL", "TOPPLE", "OTHER_FAIL"):
        assert len(tm.assign(cfg["types"], "sim", {"label": lab})) == 1, lab
    assert tm.excluded(cfg, "sim", {"label": "SUCCESS"})
    # SYNTHETIC_FIXTURE units
    units = [
        {
            "source": "x",
            "unit_id": "R-000000",
            "attempt": "1",
            "label_source": "taxonomy_v1",
            "label": {"stage": "LIFTING", "manner": "SLIP_OR_DROP"},
            "fired": {},
        },
        {
            "source": "x",
            "unit_id": "R-000001",
            "attempt": "1",
            "label_source": "taxonomy_v1",
            "label": {"stage": "UNDETERMINED", "manner": "NO_REACH"},
            "fired": {},
        },
        {
            "source": "x",
            "unit_id": "R-000002",
            "attempt": "1",
            "label_source": "taxonomy_v1",
            "label": {"stage": "LIFTING", "manner": "EMPTY_CLOSE"},
            "fired": {},
            "out_of_scope": True,
        },
    ]
    rows, problems, skipped = tm.map_units(cfg, units)
    assert [r["type_id"] for r in rows] == ["F4_SLIP_AT_LIFT"] and not problems
    assert sum(skipped.values()) == 2
    assert tm.flag("True") == "1" and tm.flag("") == "" and tm.flag(False) == "0"


def test_v4_excludes_induced_release_and_description_only_types():
    from g1_failure.simfail import real_failure as rf
    from g1_failure.simfail import typemap as tm

    c = json.loads((ROOT / "configs" / "penalty_trash_failure_check_v4.json").read_text())
    validate("penalty-failure-check-config", c)
    for entries in c["manner_groups"].values():
        assert not any("INDUCED_RELEASE" in e for e in entries)
    row = {"stage": "LIFTING", "manner": "INDUCED_RELEASE"}
    assert not any(rf.in_group(row, e) for e in c["manner_groups"].values())
    cfg = json.loads((ROOT / "configs" / "failure_penalty_types.json").read_text())
    cfg["description_only_types"] = ["F6_RELEASE"]
    validate("failure-penalty-types-config", cfg)
    unit = {
        "source": "x",
        "unit_id": "R-000000",
        "attempt": "1",
        "label_source": "taxonomy_v1",
        "label": {"stage": "LIFTING", "manner": "INDUCED_RELEASE"},
        "fired": {"R7_finger_closure_while_holding": "1"},
    }  # SYNTHETIC_FIXTURE
    rows, _, _ = tm.map_units(cfg, [unit])
    assert rows[0]["type_id"] == "F6_RELEASE" and rows[0]["fired"] == {}


def test_type_map_v2_config():
    cfg = json.loads((ROOT / "configs" / "failure_penalty_types_v2.json").read_text())
    validate("failure-penalty-types-config", cfg)
    assert cfg["description_only_types"] == ["F6_RELEASE"]
