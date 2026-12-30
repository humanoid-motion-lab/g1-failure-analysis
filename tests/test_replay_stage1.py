"""Stage-1 runner helpers on synthetic input with known answers (SYNTHETIC_FIXTURE, no dataset)."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from g1_failure.simfail import controller as ctl
from g1_failure.simfail import replay_stage1 as s1

CONFIG = Path("configs/real_action_replay_stage1_prereg.json")


# ---- config SHA and run record ---------------------------------------------------------------
def test_frozen_config_sha_is_checked(tmp_path):
    assert s1.check_config_sha(CONFIG) == s1.EXPECTED_CONFIG_SHA256
    changed = tmp_path / "stage1.json"
    changed.write_bytes(CONFIG.read_bytes() + b" ")
    with pytest.raises(ValueError, match="differs from the frozen"):
        s1.check_config_sha(changed)


def test_main_phase_is_refused():
    with pytest.raises(ValueError, match="only the pilot phase"):
        s1.run(CONFIG, "unused", [], "uv.lock", phase="main")


def test_provenance_records_config_commit_and_deploy_profile():
    p = s1.provenance("ab" * 32, "c" * 40, "deploy")
    assert p["config_sha256"] == "ab" * 32 and p["git_commit_sha"] == "c" * 40
    assert p["controller_profile"]["name"] == "deploy"
    assert p["controller_profile"]["knee_kp"] == 200.0


# ---- (1) twin noise and offset, shared by twin k and modified run k ---------------------------
def test_twin_k_and_modified_run_k_share_noise_and_offset():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    jobs = s1.plan_pilot(cfg, [12, 19])
    twin0 = [j for j in jobs if j[1] == "twin" and j[3] == 12 and j[4] == 0]
    mods = [j for j in jobs if j[1] != "twin" and j[3] == 12]
    assert len(twin0) == 2 and mods and all(j[4] == 0 for j in mods)  # pilot: k = 0
    a = s1.twin_noise(*twin0[0][3:])
    for j in mods:
        b = s1.twin_noise(j[3], j[4])
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_twin_noise_rule():
    init, off = s1.twin_noise(12, 3)
    rng = np.random.default_rng([20261231, 12, 3])
    exp_init = np.clip(rng.normal(0, 0.01, 29), -0.03, 0.03)
    exp_off = np.clip(rng.normal(0, 0.01, 29), -0.03, 0.03)
    assert np.array_equal(init, exp_init) and np.array_equal(
        off, exp_off
    )  # init first, offset second
    assert init.shape == off.shape == (29,)  # 29 body joints, fingers get none
    assert not np.array_equal(off, s1.twin_noise(12, 2)[1])  # twins differ
    big = [np.abs(s1.twin_noise(e, k)[1]).max() for e in range(30) for k in range(4)]
    assert max(big) <= 0.03 + 1e-12


def test_pilot_plan_counts():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    jobs = s1.plan_pilot(cfg, cfg["sources"]["pilot"]["value"]["episodes"])
    fall = [j for j in jobs if j[0] == "fall"]
    grasp = [j for j in jobs if j[0] == "grasp"]
    assert sum(j[1] == "twin" for j in fall) == 40 and len(fall) == 40 + 250
    assert sum(j[1] == "twin" for j in grasp) == 40 and len(grasp) == 40 + 150


# ---- (2) diversity gate ----------------------------------------------------------------------
def _sources_with_ratio(within, between, seed=0):
    """10 x 4 values: source means with SD `between`, twins exactly +-within around the mean."""
    means = np.linspace(-1, 1, 10)
    means = means / means.std(ddof=1) * between
    dev = np.array([-1.5, -0.5, 0.5, 1.5])
    dev = dev / dev.std(ddof=1) * within
    return means[:, None] + dev[None, :]


def test_diversity_ratio_known_answer():
    x = _sources_with_ratio(0.2, 1.0)
    assert s1.diversity_ratio(x) == pytest.approx(0.2)
    assert np.isnan(s1.diversity_ratio(np.ones((10, 4))))  # identical everything: gate fails


def test_gate_branch_at_point_one():
    passed = s1.fit_threshold(_sources_with_ratio(0.11, 1.0), "high")
    failed = s1.fit_threshold(_sources_with_ratio(0.09, 1.0), "high")
    assert passed["gate_passed"] and passed["independent_units"] == 40
    assert not failed["gate_passed"] and failed["independent_units"] == 10
    edge = s1.fit_threshold(_sources_with_ratio(0.1, 1.0), "high")
    assert edge["ratio"] == pytest.approx(0.1)


# ---- (3) threshold rules ---------------------------------------------------------------------
def test_threshold_39th_of_40_and_second_smallest():
    rng = np.random.default_rng(1)
    vals = rng.permutation(np.arange(1.0, 41.0)).reshape(10, 4)  # ratio well above 0.1
    hi = s1.fit_threshold(vals, "high")
    lo = s1.fit_threshold(vals, "low")
    assert hi["gate_passed"] and lo["gate_passed"]
    assert hi["threshold"] == 39.0 and hi["sensitivity_extreme"] == 40.0
    assert lo["threshold"] == 2.0 and lo["sensitivity_extreme"] == 1.0


def test_threshold_falls_back_to_extreme_of_ten_sources():
    x = _sources_with_ratio(0.01, 1.0)
    hi = s1.fit_threshold(x, "high")
    lo = s1.fit_threshold(x, "low")
    assert hi["threshold"] == pytest.approx(x.max(axis=1).max())
    assert lo["threshold"] == pytest.approx(x.min(axis=1).min())
    assert hi["threshold_if_gate_passed"] == pytest.approx(np.sort(x.ravel())[-2])


def test_threshold_with_missing_value_is_not_set():
    x = _sources_with_ratio(0.5, 1.0)
    x[3, 2] = np.nan
    t = s1.fit_threshold(x, "high")
    assert not t["gate_passed"] and np.isnan(t["threshold"]) and t["n_missing"] == 1


# ---- (4) 5-frame alarm and lead time ---------------------------------------------------------
def test_alarm_needs_five_consecutive_frames():
    s = np.zeros(100)
    s[10:14] = 2.0  # 4 frames: no alarm
    s[30:36] = 2.0  # 6 frames: alarm at 30
    assert s1.alarm_frame(s, 1.0, 0, 100) == 30
    assert s1.alarm_frame(s, 1.0, 31, 100) == 31  # window start cuts the run: 31..35 is 5
    assert s1.alarm_frame(s, 1.0, 32, 100) is None
    assert s1.alarm_frame(s, 1.0, 0, 34) is None  # run must end inside the window
    assert s1.alarm_frame(s, 2.0, 0, 100) is None  # strictly above


def test_alarm_below_and_nan():
    s = np.ones(50)
    s[20:25] = 0.0
    s[5:15] = np.nan
    assert s1.alarm_frame(s, 0.5, 0, 50, above=False) == 20
    assert s1.alarm_frame(np.full(50, np.nan), 0.5, 0, 50) is None


def test_lead_time_and_detection():
    fps = 50
    assert s1.lead_s(100, 80, fps) == pytest.approx(0.4)
    assert s1.detected(100, 90, fps, 0.2)  # exactly 0.2 s
    assert not s1.detected(100, 91, fps, 0.2)
    assert not s1.detected(None, 80, fps, 0.2) and not s1.detected(100, None, fps, 0.2)


# ---- (5) evaluation window cut at the fall ---------------------------------------------------
def test_alarm_window_and_fall_cut():
    assert s1.alarm_window(40, 100, 90, 400, 100) == (40, 90)  # fallen: to the fall frame
    assert s1.alarm_window(40, 100, None, 400, 100) == (40, 240)
    assert s1.alarm_window(250, 100, None, 400, 100) == (250, 400)  # capped at the replay
    sig = np.zeros(300)
    sig[150:] = 9.0  # after the fall
    sig[60] = 1.0
    stop = s1.evaluable_stop(300, 150)
    assert stop == 150 and s1.max_before(sig, stop) == 1.0
    assert s1.max_before(sig, s1.evaluable_stop(300, None)) == 9.0
    # an alarm whose 5 frames reach past the fall frame does not count
    s = np.zeros(200)
    s[97:110] = 5.0
    start, stop = s1.alarm_window(0, 50, 100, 200, 100)
    assert s1.alarm_frame(s, 1.0, start, stop) is None


def test_onset_leaves_room_for_the_window():
    rng = np.random.default_rng(0)
    on = [s1.onset_frame(rng, 350, 100, 100) for _ in range(500)]
    assert min(on) >= 0 and max(on) <= 150 and max(on) > 140
    assert s1.onset_frame(rng, 150, 100, 100) == 0


# ---- signals and labels ----------------------------------------------------------------------
def test_window_pair_z_and_d_known_answer():
    t = np.arange(300) / 50
    a = np.sin(2 * np.pi * 1.3 * t)
    vel = np.zeros((300, 3))
    vel[:, 0] = a
    vel[:, 1] = a * 2 + 0.5  # perfectly correlated
    vel[:, 2] = -a  # perfectly anti-correlated with 0
    z = s1.window_pair_z(vel, [(0, 1), (0, 2)], window=100)
    assert np.isnan(z[:99]).all()
    clip = np.arctanh(s1.FISHER_CLIP)
    assert np.allclose(z[99:, 0], clip) and np.allclose(z[99:, 1], -clip)
    d = s1.d_signal(z, np.array([clip, -clip]))
    assert np.allclose(d[99:], 0) and np.isnan(d[:99]).all()
    d2 = s1.d_signal(z, np.array([clip - 1.0, -clip + 3.0]))
    assert np.allclose(d2[99:], np.sqrt((1 + 9) / 2))


def test_window_pair_z_static_joint_and_detrend():
    t = np.arange(200) / 50
    vel = np.stack([np.sin(t * 7), np.full(200, 0.3) + 1e-5 * np.sin(t)], axis=1)
    z = s1.window_pair_z(vel, [(0, 1)], window=100)
    assert np.isnan(z).all()  # second joint below the 0.001 rad/s floor
    ramp = np.stack([t, t + np.sin(t * 9) * 0.1], axis=1)  # same trend, unrelated wiggle
    z = s1.window_pair_z(ramp, [(0, 1)], window=100)
    assert np.all(np.abs(z[99:]) < 1.0)  # trend removed: not near-perfect correlation


def test_s3_rms_of_z():
    err = np.array([[1.0, 3.0], [2.0, 2.0]])
    out = s1.s3_signal(err, np.array([1.0, 1.0]), np.array([1.0, 2.0]))
    assert np.allclose(out, [np.sqrt((0 + 1) / 2), np.sqrt((1 + 0.25) / 2)])


def test_r4_r7_values():
    res = np.full(200, 0.3)
    res[50 + 25 : 50 + 50] = 0.1
    assert s1.r4_value(res, 50, 50) == pytest.approx(0.1)
    res2 = np.full(200, 0.3)
    res2[120:140] = 0.05  # 20 frames low inside the hold
    assert s1.r7_value(res2, 50) == pytest.approx(0.05)
    assert np.isnan(s1.r7_value(res2, 190))  # hold shorter than 15 frames: no value


def test_grasp_labels():
    fps = 50
    n = 100
    frac = np.zeros(n)
    frac[40:] = 1.0
    touch = np.zeros(n, int)
    touch[42:] = 3
    assert s1.grasp_label(touch, frac, 0.01, 0.05, 40, fps) == "GRASPED"
    assert s1.grasp_label(touch, frac, 0.01, 0.0, 40, fps) == "OTHER"  # held but not lifted
    assert s1.grasp_label(np.zeros(n, int), frac, 0.08, 0.0, 40, fps) == "NO_REACH"
    assert s1.grasp_label(np.zeros(n, int), frac, 0.02, 0.0, 40, fps) == "EMPTY_CLOSE"
    assert s1.grasp_label(np.zeros(n, int), np.zeros(n), 0.02, 0.0, 40, fps) == "OTHER"


def test_closure_fraction():
    open_q, closed_q = np.array([0.0, 1.0, 0.5]), np.array([1.0, 0.0, 0.5])  # third does not move
    tgt = np.array([[0.0, 1.0, 0.5], [0.5, 0.5, 0.0], [1.0, 0.0, 9.0]])
    assert np.allclose(s1.closure_fraction(tgt, open_q, closed_q), [0.0, 0.5, 1.0])


def test_main_range_rule():
    r = s1.main_range([1, 2, 3, 4, 5], [0.0, 0.2, 0.4, 0.6, 1.0])
    assert r["range"] == [3, 4] and not r["steep"]
    r = s1.main_range([1, 2, 3, 4, 5], [0.0, 0.0, 0.1, 0.9, 1.0])
    assert r["range"] == [3, 4] and r["steep"]
    r = s1.main_range([0.8, 0.5, 0.3, 0.2, 0.1], [0.0, 0.1, 0.6, 0.9, 1.0])  # friction falls
    assert r["range"] == [0.5, 0.3]
    assert s1.main_range([1, 2, 3], [0.0, 0.1, 0.2]) is None


def test_related_pairs_are_body_joints():
    assert len(s1.RELATED_PICK_PAIRS) == 11
    assert all(a in ctl.BODY and b in ctl.BODY for a, b in s1.RELATED_PICK_PAIRS)


# ---- simulator smoke on a synthetic trajectory (external model files; skipped without them) --
MODEL = Path(
    "~/.local/share/humanoid-motion-lab/models/menagerie-g1-0b8773a/unitree_g1/g1_with_hands.xml"
).expanduser()


@pytest.mark.skipif(
    not MODEL.exists() or os.environ.get("G1_STAGE1_SIM_SMOKE") != "1",
    reason="needs the menagerie model and G1_STAGE1_SIM_SMOKE=1 (run under --group sim)",
)
def test_grasp_sim_smoke_on_synthetic_trajectory():
    pytest.importorskip("mujoco")
    obj = json.loads(CONFIG.read_text(encoding="utf-8"))["complete_failure_track"]["object"]
    sim = s1.GraspSim(
        MODEL,
        {"body": "left_wrist_yaw_link", "pos": [0.09, 0, 0]},
        ["waist", "arms"],
        "deploy",
        obj["value"],
    )
    state = np.zeros((120, 43))  # SYNTHETIC_FIXTURE: robot holds the zero pose
    zero = np.zeros(29)
    r = s1.grasp_replay(
        sim,
        state,
        0,
        120,
        60,
        1,
        50,
        0.2,
        zero,
        zero,
        {"iters": 5, "damping": 0.003, "step_clip_rad": 0.2},
    )
    palm = r["palm"][59]
    r2 = s1.grasp_replay(
        sim,
        state,
        0,
        120,
        60,
        1,
        50,
        0.2,
        zero,
        zero,
        {"iters": 5, "damping": 0.003, "step_clip_rad": 0.2},
        handle=palm + [0, 0, -0.3],
    )
    assert np.isfinite(r2["handle"]).all()
    assert abs(r2["handle"][-1][2] - (palm[2] - 0.3)) < 0.01  # resting on the pedestal


def _fake_results(cfg, sources, n=300):
    """SYNTHETIC_FIXTURE worker output for every pilot job (known fall/label pattern)."""
    rng = np.random.default_rng(5)
    out = []
    for job in s1.plan_pilot(cfg, sources):
        track, mod, value, e, k = job
        if track == "fall":
            fell = mod != "twin" and float(value) in (
                2.5,
                3.0,
                1.1,
                1.2,
                0.4,
                0.6,
                200,
                300,
                0.2,
                0.1,
            )
            res = {
                "fell": fell,
                "fall_frame": 200 if fell else None,
                "onset": 10,
                "dur": 100,
                "n": n,
            }
            if mod == "twin":
                t = np.arange(n) / 50
                q = 0.1 * np.sin(np.outer(t, np.linspace(1, 3, 29)) + rng.normal(0, 1, 29))
                res["traj"] = {
                    "pelvis_z": 0.75 + rng.normal(0, 0.002, n),
                    "tilt": 2 + rng.normal(0, 0.3, n),
                    "q": q + rng.normal(0, 0.001, q.shape),
                    "abs_err": np.abs(rng.normal(0.02, 0.005, (n, 15))),
                }
        else:
            label = "GRASPED" if mod == "twin" or value in (0.05, 0.2, 2) else "EMPTY_CLOSE"
            res = {
                "label": label,
                "failed": label != "GRASPED",
                "R4": rng.uniform(0.05, 0.1),
                "R7": rng.uniform(0.02, 0.06),
            }
        out.append((job, res))
    return out


def test_analyse_pilot_on_synthetic_results():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    sources = cfg["sources"]["pilot"]["value"]["episodes"]
    summary, files = s1.analyse_pilot(cfg, sources, _fake_results(cfg, sources), 50)
    json.dumps(summary, allow_nan=False)
    json.dumps(files["thresholds"], allow_nan=False)
    assert set(files["thresholds"]) == {*s1.SIGNALS, *s1.DETECTORS}
    assert all(v["threshold"] is not None for v in files["thresholds"].values())
    assert summary["fall"] == {"n_twins": 40, "twins_fell": 0}
    assert summary["grasp"]["twin_labels"] == {"GRASPED": 40}
    assert summary["main_ranges"]["F1_arm_swing"]["range"] == [2.0, 2.5]
    assert summary["main_ranges"]["E2_low_foot_friction"]["range"] == [0.3, 0.2]
    assert summary["main_ranges"]["C2_early_close"]["range"] == [0.2, 0.4]
    assert len(files["csv"]["fall_runs.csv"]) == 290 and len(files["csv"]["grasp_runs.csv"]) == 190
    assert files["npz"]["S3_mu"].shape == (15,) and files["npz"]["S4_ref_z"].shape == (11,)
