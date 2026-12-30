"""Stage-1 main-phase helpers on synthetic input with known answers (SYNTHETIC_FIXTURE)."""

import json
from pathlib import Path

import numpy as np
import pytest

from g1_failure.simfail import replay_stage1 as s1
from g1_failure.simfail import replay_stage1_main as sm

CONFIG = Path("configs/real_action_replay_stage1_prereg.json")


def test_magnitude_uniform_in_range_and_seeded():
    a = sm.magnitude([0.3, 0.4], 5, 2, "F3_leg_target_offset")
    rng = np.random.default_rng([20261231, 5, 2, s1.MOD_CODE["F3_leg_target_offset"], 1000])
    assert a == rng.uniform(0.3, 0.4)
    v = [sm.magnitude([300, 200], e, k, "E1_push") for e in range(30) for k in range(4)]
    assert 200 <= min(v) and max(v) <= 300 and len(set(v)) == 120


def test_kept_and_dropped_modifications():
    ranges = {"F1_arm_swing": {"dropped": "x"}, "F3_leg_target_offset": {"range": [0.3, 0.4]}}
    kept, dropped = sm.kept_modifications(ranges, ("F1_arm_swing", "F3_leg_target_offset", "E2"))
    assert kept == ["F3_leg_target_offset"] and dropped == ["F1_arm_swing", "E2"]


def test_sign_flip_p_known_cases():
    assert sm.sign_flip_p([1.0] * 12) < 0.002  # exact two-sided 2 / 4096
    assert sm.sign_flip_p([0.0] * 5) == 1.0
    assert np.isnan(sm.sign_flip_p([]))


def test_holm_known_answer():
    adj = sm.holm([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(adj[:3], [0.03, 0.06, 0.06]) and np.isnan(adj[3])


def test_evaluate_run_and_twin_window():
    sig = np.zeros(400)
    sig[100:110] = 5.0
    ev = sm.evaluate_run(sig, 1.0, 50, 50, 130, 400, 50, 0.2)
    assert ev["alarm"] == 100 and ev["lead_s"] == pytest.approx(0.6) and ev["detected"]
    assert ev["window"] == (50, 130)
    late = sm.evaluate_run(sig, 1.0, 50, 50, 105, 400, 50, 0.2)  # alarm 0.1 s before the fall
    assert late["alarm"] == 100 and not late["detected"]
    cut = sm.evaluate_run(sig, 1.0, 50, 50, 103, 400, 50, 0.2)  # 5 frames not before the fall
    assert cut["alarm"] is None
    twin = np.zeros(400)
    twin[200:210] = 5.0
    assert sm.twin_false_alarm(twin, 1.0, (50, 250), None)
    assert not sm.twin_false_alarm(twin, 1.0, (50, 130), None)  # outside the paired window
    assert not sm.twin_false_alarm(twin, 1.0, (50, 250), 202)  # cut at the twin's own fall


def test_per_source_difference_uses_sources_with_a_fall():
    rows = [
        {"source": 1, "mod": "F3", "fell": True, "detected": True, "twin_alarm": False},
        {"source": 1, "mod": "F3", "fell": False, "detected": False, "twin_alarm": True},
        {"source": 2, "mod": "F3", "fell": False, "detected": False, "twin_alarm": False},
    ]
    assert sm.per_source_difference(rows, ["F3"]) == {1: 0.5}


def test_boundary_and_verdict():
    assert sm.boundary_check(0.5, 0.0) and not sm.boundary_check(0.8, 0.0)
    assert not sm.boundary_check(0.5, 0.2)
    assert sm.verdict(0.01, 0.4, 0.3) == sm.VERDICT_YES
    assert sm.verdict(0.01, 0.2, 0.3) == sm.VERDICT_NO
    assert sm.verdict(0.2, 0.9, 0.3) == sm.VERDICT_NO


def test_analyse_main_on_synthetic_results():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    n = 300
    thr = {s: {"threshold": 1.0} for s in s1.SIGNALS}
    results = []
    for e in range(6):
        for k in range(4):
            quiet = {s: np.zeros(n, np.float32) for s in s1.SIGNALS}
            results.append(
                (
                    ("twin", None, e, k),
                    {
                        "fell": False,
                        "fall_frame": None,
                        "onset": 0,
                        "dur": n,
                        "n": n,
                        "signals": quiet,
                        "seconds": 0,
                    },
                )
            )
            fell = k < 2  # half fall: on the boundary
            sig = {s: np.zeros(n, np.float32) for s in s1.SIGNALS}
            if fell:
                sig["S1_R5_tilt"][100:120] = 5.0  # warns 0.8 s before the fall at 140
            results.append(
                (
                    ("F3_leg_target_offset", 0.35, e, k),
                    {
                        "fell": fell,
                        "fall_frame": 140 if fell else None,
                        "onset": 60,
                        "dur": 50,
                        "n": n,
                        "signals": sig,
                        "seconds": 0,
                    },
                )
            )
    a = sm.analyse_main(results, thr, ["F3_leg_target_offset"], cfg, 50)
    m = {r["signal"]: r for r in a["metrics"]}
    assert m["S1_R5_tilt"]["detection_share"] == 1.0 and m["S1_R5_tilt"]["false_alarm_share"] == 0.0
    assert m["S1_R5_tilt"]["lead_median_s"] == pytest.approx(0.8)
    assert m["S2_pelvis_drop"]["detection_share"] == 0.0
    assert a["boundary"]["F3_leg_target_offset"]["on_boundary"]
    t = {r["signal"]: r for r in a["tests"]}
    assert t["S1_R5_tilt"]["mean_difference"] == 1.0 and t["S1_R5_tilt"]["n_sources"] == 6
    assert t["S1_R5_tilt"]["holm_m"] == 4
    assert t["S2_pelvis_drop"]["verdict"] == sm.VERDICT_NO
    assert all(r["family"] == "primary" for r in a["tests"])
