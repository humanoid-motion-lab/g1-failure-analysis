"""SYNTHETIC_FIXTURE: the stage-1 pre-registration draft is complete and nothing is frozen yet."""

import hashlib
import json
from pathlib import Path

from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads(
    (ROOT / "configs/real_action_replay_stage1_prereg.json").read_text(encoding="utf-8")
)


def _status(node, status, path=""):
    if isinstance(node, dict):
        if node.get("status") == status:
            yield path, node
        for k, v in node.items():
            yield from _status(v, status, f"{path}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _status(v, status, f"{path}[{i}]")


def test_config_validates_and_is_frozen_with_no_open_value():
    validate("real-action-replay-stage1-config", CFG)
    assert CFG["status"] == "FROZEN"
    assert not list(_status(CFG, "PROPOSED"))
    assert CFG["pending_before_freeze"] == []


def test_main_sources_follow_the_fixed_rule_and_avoid_the_pilot():
    from g1_failure.reference.split import load_split
    from g1_failure.simfail.replay_stage0 import select_sources

    c0 = json.loads((ROOT / "configs/real_action_replay_stage0.json").read_text("utf-8"))
    split = load_split(ROOT / c0["split"]["path"])
    ex = c0["sources"]["exclude_flags"]
    pilot = select_sources(split["reference"], split["flags"], ex, 10, c0["sources"]["seed"])
    assert CFG["sources"]["pilot"]["value"]["episodes"] == pilot
    main = CFG["sources"]["main"]["value"]
    pool = [e for e in split["reference"] if int(e) not in set(pilot)]
    assert main["episodes"] == select_sources(pool, split["flags"], ex, main["n"], main["seed"])
    assert len(main["episodes"]) == 30 and not set(main["episodes"]) & set(pilot)


def test_twins_are_seeded_and_paired():
    tw = CFG["twins"]["value"]
    assert tw["per_source"] == 4
    assert "0.01 rad" in tw["initial_noise"]
    assert "same initial noise" in tw["pairing"]
    assert "39th of the 40" in CFG["analysis"]["fall_track"]["thresholds"]["value"]


def test_every_proposed_or_confirmed_value_has_a_basis():
    found = list(_status(CFG, "PROPOSED")) + list(_status(CFG, "CONFIRMED"))
    assert found
    for path, node in found:
        assert node.get("basis"), path
        assert "value" in node, path


def test_pinned_configs_match_files():
    for pin in CFG["pinned_configs"].values():
        assert hashlib.sha256((ROOT / pin["path"]).read_bytes()).hexdigest() == pin["sha256"]


def test_confirmed_values_carry_the_decision_and_waist_condition_is_held():
    for path, node in _status(CFG, "CONFIRMED"):
        assert "2026-12-30" in node["basis"], path
    held = {m["id"] for m in CFG["fall_track"]["held_modifications"]}
    active = {m["id"] for m in CFG["fall_track"]["modifications"]}
    assert held == {"W_real_waist_target"} and not held & active
    assert CFG["controller_profile"]["value"] == "deploy"
    assert "stage0b_deploy" in CFG["pinned_configs"]


def test_fall_track_primary_is_signal_detection():
    fall = CFG["analysis"]["fall_track"]
    assert set(fall["signals"]["value"]) == {
        "S1_R5_tilt",
        "S2_pelvis_drop",
        "S3_tracking_departure",
        "S4_D",
    }
    assert "boundary_sampling_check" in fall
    grid = CFG["fall_track"]["modifications"][1]["calibration_grid"]["value"]
    assert min(grid) == 0.8 and max(grid) == 1.2


def test_comparison_count_matches_holm_families():
    signals = len(CFG["analysis"]["fall_track"]["signals"]["value"])
    primary = signals
    controls = signals * len(CFG["fall_track"]["environment_controls"])
    reach = len(CFG["complete_failure_track"]["modifications"]) * 2
    assert CFG["analysis"]["comparisons_total"] == primary + controls + reach == 18


def test_v2_records_the_previous_frozen_version():
    assert CFG["config_version"] == 2
    v1 = CFG["revision_history"][0]
    assert v1["config_version"] == 1 and v1["commit"] == "f2a000e"
    assert v1["sha256"].startswith("b22ffb45")
    assert "circularity" in CFG["revision_history"][1]["reason"]


def test_v2_thresholds_use_pilot_twins_and_a_diversity_gate():
    sim = CFG["complete_failure_track"]["sim_thresholds"]["value"]
    assert "40 pilot twins" in sim and "not on the main sources" in sim
    tw = CFG["twins"]["value"]
    assert "0.01 rad" in tw["target_offset"] and "fingers excluded" in tw["target_offset"]
    assert "same target offset" in tw["pairing"]
    gate = tw["diversity_gate"]
    assert "0.1" in gate["rule"] and "10 sources" in gate["rule"]
    assert "diversity gate" in CFG["analysis"]["fall_track"]["thresholds"]["value"]
