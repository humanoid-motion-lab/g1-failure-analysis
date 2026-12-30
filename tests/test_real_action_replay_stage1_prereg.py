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


def test_draft_validates_and_is_not_frozen():
    validate("real-action-replay-stage1-config", CFG)
    assert CFG["status"] == "DRAFT_PROPOSED_VALUES"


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
    assert CFG["pending_before_freeze"]
    assert CFG["controller_profile"]["value"] == "deploy"
    assert "stage0b_deploy" in CFG["pinned_configs"]


def test_fall_track_primary_is_signal_detection():
    fall = CFG["analysis"]["fall_track"]
    assert set(fall["signals"]["value"]) == {
        "S1_R5_tilt", "S2_pelvis_drop", "S3_tracking_departure", "S4_D"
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
