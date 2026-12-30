"""Stage-1 v3 DRAFT probe helpers (SYNTHETIC_FIXTURE numbers only)."""

import json
from pathlib import Path

from g1_failure.simfail import replay_stage1_v3probe as p3
from g1_failure.validation import validate


def test_release_step_is_the_close_command_step():
    # settle 25 steps, pick from frame 100, lag 3, close frame 160 -> loop step 57
    assert p3.release_step(25, 160, 100, 3) == 25 + 57
    assert p3.release_step(25, 160, 100, 3, shift=10) == 25 + 47  # C2 sends it earlier
    assert p3.release_step(25, 101, 100, 3) == 25  # never before the loop starts


def test_floor_top_is_the_pedestal_bottom():
    hz = 0.4
    top = p3.floor_centre_z(hz) + p3.FLOOR_HALF[2]
    assert abs(top - (hz - 0.015 - 0.02)) < 1e-12
    assert abs(2 * p3.FLOOR_HALF[2] - 0.10) < 1e-12


def test_v3_draft_config_is_valid_and_not_frozen():
    c = json.loads(Path("configs/real_action_replay_stage1_v3_draft.json").read_text("utf-8"))
    validate("real-action-replay-stage1-config", c)
    assert c["config_version"] == 3 and c["status"] != "FROZEN"
    assert c["v3_probe"]["value"]["sources"] == c["sources"]["pilot"]["value"]["episodes"][:3]
    assert c["revision_history"][-2]["sha256"].startswith("e337e264")
    crit = c["v3_probe"]["value"]["pass_criteria"]
    assert crit["min_grasped"] == 2 and crit["max_floor_penetrations"] == 0


def test_revision_3_stop_rule_and_floor_bits_fixed_before_the_run():
    c = json.loads(Path("configs/real_action_replay_stage1_v3_draft.json").read_text("utf-8"))
    assert "on hold" in c["v3_probe"]["value"]["stop_rule"]
    assert "conaffinity 8" in c["complete_failure_track"]["floor"]["value"]
    assert p3.HAND_FLOOR_BIT == 8
