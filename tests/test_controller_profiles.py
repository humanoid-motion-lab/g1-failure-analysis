"""SYNTHETIC_FIXTURE: controller settings profiles.

The default profile must stay v1_legacy so that every v1 simfail run reproduces. The
reproduction check re-simulates one v1 run (simulated box scene, no dataset) and compares it
with the stored v1 trajectory; it is skipped where the model files or the v1 run are absent.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from g1_failure.simfail import controller as ctl

ROOT = Path(__file__).resolve().parents[1]
GR00T = Path(
    "~/.local/share/humanoid-motion-lab/models/gr00t-wbc-1e1ec4f/src/"
    "GR00T-WholeBodyControl-1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/decoupled_wbc"
).expanduser()
DEPLOY_YAML = GR00T / "sim2mujoco/resources/robots/g1/g1_gear_wbc.yaml"
LEGACY_YAML = GR00T / "control/main/teleop/configs/g1_gear_wbc.yaml"
# v1 run 20261228T031401Z-sim-box-squeeze-e7ed1520: run.json lives in the output tree, the
# trajectories in the derived tree. Point G1_V1_RUN_DIR / G1_V1_DATA_DIR at them to enable.
V1_RUN = Path(os.environ.get("G1_V1_RUN_DIR", "/nonexistent"))
V1_DATA = Path(os.environ.get("G1_V1_DATA_DIR", "/nonexistent"))


def test_default_profile_is_v1_legacy_and_matches_module_constants():
    assert ctl.DEFAULT_PROFILE == "v1_legacy"
    kp, ang, cmd = ctl.profile_gains()
    assert np.array_equal(kp, ctl.KP)
    assert ang == ctl.ANG_VEL_SCALE
    assert np.array_equal(cmd, ctl.CMD_SCALE)


def test_deploy_profile_changes_only_the_three_settings():
    kp_l, ang_l, cmd_l = ctl.profile_gains("v1_legacy")
    kp_d, ang_d, cmd_d = ctl.profile_gains("deploy")
    changed = np.flatnonzero(kp_l != kp_d)
    assert [ctl.BODY[i] for i in changed] == ["left_knee_joint", "right_knee_joint"]
    assert kp_d[changed].tolist() == [200.0, 200.0] and kp_l[changed].tolist() == [300.0, 300.0]
    assert (ang_l, ang_d) == (0.25, 0.5)
    assert cmd_l.tolist() == [2.0, 2.0, 0.25] and cmd_d.tolist() == [2.0, 2.0, 0.5]
    rec = ctl.profile_record("deploy")
    assert rec["name"] == "deploy" and "sim2mujoco" in rec["source"]


def test_yaml_parser_on_a_synthetic_file():
    text = (
        "kps: [150, 150, 150, 200, 40, 40,\n   # comment 1, 2\n   150, 150]\n"
        "ang_vel_scale: 0.5\ncmd_scale: [2.0, 2.0, 0.5]\n"
    )
    assert ctl.yaml_profile_values(text) == {
        "ang_vel_scale": 0.5,
        "cmd_scale": [2.0, 2.0, 0.5],
        "knee_kp": 200.0,
    }
    ctl.check_profile_yaml("deploy", text)
    with pytest.raises(ValueError):
        ctl.check_profile_yaml("v1_legacy", text)


@pytest.mark.skipif(not DEPLOY_YAML.exists(), reason="upstream GR00T files not present")
def test_profiles_match_the_upstream_files():
    ctl.check_profile_yaml("deploy", DEPLOY_YAML.read_text(encoding="utf-8"))
    ctl.check_profile_yaml("v1_legacy", LEGACY_YAML.read_text(encoding="utf-8"))


def test_deploy_stage0b_config_differs_from_the_frozen_one_only_by_profile():
    old = json.loads((ROOT / "configs/real_action_replay_stage0b.json").read_text("utf-8"))
    new = json.loads((ROOT / "configs/real_action_replay_stage0b_deploy.json").read_text("utf-8"))
    assert "controller_profile" not in old
    assert new["controller_profile"]["name"] == "deploy"
    same = ("methods", "settle_s", "fall", "gate", "stage0_config", "scene")
    same += ("balance_policy_sha256",)
    assert all(old[k] == new[k] for k in same)


@pytest.mark.skipif(
    not (V1_RUN / "manifest.jsonl").exists() or not (V1_DATA / "runs").exists(),
    reason="v1 run e7ed1520 not available (set G1_V1_RUN_DIR and G1_V1_DATA_DIR)",
)
def test_v1_run_reproduces_with_the_default_profile():
    from g1_failure.simfail import scenario

    cfg = json.loads((ROOT / "configs/sim_box_squeeze.json").read_text(encoding="utf-8"))
    scene = cfg["models"]["scene"]["path"]
    policy_dir = Path(cfg["models"]["balance_policy"]["path"]).expanduser().parent
    rows = [json.loads(line) for line in (V1_RUN / "manifest.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["run_id"] == "box_pos_error-001")
    assert row["label"] == "TOPPLE"
    arr = scenario.BoxSqueeze(scene, policy_dir, row["params"]).run()
    old = np.load(V1_DATA / row["file"])
    for k in old.files:
        if old[k].dtype.kind in "iufb":
            np.testing.assert_allclose(arr[k], old[k], rtol=0, atol=1e-9, err_msg=k)
        else:
            assert np.array_equal(arr[k], old[k]), k


def test_stage0_deploy_check_config_is_a_subset_of_stage0():
    old = json.loads((ROOT / "configs/real_action_replay_stage0.json").read_text("utf-8"))
    new = json.loads(
        (ROOT / "configs/real_action_replay_stage0_deploy_check.json").read_text("utf-8")
    )
    from g1_failure.validation import validate

    validate("real-action-replay-stage0-config", new)
    assert "controller_profile" not in old and "check" not in old
    assert new["controller_profile"]["name"] == "deploy"
    assert new["check"]["subset_n"] == 2
    assert new["check"]["methods"] == ["state_replay", "endpoint_retarget"]
    for k in ("sources", "window", "lag_frames", "palm_point", "controller", "ik", "gate"):
        assert old[k] == new[k], k
