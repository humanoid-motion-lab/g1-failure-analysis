"""Kinematic replay helpers on synthetic values only (SYNTHETIC_FIXTURE)."""

import json
from pathlib import Path

import numpy as np
import pytest

from g1_failure.replay import kinematic as km
from g1_failure.replay import run as rr
from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "taxonomy" / "replay.json"


def yaw_quat(angle):
    return np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])


def test_heading_relative_zeroes_first_yaw_and_keeps_tilt():
    tilt = np.array([np.cos(0.1), np.sin(0.1), 0.0, 0.0])  # roll 0.2 rad
    quats = np.stack([km.quat_mul(yaw_quat(a), tilt) for a in (1.2, 1.5, 2.0)])
    rel = km.heading_relative(quats)
    assert km.yaw(rel[0]) == pytest.approx(0.0, abs=1e-9)
    assert km.yaw(rel[2]) - km.yaw(rel[0]) == pytest.approx(0.8, abs=1e-9)
    down = np.array([0.0, 0.0, -1.0])
    before = np.einsum("nji,j->ni", km.rotation(quats), down)
    after = np.einsum("nji,j->ni", km.rotation(rel), down)
    assert np.allclose(before, after)  # gravity in the body frame is unchanged


def test_gravity_error_detects_convention():
    quats = np.stack([km.quat_mul(yaw_quat(0.4), [np.cos(0.2), 0, np.sin(0.2), 0])])
    body_down = np.einsum("nji,j->ni", km.rotation(quats), np.array([0.0, 0.0, -1.0]))
    assert km.gravity_error(quats, body_down) < 1e-12
    world_down = np.einsum("nij,j->ni", km.rotation(quats), np.array([0.0, 0.0, -1.0]))
    assert km.gravity_error(quats, world_down) > 0.1


def test_xyaxes_is_orthonormal_and_looks_at_target():
    axes = np.array(km.xyaxes([2.0, 0.0, 1.0], [0.0, 0.0, 0.5])).reshape(2, 3)
    assert np.allclose(axes @ axes.T, np.eye(2))
    look = -np.cross(axes[0], axes[1])
    expected = np.array([-2.0, 0.0, -0.5]) / np.linalg.norm([2.0, 0.0, 0.5])
    assert np.allclose(look, expected)
    with pytest.raises(ValueError):
        km.xyaxes([0, 0, 3], [0, 0, 0])  # up parallel to view without an explicit up


def test_window_rows_and_hold_missing():
    frames = np.arange(10, 30)
    assert km.window_rows(frames, 12, 15).tolist() == [2, 3, 4]
    with pytest.raises(ValueError):
        km.window_rows(np.array([10, 11, 13]), 10, 13)
    values = np.array([[np.nan, 1.0], [1.0, 2.0], [np.nan, 3.0], [4.0, 4.0]])
    held, filled = km.hold_missing(values)
    assert filled == 2
    assert held.tolist() == [[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [4.0, 4.0]]


def test_qpos_frames_and_tile():
    qpos = km.qpos_frames(
        {"a": 8, "b": 7}, 9, ["a", "b"], np.array([[0.1, 0.2]]), np.array([[1, 0, 0, 0]]), 0.8
    )
    assert qpos[0].tolist() == [0, 0, 0.8, 1, 0, 0, 0, 0.2, 0.1]
    views = [np.full((2, 3, 3), i, dtype=np.uint8) for i in range(3)]
    grid = km.tile(views, 2)
    assert grid.shape == (4, 6, 3) and grid[2:, 3:].sum() == 0


def test_ffmpeg_command_keeps_clip_frame_numbers_and_strips_metadata(tmp_path):
    command = km.ffmpeg_replay_command(
        tmp_path / "R-000000_replay.mp4",
        1280,
        960,
        50,
        {"frame_font": "/f.ttf", "text_font": "/k.ttf"},
        {"codec": "libx264", "crf": 20, "threads": 1},
        [{"path": tmp_path / "banner.txt", "x": "(w-tw)/2", "y": "h-th-10", "size": 22}],
    )
    filters = command[command.index("-vf") + 1]
    assert "%{eif\\:n\\:d}" in filters and "textfile=" in filters
    assert "-map_metadata" in command and "1280x960" in command


def test_replay_config_pins_frozen_inputs():
    config = json.loads(CONFIG.read_text())
    validate("replay-config", config)
    for key in ("envelope_config", "clips_config"):
        assert rr.sha256(ROOT / config[key]["path"]) == config[key]["sha256"]
    assert config["heading"] == "clip_start"
    assert "헤딩: 클립 시작 기준" in config["banner"]["text"]
    assert set(config["layouts"]["judge"]["cameras"]) == {"front", "side", "top"}
    assert "head" in config["layouts"]["trial"]["cameras"]


def test_render_smoke_when_available():
    pytest.importorskip("mujoco")
    config = json.loads(CONFIG.read_text())
    if not Path(config["model"]["urdf"]).expanduser().exists():
        pytest.skip("model files are kept outside the repository")
    render = config["render"] | {"tile_width": 160, "tile_height": 120}
    names = config["layouts"]["trial"]["cameras"]
    scene = km.Scene(config["model"], render, config["cameras"], names)
    joints = [n for n in scene.qposadr if n.endswith("_joint")]
    qpos = km.qpos_frames(
        scene.qposadr, scene.model.nq, joints, np.zeros((2, len(joints))),
        np.array([[1, 0, 0, 0]] * 2), config["pelvis_height_m"],
    )  # fmt: skip
    views = next(scene.frames(qpos))
    scene.close()
    assert len(views) == 4 and all(v.shape == (120, 160, 3) and v.any() for v in views)


def test_find_video_checks_lfs_sha(tmp_path):
    import hashlib

    raw, extra = tmp_path / "raw", tmp_path / "extra"
    relative = "videos/chunk-000/ego/episode_000001.mp4"
    (extra / relative).parent.mkdir(parents=True)
    (extra / relative).write_bytes(b"video")
    (raw / "_provenance").mkdir(parents=True)
    digest = hashlib.sha256(b"video").hexdigest()
    tree = [{"path": relative, "lfs": {"oid": digest}}]
    (raw / "_provenance" / "video-tree.json").write_text(json.dumps(tree))
    path, sha = rr.find_video(raw, [str(extra)], "ego", 1)
    assert path == extra / relative and sha == digest
    with pytest.raises(FileNotFoundError):
        rr.find_video(raw, [], "ego", 1)
    (extra / relative).write_bytes(b"other")
    with pytest.raises(ValueError):
        rr.find_video(raw, [str(extra)], "ego", 1)
    with pytest.raises(ValueError):
        rr.find_video(raw, [str(extra)], "ego", 2)
