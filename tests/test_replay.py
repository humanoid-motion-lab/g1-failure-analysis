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
    assert config["layouts"]["judge"]["cameras"] == ["front", "side", "top", "head"]
    assert config["banner"]["text"].startswith("골반 높이: 발·무릎 접지 추정 · 수평 위치 고정")
    assert "골반 높이를 따라감" in config["banner"]["text"]
    height = config["pelvis_height"]
    assert height["smoothing"]["frames"] % 2 == 1
    assert "분석 지표" in height["note"] and "쓰지 않는다" in height["note"]
    assert not any(k in b for b in height["contact_bodies"] for k in ("hand", "wrist", "elbow"))
    assert "head" in config["layouts"]["trial"]["cameras"]


def test_cameras_follow_card_and_pelvis_height_and_banner_is_gui_only():
    config = json.loads(CONFIG.read_text())
    head = config["cameras"]["head"]
    assert head["frame"] == "body" and head["body"] == "torso_link"
    assert head["pos"] == [0.06, 0.0, 0.45]
    assert "(0.06, 0.00, 0.45) m, pitched 47.6 degrees down" in head["source"]["text"]
    direction = np.subtract(head["target"], head["pos"])
    pitch = np.degrees(np.arctan2(-direction[2], np.hypot(direction[0], direction[1])))
    assert abs(pitch - 47.6) < 0.01 and direction[1] == 0
    assert head["label"] == "머리 카메라 위치(데이터 카드 값)"
    assert config["render"]["tile_width"] == 640 and config["render"]["tile_height"] == 480
    for name in ("front", "side"):
        cam = config["cameras"][name]
        assert cam["track"] == "pelvis_height"
        assert abs(np.hypot(cam["pos"][0], cam["pos"][1]) - 1.6) < 1e-9
    assert config["banner"]["placement"] == "gui_only"
    assert rr.screen_texts(config, "judge") == [
        config["cameras"][n]["label"] for n in config["layouts"]["judge"]["cameras"]
    ]
    assert not any(light["dir"][:2] == [0, 0] for light in config["scene"]["lights"])
    assert config["scene"]["floor"]["reflectance"] == 0


def test_render_smoke_when_available():
    pytest.importorskip("mujoco")
    config = json.loads(CONFIG.read_text())
    if not Path(config["model"]["urdf"]).expanduser().exists():
        pytest.skip("model files are kept outside the repository")
    render = config["render"] | {"tile_width": 160, "tile_height": 120}
    names = config["layouts"]["trial"]["cameras"]
    scene = km.Scene(config["model"], render, config["cameras"], names, config["scene"])
    joints = [n for n in scene.qposadr if n.endswith("_joint")]
    qpos = km.qpos_frames(
        scene.qposadr, scene.model.nq, joints, np.zeros((2, len(joints))),
        np.array([[1, 0, 0, 0]] * 2), 0.0,
    )  # fmt: skip
    lowest = scene.lowest_points(qpos, config["pelvis_height"]["contact_bodies"])
    heights, _ = km.ground_heights(lowest, 1)
    # Zero joint angles: straight legs, the pelvis about 0.7-0.85 m above the soles.
    assert np.all((heights > 0.6) & (heights < 0.9))
    qpos[:, 2] = heights
    after = scene.lowest_points(qpos, config["pelvis_height"]["contact_bodies"]) + heights
    assert np.allclose(after, 0.0, atol=1e-9)
    views = next(scene.frames(qpos, heights))
    front = scene.model.camera("front").id
    assert np.isclose(
        scene.data.cam_xpos[front][2], config["cameras"]["front"]["pos"][2] + heights[0]
    )
    coverage, cut = scene.vertical_coverage(qpos, heights, ["front", "side"], 1)
    scene.close()
    assert len(views) == 4 and all(v.shape == (120, 160, 3) and v.any() for v in views)
    assert all(0 < c.min() <= 1 for c in coverage.values()) and set(cut) == {"front", "side"}


def test_moving_median_is_centred_and_edge_padded():
    values = [0.0, 0.0, 9.0, 0.0, 0.0, 1.0, 1.0]
    assert km.moving_median(values, 1).tolist() == values
    assert km.moving_median(values, 3).tolist() == [0, 0, 0, 0, 0, 1, 1]
    assert km.moving_median([5.0, 1.0, 2.0], 5).tolist() == [5.0, 2.0, 2.0]
    with pytest.raises(ValueError):
        km.moving_median(values, 4)


def test_ground_heights_put_lowest_point_on_floor_and_smooth():
    lowest = np.array([-0.79, -0.79, -0.50, -0.79, -0.79])
    smoothed, raw = km.ground_heights(lowest, 3)
    assert raw.tolist() == [0.79, 0.79, 0.50, 0.79, 0.79]
    assert np.allclose(smoothed, 0.79)
    with pytest.raises(ValueError):
        km.ground_heights([np.nan, -0.7], 1)


def test_qpos_frames_accept_per_frame_heights():
    qpos = km.qpos_frames({"j": 7}, 8, ["j"], np.zeros((3, 1)), [[1, 0, 0, 0]] * 3, [0.7, 0.8, 0.9])
    assert qpos[:, 2].tolist() == [0.7, 0.8, 0.9]
    assert not qpos[:, :2].any()


def test_layout_sidecar_has_tile_positions_only():
    labels = {"front": "정면", "side": "측면", "top": "위", "head": "머리"}
    layout = km.layout_sidecar(["front", "side", "top", "head"], labels, 2, 640, 480)
    assert (layout["columns"], layout["rows"]) == (2, 2)
    assert [(v["id"], v["column"], v["row"]) for v in layout["views"]] == [
        ("front", 0, 0), ("side", 1, 0), ("top", 0, 1), ("head", 1, 1),
    ]  # fmt: skip
    assert set(layout) == {"columns", "rows", "tile_width", "tile_height", "views"}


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
