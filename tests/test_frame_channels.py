"""T1-0 tests on synthetic LeRobot v2.1-shaped fixtures (SYNTHETIC_FIXTURE only)."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from g1_failure.preprocessing import frame_channels as fc
from g1_failure.preprocessing import frame_facts as ff
from g1_failure.preprocessing import t1_0
from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]
JOINTS = ["j0", "j1", "j2", "j3"]
RULE = {
    "stream_mode": 1,
    "smpl_pose_joints": [0, 1],
    "smpl_order_assumption": "fixture",
    "wbc_leg_slice": [0, 2],
    "block_frames": 5,
    "min_run_frames": 20,
    "min_blocks": 5,
    "min_median_activity": 1e-4,
    "match_rho": 0.5,
    "mismatch_rho": 0.2,
    "episode_fraction": 0.8,
    "min_evaluated_fraction": 0.5,
}


def config(**changes):
    record = {
        "schema_version": "0.1.0",
        "analysis_id": "A02",
        "run_label": "fixture",
        "data_category": "SYNTHETIC_FIXTURE",
        "dataset": {"id": "fixture", "revision": "fixture-rev"},
        "cohorts": {"reference": [0, 0], "induced": [1, 1]},
        "urdf": {"path": "", "version": "fixture"},
        "windows": None,
        "checks": {
            "quaternion_norm_tolerance": 1e-3,
            "urdf_tolerance_rad": 0.0,
            "tracking_gap_threshold_rad": 0.1,
            "hand_extreme_tolerance": 1e-3,
            "operator_lower_body": RULE,
        },
    }
    return record | changes


def write_urdf(path):
    joints = "".join(
        f'<joint name="{n}" type="revolute"><limit lower="-1" upper="1"/></joint>' for n in JOINTS
    )
    path.write_text(f'<robot name="fixture">{joints}</robot>')


def episode_columns(episode, frames, rng):
    t = np.arange(frames)
    drive = np.cumsum(rng.normal(size=frames)) * 0.01
    state = np.tile(drive[:, None], (1, 4)) * 0.5
    wbc = state.copy()
    wbc[:, 0] += drive  # legs follow the operator signal
    wbc[5, 3] = 1.5  # one target outside the URDF range
    smpl_pose = np.zeros((frames, 63))
    smpl_pose[:, 0:3] = drive[:, None]
    hand = np.where((t // 10 % 2)[:, None] == 1, 1.0, 0.0) * np.ones((1, 7))
    columns = {
        "observation.state": state,
        "action.wbc": wbc,
        "observation.root_orientation": np.tile([1.0, 0, 0, 0], (frames, 1)),
        "observation.projected_gravity": np.tile([0, 0, -1.0], (frames, 1)),
        "observation.eef_state": rng.normal(size=(frames, 14)),
        "teleop.left_hand_joints": hand,
        "teleop.smpl_joints": rng.normal(size=(frames, 72)),
        "teleop.smpl_pose": smpl_pose,
        "teleop.vr_3pt_position": rng.normal(size=(frames, 9)),
        "teleop.vr_3pt_orientation": rng.normal(size=(frames, 18)),
    }
    table = {k: pa.array(v.tolist(), type=pa.list_(pa.float64())) for k, v in columns.items()}
    table |= {
        "teleop.stream_mode": pa.array(np.where(t < frames - 20, 1, 3), type=pa.int32()),
        "teleop.planner_mode": pa.array(np.zeros(frames), type=pa.int32()),
        "task_index": pa.array(np.minimum(t // (frames // 5), 4)),
        "timestamp": pa.array(t / 50.0),
        "frame_index": pa.array(t),
        "episode_index": pa.array(np.full(frames, episode)),
    }
    return table


def make_release(root, episodes=2, frames=120, mutate=None):
    rng = np.random.default_rng(0)
    features = {"observation.state": [4], "action.wbc": [4]}
    features |= {src: [w] for src, w in fc.VECTOR_CHANNELS.values()}
    info = {
        "total_frames": episodes * frames,
        "total_episodes": episodes,
        "features": {
            key: {"shape": shape, "names": JOINTS if shape == [4] else None}
            for key, shape in features.items()
        },
    }
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "meta" / "episodes.jsonl").write_text("")
    (root / "data" / "chunk-000").mkdir(parents=True)
    for episode in range(episodes):
        columns = episode_columns(episode, frames, rng)
        if mutate:
            mutate(columns)
        pq.write_table(
            pa.table(columns), root / "data" / "chunk-000" / f"episode_{episode:06d}.parquet"
        )


@pytest.fixture
def release(tmp_path):
    root = tmp_path / "raw"
    make_release(root)
    write_urdf(tmp_path / "fixture.urdf")
    cfg = config(urdf={"path": str(tmp_path / "fixture.urdf"), "version": "fixture"})
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return root, tmp_path / "config.json"


def run_fixture(root, config_path, tmp_path):
    return t1_0.run(
        config_path,
        root,
        tmp_path / "outputs",
        tmp_path / "derived",
        ["frame-channels"],
        ROOT / "uv.lock",
    )


def test_repository_config_is_valid():
    record = json.loads((ROOT / "configs" / "t1_0_frame_channels.json").read_text())
    validate("frame-channels-config", record)


def test_roundtrip_and_run_record(release, tmp_path):
    root, config_path = release
    out = run_fixture(root, config_path, tmp_path)
    record = json.loads((out / "run.json").read_text())
    validate("run", record)
    assert record["data_category"] == "SYNTHETIC_FIXTURE"
    assert all(test["status"] == "PASS" for test in record["tests"])
    parquet = Path(record["generated_files"][0]["path"])
    assert parquet.is_relative_to(tmp_path / "derived")
    table = pq.read_table(parquet)
    assert table.num_rows == 240
    quats = np.array(table.column("root_orientation_wxyz").to_pylist())
    np.testing.assert_array_equal(quats, np.tile([1.0, 0, 0, 0], (240, 1)))
    flags = np.array(table.column("exceeds_urdf").to_pylist())
    assert flags.sum() == 2 and flags[5, 3] and flags[125, 3]
    assert record["config"]["sha256"] == t1_0.sha256(config_path)


def test_quaternion_norm_error():
    q = np.array([[1.0, 0, 0, 0], [2.0, 0, 0, 0]])
    np.testing.assert_allclose(fc.quaternion_norm_error(q), [0.0, 1.0])


def test_task_index_monotonicity():
    assert fc.task_index_nonmonotonic(np.array([0, 0, 1, 2, 2, 4])) == 0
    assert fc.task_index_nonmonotonic(np.array([0, 1, 2, 1, 2])) == 1
    assert fc.task_index_nonmonotonic(np.array([0, fc.MISSING_INT, 1])) == 0


def test_missing_cells_are_nan_and_counted():
    table = pa.table(
        {"v": pa.array([[1.0, 2.0], None, [3.0], [4.0, None]], type=pa.list_(pa.float64()))}
    )
    values, missing = fc.vector(table, "v", 2)
    assert missing.tolist() == [False, True, True, True]
    np.testing.assert_array_equal(values[0], [1.0, 2.0])
    assert np.isnan(values[1]).all() and np.isnan(values[2]).all()


def test_missing_cell_fails_run_check(tmp_path):
    def drop_gravity(columns):
        values = columns["observation.projected_gravity"].to_pylist()
        values[3] = None
        columns["observation.projected_gravity"] = pa.array(values, type=pa.list_(pa.float64()))

    make_release(tmp_path / "raw", mutate=drop_gravity)
    write_urdf(tmp_path / "fixture.urdf")
    cfg = config(urdf={"path": str(tmp_path / "fixture.urdf"), "version": "fixture"})
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    out = run_fixture(tmp_path / "raw", tmp_path / "config.json", tmp_path)
    record = json.loads((out / "run.json").read_text())
    check = next(t for t in record["tests"] if t["name"] == "no-missing-channels")
    assert check["status"] == "FAIL" and record["results"]["status"] == "FAIL"


def test_exceeds_limits_and_rates():
    values = np.array([[0.0, 1.2], [-1.5, 0.5], [1.0, 1.0]])
    mask = fc.exceeds_limits(values, np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
    assert mask.tolist() == [[False, True], [True, False], [False, False]]
    rates = ff.per_joint_mode_rate(mask, np.array([1, 1, 3]), ["a", "b"], "rate")
    overall = rates[rates["stream_mode"] == "ALL"].set_index("joint")["rate"]
    assert overall["a"] == pytest.approx(1 / 3)
    mode3 = rates[rates["stream_mode"] == 3]
    assert mode3["rate"].tolist() == [0.0, 0.0]


def test_hand_command_binary_summary():
    command = np.repeat([[0.0] * 7, [1.0] * 7], 50, axis=0)
    summary = ff.hand_command_summary(command, np.zeros(100, dtype=bool))
    assert summary["unique_vectors"] == 2
    assert summary["top_two_vector_fraction"] == 1.0
    assert summary["all_joints_at_extreme_fraction"] == 1.0


def test_mode_runs_and_windows():
    mode = np.array([1, 1, 1, 2, 1, 1, 3, 3])
    assert ff.mode_runs(mode, 1, 2) == [(0, 3), (4, 6)]
    import pandas as pd

    frames = pd.DataFrame(
        {"episode_index": 0, "frame_index": range(8), "stream_mode": mode, "cohort": "x"}
    )
    windows = pd.DataFrame([{"episode_index": 0, "label": "w", "first_frame": 2, "last_frame": 4}])
    counts = ff.mode_in_windows(frames, windows).set_index("stream_mode")["frames"]
    assert counts.to_dict() == {1: 2, 2: 1}


@pytest.mark.parametrize("kind, expected", [("shared", "MATCH"), ("independent", "MISMATCH")])
def test_lower_body_decision(kind, expected):
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(5):
        bursts = np.repeat(rng.exponential(size=200), 5)
        signal = np.cumsum(bursts * rng.choice([-1, 1], size=1000)) * 0.01
        other = np.cumsum(np.repeat(rng.exponential(size=200), 5)) * 0.01
        smpl = np.zeros((1000, 63))
        smpl[:, 0] = signal
        wbc = np.zeros((1000, 4))
        wbc[:, 0] = signal if kind == "shared" else other
        rows.append(ff.lower_body_episode(smpl, wbc, np.ones(1000, dtype=int), RULE))
    assert all(r["status"] == "EVALUATED" for r in rows)
    assert ff.lower_body_decision(rows, RULE)["decision"] == expected


def test_lower_body_inactive_operator_is_undetermined():
    smpl = np.zeros((300, 63))
    wbc = np.cumsum(np.ones((300, 4)), axis=0)
    row = ff.lower_body_episode(smpl, wbc, np.ones(300, dtype=int), RULE)
    assert row["status"] == "SMPL_INACTIVE"
    assert ff.lower_body_decision([row], RULE)["decision"] == "UNDETERMINED"
