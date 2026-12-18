"""Load per-episode arrays for allowed episodes only.

Inputs are the A02 long-format joint series and the T1-0 frame channels. Both are read
with a pyarrow filter on the requested episodes, and the result is re-checked so that no
other episode can enter downstream code.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from g1_failure.reference.split import ForbiddenEpisodeError


@dataclass
class Episode:
    episode: int
    frame: np.ndarray  # (n,) frame index, sorted
    position: np.ndarray  # (n, joints) observation.state [rad]
    target: np.ndarray  # (n, joints) action.wbc [rad]
    stream_mode: np.ndarray  # (n,)
    hand_closed: np.ndarray  # (n,) bool, alignment only
    exceeds_urdf: np.ndarray  # (n, joints) bool
    pick_start: int  # frame of publisher walk_end
    pick_end: int  # frame of publisher pick_end (exclusive)
    task_index: np.ndarray = None  # (n,) publisher task index
    extra: dict = None  # optional extra frame channels, e.g. smpl_pose, vr_3pt_position


def read_meta(episodes_jsonl):
    lines = Path(episodes_jsonl).read_text(encoding="utf-8").splitlines()
    return {m["episode_index"]: m for m in map(json.loads, lines)}


def load_episodes(
    a02_path, channels_path, meta, episodes, joint_names, fps, extra=(), hand_elements=None
):
    """Return {episode: Episode} for exactly the requested (already allowed) episodes.

    hand_elements: teleop.left_hand_joints elements used for the hand-closed signal
    (None = all seven, as in the v4 calibration and confirmation).
    """
    wanted = sorted(int(e) for e in episodes)
    series = pq.read_table(
        a02_path,
        columns=["episode_id", "timestamp_s", "joint_id", "position_rad", "target_rad"],
        filters=[("episode_id", "in", [str(e) for e in wanted])],
    )
    channels = pq.read_table(
        channels_path,
        columns=[
            "episode_index",
            "frame_index",
            "stream_mode",
            "left_hand_command",
            "exceeds_urdf",
            *(["task_index"] if "task_index" in pq.read_schema(channels_path).names else []),
            *extra,
        ],
        filters=[("episode_index", "in", wanted)],
    )
    got = sorted({int(e) for e in pc.unique(series["episode_id"]).to_pylist()})
    got_channels = sorted(pc.unique(channels["episode_index"]).to_pylist())
    if got != wanted or got_channels != wanted:
        raise ForbiddenEpisodeError(
            f"loaded episodes differ from request: series {got}, channels {got_channels}"
        )
    frame = series.to_pandas()
    frame["frame"] = np.rint(frame["timestamp_s"] * fps).astype(int)
    order = {name: i for i, name in enumerate(joint_names)}
    frame["j"] = frame["joint_id"].map(order)
    if frame["j"].isna().any():
        raise ValueError("A02 joint ids differ from the configured joint names")
    out = {}
    channel_frame = channels.to_pandas()
    for episode in wanted:
        rows = frame[frame["episode_id"] == str(episode)]
        frames = np.sort(rows["frame"].unique())
        index = np.searchsorted(frames, rows["frame"].to_numpy())
        joints = rows["j"].to_numpy().astype(int)
        position = np.full((len(frames), len(joint_names)), np.nan)
        target = np.full_like(position, np.nan)
        position[index, joints] = rows["position_rad"].to_numpy()
        target[index, joints] = rows["target_rad"].to_numpy()
        ch = channel_frame[channel_frame["episode_index"] == episode].sort_values("frame_index")
        if not np.array_equal(ch["frame_index"].to_numpy(), frames):
            raise ValueError(f"episode {episode}: frame index mismatch between inputs")
        hand = np.stack(ch["left_hand_command"].to_numpy())
        if hand_elements is not None:
            hand = hand[:, list(hand_elements)]
        boundaries = meta[episode]["phase_boundaries_s"]
        out[episode] = Episode(
            episode=episode,
            frame=frames,
            position=position,
            target=target,
            stream_mode=ch["stream_mode"].to_numpy(),
            hand_closed=np.abs(hand).sum(axis=1) > 0,
            exceeds_urdf=np.stack(ch["exceeds_urdf"].to_numpy()).astype(bool),
            pick_start=round(boundaries[0] * fps),
            pick_end=round(boundaries[1] * fps),
            task_index=ch["task_index"].to_numpy() if "task_index" in ch else None,
            extra={name: np.stack(ch[name].to_numpy()) for name in extra},
        )
    return out
