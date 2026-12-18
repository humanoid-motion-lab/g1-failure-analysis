"""T1-0: frame-level non-joint channels from a LeRobot v2.1 G1 release.

The joint series (observation.state / action.wbc) are already standardized by A02.
This module extracts the channels A02 dropped and the per-frame flags that need both
joint targets and URDF limits. It never writes into the raw release directory.
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

# Output column -> (source column, expected width).
VECTOR_CHANNELS = {
    "root_orientation_wxyz": ("observation.root_orientation", 4),
    "projected_gravity": ("observation.projected_gravity", 3),
    "eef_state": ("observation.eef_state", 14),
    "left_hand_command": ("teleop.left_hand_joints", 7),
    "smpl_joints": ("teleop.smpl_joints", 72),
    "smpl_pose": ("teleop.smpl_pose", 63),
    "vr_3pt_position": ("teleop.vr_3pt_position", 9),
    "vr_3pt_orientation": ("teleop.vr_3pt_orientation", 18),
}
SCALAR_CHANNELS = {
    "task_index": "task_index",
    "stream_mode": "teleop.stream_mode",
    "planner_mode": "teleop.planner_mode",
}
JOINT_CHANNELS = {"state": "observation.state", "wbc": "action.wbc"}
INDEX_COLUMNS = ("episode_index", "frame_index", "timestamp")
MISSING_INT = -1


def read_info(root):
    return json.loads((Path(root) / "meta" / "info.json").read_text(encoding="utf-8"))


def feature_names(info, key):
    names = info["features"][key]["names"]
    if isinstance(names, dict):
        (names,) = names.values()
    return list(names)


def check_feature_widths(info):
    """Fail early when the release layout differs from the expected widths."""
    widths = {src: width for src, width in VECTOR_CHANNELS.values()}
    joints = len(feature_names(info, JOINT_CHANNELS["wbc"]))
    widths |= {src: joints for src in JOINT_CHANNELS.values()}
    for source, width in widths.items():
        shape = info["features"][source]["shape"]
        if shape != [width]:
            raise ValueError(f"{source}: expected width {width}, release declares {shape}")
    return joints


def episode_files(root):
    files = sorted((Path(root) / "data").glob("chunk-*/episode_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No episode parquet files under {root}/data")
    return files


def vector(table, column, width):
    """Return an (n, width) float array and a mask of rows that are null or malformed."""
    values = table.column(column).combine_chunks()
    lengths = pc.fill_null(pc.list_value_length(values), 0).to_numpy(zero_copy_only=False)
    valid = lengths == width
    out = np.full((len(values), width), np.nan)
    if valid.any():
        kept = values.filter(pa.array(valid))
        flat = pc.list_flatten(kept).to_numpy(zero_copy_only=False).astype(float)
        out[valid] = flat.reshape(-1, width)
    missing = ~valid | np.isnan(out).any(axis=1)
    return out, missing


def scalar(table, column):
    """Return an int64 array with MISSING_INT for nulls, and the missing mask."""
    values = table.column(column).combine_chunks()
    missing = values.is_null().to_numpy(zero_copy_only=False)
    out = pc.fill_null(values, MISSING_INT).to_numpy(zero_copy_only=False).astype(np.int64)
    return out, missing


def urdf_limits(path, names):
    """Lower/upper position limits for each named joint, in URDF order of `names`."""
    limits = {}
    for joint in ET.parse(path).getroot().iter("joint"):
        limit = joint.find("limit")
        if limit is not None and joint.get("type") in ("revolute", "prismatic"):
            limits[joint.get("name")] = (float(limit.get("lower")), float(limit.get("upper")))
    missing = [name for name in names if name not in limits]
    if missing:
        raise ValueError(f"URDF lacks limits for: {missing}")
    lower, upper = np.array([limits[name] for name in names]).T
    return lower, upper


def exceeds_limits(values, lower, upper, tolerance=0.0):
    """Boolean (n, joints) mask of values outside [lower - tol, upper + tol]."""
    return (values < lower - tolerance) | (values > upper + tolerance)


def quaternion_norm_error(quaternions):
    return np.abs(np.linalg.norm(quaternions, axis=1) - 1.0)


def task_index_nonmonotonic(task_index):
    """Number of frames where the publisher task index decreases."""
    valid = task_index[task_index != MISSING_INT]
    return int((np.diff(valid) < 0).sum())


def extract_episode(table, lower, upper, urdf_tolerance=0.0):
    """Extract one episode. Returns (channels, joints, missing) dictionaries of arrays."""
    channels = {}
    missing = {}
    for name in INDEX_COLUMNS:
        if name == "timestamp":
            channels[name] = table.column(name).to_numpy().astype(float)
        else:
            channels[name] = table.column(name).to_numpy().astype(np.int64)
    for name, source in SCALAR_CHANNELS.items():
        channels[name], missing[name] = scalar(table, source)
    for name, (source, width) in VECTOR_CHANNELS.items():
        channels[name], missing[name] = vector(table, source, width)
    joints = {}
    for name, source in JOINT_CHANNELS.items():
        joints[name], missing[name] = vector(table, source, len(lower))
    flags = exceeds_limits(joints["wbc"], lower, upper, urdf_tolerance)
    flags[missing["wbc"]] = False
    channels["exceeds_urdf"] = flags
    channels["exceeds_urdf_any"] = flags.any(axis=1)
    return channels, joints, missing


def fixed_list(array):
    values = np.asarray(array)
    flat = pa.array(values.reshape(-1))
    return pa.FixedSizeListArray.from_arrays(flat, values.shape[1])


def to_table(channels):
    """Arrow table with scalar columns and fixed-size list columns for vectors/flags."""
    columns = {}
    for name, values in channels.items():
        columns[name] = fixed_list(values) if np.ndim(values) == 2 else pa.array(values)
    return pa.table(columns)


def concatenate(parts):
    keys = parts[0].keys()
    return {key: np.concatenate([part[key] for part in parts]) for key in keys}
