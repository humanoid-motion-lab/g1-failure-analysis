"""Audit of teleop / observation / action channels over normal episodes only.

An element (one column of a vector channel) that is constant over every frame of every audited
episode, zero included, or missing in all of them, carries no signal in the normal data. A
difference in such an element between sessions would reflect recording setup, not behaviour,
so analysis metrics must not use it.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

PREFIXES = ("teleop.", "observation.", "action.")


def raw_root_for(episodes_jsonl):
    """Raw release root: the parent of meta/ (or the folder holding episodes.jsonl)."""
    folder = Path(episodes_jsonl).parent
    return folder.parent if folder.name == "meta" else folder


def episode_file(raw_root, episode):
    matches = sorted(Path(raw_root).glob(f"data/chunk-*/episode_{int(episode):06d}.parquet"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"episode {episode}: expected one raw parquet, found {len(matches)}"
        )
    return matches[0]


def element_names(raw_root):
    info = Path(raw_root) / "meta" / "info.json"
    if not info.exists():
        return {}
    names = {}
    for key, feature in json.loads(info.read_text(encoding="utf-8"))["features"].items():
        value = feature.get("names")
        if isinstance(value, dict):
            value = next(iter(value.values()), None)
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            names[key] = value
    return names


def _as_matrix(column):
    values = column.to_pylist()
    rows = [np.atleast_1d(np.asarray(v if v is not None else np.nan, dtype=float)) for v in values]
    return np.vstack(rows) if rows else np.empty((0, 0))


class Accumulator:
    """Per-element running min, max and non-missing count across episodes."""

    def __init__(self):
        self.state = {}

    def add(self, name, matrix):
        finite = ~np.isnan(matrix)
        low = np.where(finite, matrix, np.inf).min(axis=0)
        high = np.where(finite, matrix, -np.inf).max(axis=0)
        count = finite.sum(axis=0)
        if name in self.state:
            old_low, old_high, old_count = self.state[name]
            low, high, count = (
                np.minimum(old_low, low),
                np.maximum(old_high, high),
                old_count + count,
            )
        self.state[name] = (low, high, count)

    def rows(self, names=None):
        names = names or {}
        out = []
        for channel in sorted(self.state):
            low, high, count = self.state[channel]
            labels = names.get(channel, [])
            for i in range(len(low)):
                if count[i] == 0:
                    status, value = "all_missing", None
                elif low[i] == high[i]:
                    status, value = "constant", float(low[i])
                else:
                    status, value = "varies", None
                out.append(
                    {
                        "channel": channel,
                        "element": i,
                        "element_name": labels[i] if i < len(labels) else "",
                        "status": status,
                        "constant_value": value,
                        "non_missing_frames": int(count[i]),
                    }
                )
        return out


def audit_raw(raw_root, episodes):
    """Element rows and per-file SHA-256 for exactly the given (already allowed) episodes."""
    accumulator, files = Accumulator(), []
    for episode in sorted(episodes):
        path = episode_file(raw_root, episode)
        files.append(
            {
                "episode": int(episode),
                "path": str(path.relative_to(raw_root)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        table = pq.read_table(path)
        if "episode_index" in table.column_names:
            found = set(table.column("episode_index").to_pylist())
            if found != {int(episode)}:
                raise ValueError(f"{path.name}: episode_index {sorted(found)} != {episode}")
        for name in table.column_names:
            if name.startswith(PREFIXES) and "images" not in name:
                accumulator.add(name, _as_matrix(table.column(name)))
    return accumulator.rows(element_names(raw_root)), files


def no_signal(rows):
    """Elements without signal (constant or all missing), grouped by channel."""
    out = {}
    for row in rows:
        if row["status"] != "varies":
            out.setdefault(row["channel"], []).append(row["element"])
    return out
