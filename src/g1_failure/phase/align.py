"""Alignment for criterion A (pick start) and criterion B (hand-close edge).

The hand-close signal is used only to place the alignment anchor and to mark frames
after the attempt's release. It never becomes a comparison feature (taxonomy v1).
"""

from dataclasses import dataclass

import numpy as np


def debounce(closed, max_open_gap):
    """Fill open gaps shorter than max_open_gap frames that sit between two closures."""
    closed = np.asarray(closed, dtype=bool).copy()
    n, i = len(closed), 0
    while i < n:
        if closed[i]:
            i += 1
            continue
        j = i
        while j < n and not closed[j]:
            j += 1
        if 0 < i and j < n and j - i < max_open_gap:
            closed[i:j] = True
        i = j
    return closed


def closures(closed):
    """List of (rise, release) indices; release is the first open index or len(closed)."""
    padded = np.concatenate([[False], closed, [False]]).astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return [(int(s), int(e)) for s, e in zip(edges[::2], edges[1::2], strict=True)]


def select_closure(spans, frame, pick_start, pick_end, rule):
    """Pick the anchor closure whose rising edge lies in [pick_start, pick_end).

    Duration is measured to the actual release (or episode end), not to the pick boundary.
    """
    inside = [(s, e) for s, e in spans if pick_start <= frame[s] < pick_end]
    if not inside:
        return None, 0
    if rule == "first":
        return inside[0], len(inside)
    if rule == "longest":
        return max(inside, key=lambda span: (span[1] - span[0], -span[0])), len(inside)
    raise ValueError(f"unknown edge rule {rule}")


@dataclass
class Alignment:
    anchor_frame: int
    bins: np.ndarray  # per frame bin index, -1 when not used
    post_release: np.ndarray  # per frame bool (criterion B only)
    n_edges: int  # alignment metadata only
    rel_frames: np.ndarray = None  # per frame offset from the anchor in frames


def align(episode, spec, fps):
    """Bin every frame of an episode for one criterion; -1 marks unused frames."""
    frame = episode.frame
    n_edges = 0
    release = None
    if spec["anchor"] == "pick_start":
        anchor = episode.pick_start
    elif spec["anchor"] == "close_edge":
        closed = debounce(episode.hand_closed, spec["debounce_frames"])
        chosen, n_edges = select_closure(
            closures(closed), frame, episode.pick_start, episode.pick_end, spec["edge_rule"]
        )
        if chosen is None:
            return None
        anchor = int(frame[chosen[0]])
        release = int(frame[chosen[1]]) if chosen[1] < len(frame) else None
    else:
        raise ValueError(f"unknown anchor {spec['anchor']}")
    return align_at(episode, spec, anchor, release, fps, n_edges=n_edges)


def align_at(episode, spec, anchor, release, fps, last_frame=None, n_edges=0):
    """Bin frames around an explicit anchor frame.

    release: frame of the anchor closure's release (frames at or after it are post-release);
    None means no release inside the episode. last_frame: optional inclusive upper bound
    (e.g. the end of a judged attempt). Frames outside the publisher pick phase are unused.
    """
    frame = episode.frame
    in_pick = (frame >= episode.pick_start) & (frame < episode.pick_end)
    post_release = frame >= release if release is not None else np.zeros(len(frame), dtype=bool)
    start = anchor - round(spec["window_s"][0] * fps)
    end = anchor + round(spec["window_s"][1] * fps)
    usable = in_pick & (frame >= start) & (frame < end) & ~post_release
    if last_frame is not None:
        usable &= frame <= last_frame
    bins = np.where(usable, (frame - start) // spec["bin_frames"], -1)
    return Alignment(
        anchor, bins.astype(int), post_release & (frame < end), n_edges, frame - anchor
    )


def progress(frame, start, end):
    """Publisher phase progress in [0, 1) for frames inside [start, end)."""
    return (np.asarray(frame) - start) / (end - start)
