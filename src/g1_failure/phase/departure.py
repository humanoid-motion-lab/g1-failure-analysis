"""Departure rule v2: baseline-corrected part scores and per-part threshold calibration.

Each episode's own baseline (mean over a fixed window relative to the anchor) is removed
per joint, robust z is computed against the reference in the same bin, and the frame-wise
RMS over a part's joints is that part's score. A part departs when its score exceeds c
for at least k consecutive evaluated frames; c is calibrated per part by leave-one-out.
"""

import numpy as np


def baseline_correct(values, rel_frames, usable, baseline_frames):
    """Subtract the per-joint mean over baseline frames; return (corrected, baseline_mask).

    usable: frames that may contribute (in pick phase, not post-release, inside the window).
    Returns (None, mask) when the episode has no usable baseline frame.
    """
    start, end = baseline_frames
    mask = usable & (rel_frames >= start) & (rel_frames < end)
    if not mask.any():
        return None, mask
    baseline = np.nanmean(values[mask], axis=0)
    return values - baseline, mask


def part_rms(z, parts):
    """(frames, parts) RMS of z over each part's joints; NaN where nothing is evaluated."""
    out = np.full((len(z), len(parts)), np.nan)
    for i, columns in enumerate(parts.values()):
        block = z[:, columns]
        ok = np.isfinite(block).any(axis=1)
        out[ok, i] = np.sqrt(np.nanmean(block[ok] ** 2, axis=1))
    return out


def runs_above(score, threshold):
    """[(start, length)] of consecutive finite frames with score > threshold."""
    above = np.isfinite(score) & (score > threshold)
    padded = np.concatenate([[False], above, [False]]).astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return [(int(s), int(e - s)) for s, e in zip(edges[::2], edges[1::2], strict=True)]


def departure(score, threshold, k):
    """(flagged, start of first run >= k, first frame above threshold) for one part score."""
    runs = runs_above(score, threshold)
    first_any = runs[0][0] if runs else None
    qualifying = [start for start, length in runs if length >= k]
    return bool(qualifying), (qualifying[0] if qualifying else None), first_any


def calibrate_thresholds(scores, part_names, grid, k, alpha):
    """Per-part smallest c on the grid with LOO false-alarm <= alpha.

    scores: {episode: (frames, parts) held-out part scores}
    Returns (table rows per c, {part: c or None}).
    """
    episodes = sorted(scores)
    table = []
    for c in grid:
        row = {"c": c}
        flags = np.zeros((len(episodes), len(part_names)), dtype=bool)
        for i, e in enumerate(episodes):
            for j in range(len(part_names)):
                flags[i, j] = departure(scores[e][:, j], c, k)[0]
        for j, part in enumerate(part_names):
            row[f"{part}_false_alarm"] = float(flags[:, j].mean())
        table.append(row)
    chosen = {
        part: next((r["c"] for r in table if r[f"{part}_false_alarm"] <= alpha), None)
        for part in part_names
    }
    return table, chosen


def any_part_false_alarm(scores, part_names, chosen, k):
    """Fraction of episodes flagged in at least one part at the chosen per-part c."""
    if any(chosen[p] is None for p in part_names):
        return None
    hits = []
    for e in sorted(scores):
        hits.append(
            any(departure(scores[e][:, j], chosen[p], k)[0] for j, p in enumerate(part_names))
        )
    return float(np.mean(hits))
