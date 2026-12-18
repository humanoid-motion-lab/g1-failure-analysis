"""L3 tracking deviation: (wbc - state) relative to the normal reference in the same bin."""

import numpy as np


def reference_stats(per_episode, episodes, min_reference):
    """{bin: dict(median, mad, n_episodes)} pooled over the given episodes' frames."""
    stats = {}
    for b in sorted({b for e in episodes for b in per_episode[e]}):
        parts = [per_episode[e][b] for e in episodes if b in per_episode[e]]
        stacked = np.concatenate(parts)
        median = np.nanmedian(stacked, axis=0)
        mad = np.nanmedian(np.abs(stacked - median), axis=0)
        stats[b] = {"median": median, "mad": mad, "n_episodes": len(parts)}
    return {b: s for b, s in stats.items() if s["n_episodes"] >= min_reference}


def robust_z(values, bins, stats, usable_bins, mad_floor):
    """(frames, joints) robust z; NaN where the bin is not usable."""
    z = np.full(values.shape, np.nan)
    for b in usable_bins:
        if b not in stats:
            continue
        rows = bins == b
        scale = 1.4826 * stats[b]["mad"] + mad_floor
        z[rows] = (values[rows] - stats[b]["median"]) / scale
    return z


def part_summary(z, parts):
    """Per part: frame-wise RMS of z over its joints, then episode median and p95."""
    out = {}
    for part, columns in parts.items():
        block = z[:, columns]
        block = block[np.isfinite(block).any(axis=1)]
        rms = np.sqrt(np.nanmean(block**2, axis=1)) if len(block) else np.array([])
        out[part] = {
            "median": float(np.median(rms)) if len(rms) else float("nan"),
            "p95": float(np.percentile(rms, 95)) if len(rms) else float("nan"),
            "frames": int(len(rms)),
        }
    return out
