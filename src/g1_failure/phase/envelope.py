"""Normal envelopes (median and quantile band per bin) and leave-one-out calibration."""

import numpy as np


def pooled_bins(values, bins):
    """{bin: (frames, joints) array} for frames with bin >= 0."""
    return {int(b): values[bins == b] for b in np.unique(bins[bins >= 0])}


def build(per_episode, episodes, quantiles, coverage_min, min_reference):
    """Envelope from the given episodes' pooled frames.

    per_episode: {episode: {bin: (frames, joints)}}
    Returns {bin: dict(median, low, high, n_episodes, defined)} for every bin seen.
    """
    all_bins = sorted({b for e in episodes for b in per_episode[e]})
    envelope = {}
    for b in all_bins:
        parts = [per_episode[e][b] for e in episodes if b in per_episode[e]]
        stacked = np.concatenate(parts)
        n_episodes = len(parts)
        defined = n_episodes / len(episodes) >= coverage_min and n_episodes >= min_reference
        low, median, high = np.nanquantile(stacked, [quantiles[0], 0.5, quantiles[1]], axis=0)
        envelope[b] = {
            "median": median,
            "low": low,
            "high": high,
            "n_episodes": n_episodes,
            "defined": defined,
        }
    return envelope


def defined_prefix(envelope):
    """Bins up to the first undefined bin (coverage truncation is a contiguous range)."""
    kept = []
    for b in sorted(envelope):
        if not envelope[b]["defined"]:
            break
        kept.append(b)
    return set(kept)


def out_of_band(values, bins, envelope, usable_bins):
    """(frames, joints) bool; frames in unusable bins are False and marked in the mask."""
    out = np.zeros(values.shape, dtype=bool)
    evaluated = np.zeros(len(values), dtype=bool)
    for b in usable_bins:
        rows = bins == b
        if not rows.any():
            continue
        band = envelope[b]
        out[rows] = (values[rows] < band["low"]) | (values[rows] > band["high"])
        evaluated[rows] = True
    return out, evaluated


def longest_run(flags, evaluated):
    """Longest run of consecutive evaluated frames with flag True, per column."""
    flags = flags & evaluated[:, None]
    best = np.zeros(flags.shape[1], dtype=int)
    current = np.zeros(flags.shape[1], dtype=int)
    for row, ok in zip(flags, evaluated, strict=True):
        current = np.where(row, current + 1, 0) if ok else np.zeros_like(current)
        best = np.maximum(best, current)
    return best


def leave_one_out(per_episode, values, bins, episodes, parts, spec, joint_labels=None):
    """Per held-out episode: longest out-of-band run per part and frame-level out rate."""
    rows, envelopes = [], {}
    for held in episodes:
        others = [e for e in episodes if e != held]
        envelope = build(
            per_episode, others, spec["quantiles"], spec["coverage_min"], spec["min_reference"]
        )
        envelopes[held] = envelope
        usable = defined_prefix(envelope)
        out, evaluated = out_of_band(values[held], bins[held], envelope, usable)
        runs = longest_run(out, evaluated)
        row = {"episode": held, "evaluated_frames": int(evaluated.sum())}
        for part, columns in parts.items():
            row[f"{part}_longest_run"] = int(runs[columns].max()) if evaluated.any() else 0
            row[f"{part}_out_rate"] = (
                float(out[evaluated][:, columns].mean()) if evaluated.any() else float("nan")
            )
        for j, label in enumerate(joint_labels or []):
            row[f"joint_out_rate:{label}"] = (
                float(out[evaluated][:, j].mean()) if evaluated.any() else float("nan")
            )
        rows.append(row)
    return rows, envelopes


def false_alarm_table(rows, parts, candidates):
    table = []
    for k in candidates:
        entry = {"k": k}
        any_part = np.zeros(len(rows), dtype=bool)
        for part in parts:
            hit = np.array([r[f"{part}_longest_run"] >= k for r in rows])
            entry[f"{part}_false_alarm"] = float(hit.mean())
            any_part |= hit
        entry["any_part_false_alarm"] = float(any_part.mean())
        table.append(entry)
    return table


def choose_k(table, parts, alpha):
    """Smallest k with every part's LOO false-alarm rate <= alpha; None if none qualifies."""
    for entry in table:
        if all(entry[f"{part}_false_alarm"] <= alpha for part in parts):
            return entry["k"]
    return None


def per_part_min_k(table, parts, alpha):
    return {
        part: next((e["k"] for e in table if e[f"{part}_false_alarm"] <= alpha), None)
        for part in parts
    }


def stability(full, loo_envelopes, usable, threshold):
    """Max change of median/low/high across LOO envelopes, relative to the full band width."""
    rows = []
    for b in sorted(usable):
        width = full[b]["high"] - full[b]["low"]
        width = np.where(width > 0, width, np.nan)
        worst = np.zeros_like(width)
        for envelope in loo_envelopes.values():
            if b not in envelope:
                continue
            for key in ("median", "low", "high"):
                worst = np.fmax(worst, np.abs(envelope[b][key] - full[b][key]) / width)
        rows.append(worst)
    worst = np.array(rows)
    return {
        "max_relative_change": float(np.nanmax(worst)) if worst.size else float("nan"),
        "unstable_fraction": float(np.nanmean(worst > threshold)) if worst.size else float("nan"),
        "per_bin_max": np.nanmax(worst, axis=1).tolist() if worst.size else [],
    }


def envelope_difference(a, b, usable):
    """Max absolute and band-relative difference of median/low/high between two envelopes."""
    absolute, relative = 0.0, 0.0
    for bin_ in sorted(usable):
        if bin_ not in a or bin_ not in b:
            continue
        width = a[bin_]["high"] - a[bin_]["low"]
        width = np.where(width > 0, width, np.nan)
        for key in ("median", "low", "high"):
            delta = np.abs(a[bin_][key] - b[bin_][key])
            absolute = max(absolute, float(np.nanmax(delta)))
            relative = max(relative, float(np.nanmax(delta / width)))
    return {"max_abs_rad": absolute, "max_relative_to_band": relative}
