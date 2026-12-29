"""Window features on per-frame arrays. Pure functions, no file access.

Windows are [lo, hi) indices into the episode arrays. Features are observations; none of
them establishes a cause (no torque, contact force or bag position in the data).
"""

import numpy as np

FEATURES = [
    "F1_finger_residual_hold",
    "F2_finger_drift_hold",
    "F3_wrist_z_close",
    "F4_tilt_close_deg",
    "F5_exceed_urdf_fraction",
    "F6_lift_vz_max_closed",
    "F7_wrist_roll_close",
    "F8_wrist_pitch_close",
]


def run_starts(closed):
    """Index where the current closed run began, -1 where the hand is open."""
    closed = np.asarray(closed, bool)
    out = np.full(len(closed), -1)
    start = -1
    for k, c in enumerate(closed):
        if c and (k == 0 or not closed[k - 1]):
            start = k
        out[k] = start if c else -1
    return out


def hold_mask(closed, fps, hold_start_s, hold_length_s=None):
    """Closed frames at least hold_start_s after the latest closing edge.

    A run already closed at the window start counts from the window start.
    hold_length_s limits each run's hold part to that duration.
    """
    starts = run_starts(closed)
    since = np.arange(len(starts)) - starts
    mask = (starts >= 0) & (since >= round(hold_start_s * fps))
    if hold_length_s is not None:
        mask &= since < round((hold_start_s + hold_length_s) * fps)
    return mask


def tilt_deg(projected_gravity):
    g = np.asarray(projected_gravity, float)
    return np.degrees(np.arccos(np.clip(-g[:, 2], -1.0, 1.0)))


def window_features(arrays, lo, hi, fps, hold_start_s, hold_length_s=None):
    """Feature dict for one window. Missing features are absent (not imputed).

    arrays: position, target (frames x joints, finger/wrist columns named by index keys),
    closed, exceeds (frames x joints bool), eef_z, gravity, stream_mode, and index lists
    fingers, wrist_roll, wrist_pitch.
    """
    closed = np.asarray(arrays["closed"][lo:hi], bool)
    out = {
        "frames": hi - lo,
        "close_edges": int((np.diff(closed.astype(int)) == 1).sum()),
        "open_edges": int((np.diff(closed.astype(int)) == -1).sum()),
        "modes": sorted({int(m) for m in arrays["stream_mode"][lo:hi]}),
        "F5_exceed_urdf_fraction": float(np.asarray(arrays["exceeds"][lo:hi]).any(axis=1).mean()),
    }
    rises = np.flatnonzero(np.diff(closed.astype(int)) == 1) + 1
    if closed.size and closed[0]:
        rises = np.r_[0, rises]
    if not len(rises):
        return out
    first = lo + int(rises[0])
    out["F3_wrist_z_close"] = float(arrays["eef_z"][first])
    out["F4_tilt_close_deg"] = float(tilt_deg(arrays["gravity"][first : first + 1])[0])
    out["F7_wrist_roll_close"] = float(arrays["position"][first, arrays["wrist_roll"]])
    out["F8_wrist_pitch_close"] = float(arrays["position"][first, arrays["wrist_pitch"]])
    z = np.asarray(arrays["eef_z"], float)
    vz = np.gradient(z) * fps
    closed_idx = np.flatnonzero(closed) + lo
    out["F6_lift_vz_max_closed"] = float(np.nanmax(vz[closed_idx]))
    hold = np.flatnonzero(hold_mask(closed, fps, hold_start_s, hold_length_s)) + lo
    if len(hold):
        f = arrays["fingers"]
        res = np.abs(arrays["position"][hold][:, f] - arrays["target"][hold][:, f]).mean(axis=1)
        out["F1_finger_residual_hold"] = float(np.nanmedian(res))
        out["F2_finger_drift_hold"] = float(np.nanmax(np.ptp(arrays["position"][hold][:, f], 0)))
    return out


def band(values, percentiles):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if not len(v):
        return None
    low, high = np.percentile(v, percentiles)
    return {"low": float(low), "median": float(np.median(v)), "high": float(high), "n": len(v)}


def sign_test(pairs):
    """Exact one-sided sign test that control > failure; ties dropped. pairs: (fail, control)."""
    from scipy.stats import binomtest

    diffs = [c - f for f, c in pairs if c != f]
    k, n = sum(d > 0 for d in diffs), len(diffs)
    p = float(binomtest(k, n, 0.5, alternative="greater").pvalue) if n else None
    return {"n": n, "positive": k, "ties": len(pairs) - n, "p": p}
