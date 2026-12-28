"""Privileged ground-truth outcome of one synthetic grasp run (pure numpy).

Event indices are control steps (50 Hz). Events after the set-down (release phase) are ignored."""

import numpy as np

PRIORITY = ["FALL", "NO_CONTACT", "ONE_HAND", "DROP", "LIFT_SLIP", "TOPPLE"]
TRANSIENT = ("ONE_HAND", "TOPPLE")  # did not end the hold when the run still succeeded
FALL_PELVIS_Z, FALL_TILT_DEG = 0.5, 40.0
CONTACT_N, ONE_HAND_LOW_N, ONE_HAND_HIGH_N, ONE_HAND_STEPS = 1.0, 0.5, 2.0, 25
LIFTED_M, DROPPED_M, TOPPLE_DEG, SUCCESS_LIFT_FRACTION = 0.05, 0.02, 45.0, 0.6


def label(series, box_rest_z, lift_m):
    """series: dict of arrays phase, box_z, f_L, f_R, pelvis_z, tilt, box_tilt (one value per step).
    Returns (primary_label, {event: first_step})."""
    keep = ~np.isin(series["phase"], ["release"])
    ph = np.asarray(series["phase"])[keep]
    bz = np.asarray(series["box_z"], float)[keep] - box_rest_z
    fl = np.asarray(series["f_L"], float)[keep]
    fr = np.asarray(series["f_R"], float)[keep]
    pel = np.asarray(series["pelvis_z"], float)[keep]
    tilt = np.asarray(series["tilt"], float)[keep]
    btilt = np.asarray(series["box_tilt"], float)[keep]
    ev = {}
    fall = np.where((pel < FALL_PELVIS_Z) | (tilt > FALL_TILT_DEG))[0]
    if len(fall):
        ev["FALL"] = int(fall[0])
    sq = np.where(ph == "squeeze")[0]
    up = np.where(np.isin(ph, ["lift", "hold"]))[0]
    if (fl[sq] + fr[sq]).max() < CONTACT_N and (fl[up] + fr[up]).max() < CONTACT_N:
        ev["NO_CONTACT"] = int(sq[0])
    one = ((fl < ONE_HAND_LOW_N) & (fr > ONE_HAND_HIGH_N)) | (
        (fr < ONE_HAND_LOW_N) & (fl > ONE_HAND_HIGH_N)
    )
    run = 0
    for i in up:
        run = run + 1 if one[i] else 0
        if run >= ONE_HAND_STEPS and "ONE_HAND" not in ev:
            ev["ONE_HAND"] = int(i - ONE_HAND_STEPS + 1)
    lifted = np.where(bz[up] > LIFTED_M)[0]
    if len(lifted):
        after = up[lifted[0] :]
        dropped = np.where(bz[after] < DROPPED_M)[0]
        if len(dropped):
            ev["DROP"] = int(after[dropped[0]])
    elif (fl[up] + fr[up]).max() >= CONTACT_N:
        ev["LIFT_SLIP"] = int(up[0])
    tp = np.where(btilt > TOPPLE_DEG)[0]
    if len(tp):
        ev["TOPPLE"] = int(tp[0])
    end = np.where(ph == "hold")[0][-1]
    ok = bz[end] > lift_m * SUCCESS_LIFT_FRACTION and fl[end] > 0.5 and fr[end] > 0.5
    primary = next((k for k in PRIORITY if k in ev), "SUCCESS" if ok else "OTHER_FAIL")
    if primary in TRANSIENT and ok:
        primary = "SUCCESS"
    return primary, ev
