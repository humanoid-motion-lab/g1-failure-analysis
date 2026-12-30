# ruff: noqa: E501
"""Real action replay, stage 1 (pre-registered, config v2): pilot phase runner.

Usage: python -m g1_failure.simfail.replay_stage1 --phase pilot
       [--config configs/real_action_replay_stage1_prereg.json] [--output-root outputs]
       [--lockfile uv.lock] [--workers 1]

The main phase (30 main sources, fall track) is in replay_stage1_main; its rules were fixed and
committed before it ran.

Before anything runs, the config SHA-256 must equal EXPECTED_CONFIG_SHA256 (the frozen v2
config); every pinned config, model, policy, profile yaml and episode file is checked too.

Pilot phase, on the ten pilot sources:
- fall track: 5 graded modifications (F1-F3, E1, E2) x 5 grid points x 10 sources, one run each
  with twin seed k = 0, plus 4 unmodified twins per source (40);
- complete-failure track: 3 graded modifications (C1-C3) x 5 x 10, k = 0, plus 40 twins.
Twin k of a source and modified run k use the same initial noise and the same constant target
offset (twin_noise). The 40 pilot twins of each track give the signal references (S2-S4), the
twin-diversity gate and the thresholds (S1-S4, R4, R7). The modified runs give the failure share
per grid point and the main range per modification (main_range). No false alarm is measured.
"""

import csv
import hashlib
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.reference.split import load_split, require_allowed
from g1_failure.simfail import controller as ctl
from g1_failure.simfail import real_failure as rf
from g1_failure.simfail import replay_stage0 as s0
from g1_failure.simfail import replay_stage0b as rb
from g1_failure.simfail.generate import git, sha256
from g1_failure.validation import validate

EXPECTED_CONFIG_SHA256 = "e337e264faddcc9a05a172fc826ef7e580aef765212346da4075f2d8ef7f6756"
SEED = 20261231
N_TWINS = 4
NOISE_SIGMA, NOISE_CLIP = 0.01, 0.03
N_BODY = 29
GATE_MIN_RATIO = 0.1
ALARM_SUSTAIN = 5
POST_WINDOW_S = 2.0
R4_WINDOW_S = (0.5, 1.0)  # after the close frame
HOLD_SETTLE_FRAMES = 25  # configs/penalty_trash_normal.json settle_frames
R7_SUSTAIN = 15  # configs/penalty_trash_normal.json sustain_frames
CONTACT_WINDOW_S = 0.5
LIFT_MIN_M, NO_REACH_M = 0.03, 0.05
C3_LEAD_S = 1.0

# A07 D (configs/a07_motion_coordination_stage2.json, analysis/a07-motion-coordination branch):
# 100-frame windows, linear detrend (configs/a04_failure_relations_exploratory.json
# correlation.detrend_degree 1), static floor 0.001 rad/s (a07 stage-1 signal.static_std_floor_rad_s),
# Fisher clip 0.999999; the 11 stage-1b related PICK pairs of run
# 20261230T023107Z-a07-motion-coordination-stage2-aabb72d2 (comparisons.csv z: keys).
D_WINDOW, D_DETREND, D_STATIC_FLOOR, FISHER_CLIP = 100, 1, 0.001, 0.999999
RELATED_PICK_PAIRS = [
    ("left_hip_pitch_joint", "left_hip_yaw_joint"),
    ("left_hip_pitch_joint", "left_knee_joint"),
    ("left_hip_yaw_joint", "left_knee_joint"),
    ("left_knee_joint", "left_ankle_pitch_joint"),
    ("right_hip_pitch_joint", "right_knee_joint"),
    ("right_knee_joint", "right_ankle_pitch_joint"),
    ("waist_roll_joint", "waist_pitch_joint"),
    ("left_shoulder_roll_joint", "left_wrist_roll_joint"),
    ("left_wrist_roll_joint", "left_wrist_pitch_joint"),
    ("left_wrist_roll_joint", "left_wrist_yaw_joint"),
    ("right_shoulder_pitch_joint", "right_elbow_joint"),
]

FALL_MODS = (
    "F1_arm_swing",
    "F2_waist_pitch_command",
    "F3_leg_target_offset",
    "E1_push",
    "E2_low_foot_friction",
)
GRASP_MODS = ("C1_under_reach", "C2_early_close", "C3_endpoint_offset")
MOD_CODE = {
    m: i + 1 for i, m in enumerate(FALL_MODS + GRASP_MODS)
}  # extra rng key per modification
DURATION_S = {
    "F1_arm_swing": 2.0,
    "F2_waist_pitch_command": 2.0,
    "F3_leg_target_offset": 1.0,
    "E1_push": 0.2,
}
F1_HZ = 1.5
SIGNALS = ("S1_R5_tilt", "S2_pelvis_drop", "S3_tracking_departure", "S4_D")
DETECTORS = ("R4", "R7")
FAILED_LABELS = ("EMPTY_CLOSE", "NO_REACH")


# ---- pure helpers (tested on synthetic input) -------------------------------------------------
def check_config_sha(path, expected=EXPECTED_CONFIG_SHA256):
    """Stop unless the config file is the frozen v2 config."""
    got = sha256(path)
    if got != expected:
        raise ValueError(f"stage-1 config SHA-256 {got} differs from the frozen {expected}")
    return got


def twin_noise(episode, k, n=N_BODY, sigma=NOISE_SIGMA, clip=NOISE_CLIP, seed=SEED):
    """(initial-position noise, constant target offset) of twin k; modified run k uses the same.

    rng = default_rng([seed, episode, k]); the initial noise is drawn first, the offset second."""
    rng = np.random.default_rng([seed, int(episode), int(k)])
    init = np.clip(rng.normal(0.0, sigma, n), -clip, clip)
    offset = np.clip(rng.normal(0.0, sigma, n), -clip, clip)
    return init, offset


def mod_rng(episode, k, mod):
    """rng of the modification draws (onset, push direction, C3 direction) of run (episode, k)."""
    return np.random.default_rng([SEED, int(episode), int(k), MOD_CODE[mod]])


def onset_frame(rng, n_frames, dur_frames, post_frames):
    """Onset uniform over the frames that leave the modification and the post window inside."""
    hi = n_frames - dur_frames - post_frames
    return int(rng.integers(0, hi + 1)) if hi >= 0 else 0


def diversity_ratio(x):
    """x[source, twin]: median over sources of the SD across its twins / SD of the source means.

    SDs with ddof 1. Both SDs zero gives nan (treated as a failed gate)."""
    x = np.asarray(x, float)
    within = float(np.median(np.std(x, axis=1, ddof=1)))
    between = float(np.std(x.mean(axis=1), ddof=1))
    if between == 0:
        return float("inf") if within > 0 else float("nan")
    return within / between


def fit_threshold(x, direction, gate_min=GATE_MIN_RATIO):
    """Threshold from x[source, twin] (10 x 4 in the pilot).

    direction "high" (S1-S4, alarm above) or "low" (R4, R7, alarm below).
    Gate passed (ratio >= gate_min): the 2nd most extreme of all values (39th of 40 for "high",
    2nd smallest for "low"); sensitivity = the most extreme. Gate failed: per-source extreme
    of its twins, threshold = the most extreme of those (= the sensitivity rule)."""
    x = np.asarray(x, float)
    if not np.isfinite(x).all():  # a missing value fails the gate and cannot set a threshold
        nan = float("nan")
        return {
            "direction": direction,
            "ratio": nan,
            "gate_passed": False,
            "independent_units": 0,
            "threshold": nan,
            "threshold_if_gate_passed": nan,
            "sensitivity_extreme": nan,
            "threshold_if_gate_failed": nan,
            "n_missing": int((~np.isfinite(x)).sum()),
        }
    ratio = diversity_ratio(x)
    flat = np.sort(x.ravel())
    if direction == "high":
        second, extreme, fallback = flat[-2], flat[-1], x.max(axis=1).max()
    elif direction == "low":
        second, extreme, fallback = flat[1], flat[0], x.min(axis=1).min()
    else:
        raise ValueError(direction)
    passed = bool(np.isfinite(ratio) and ratio >= gate_min)
    return {
        "direction": direction,
        "ratio": ratio,
        "gate_passed": passed,
        "independent_units": int(x.size) if passed else int(x.shape[0]),
        "threshold": float(second if passed else fallback),
        "threshold_if_gate_passed": float(second),
        "sensitivity_extreme": float(extreme),
        "threshold_if_gate_failed": float(fallback),
    }


def alarm_frame(signal, threshold, start, stop, sustain=ALARM_SUSTAIN, above=True):
    """First frame f in [start, stop) whose run of `sustain` frames f..f+sustain-1 lies inside the
    window and is entirely above (below for above=False) the threshold; NaN never alarms."""
    s = np.asarray(signal, float)
    with np.errstate(invalid="ignore"):
        hit = s > threshold if above else s < threshold
    hit &= np.isfinite(s)
    run = 0
    for f in range(max(start, 0), min(stop, len(s))):
        run = run + 1 if hit[f] else 0
        if run >= sustain:
            return f - sustain + 1
    return None


def lead_s(fall, alarm, fps):
    return None if fall is None or alarm is None else (fall - alarm) / fps


def detected(fall, alarm, fps, min_lead):
    lead = lead_s(fall, alarm, fps)
    return lead is not None and lead >= min_lead - 1e-9


def alarm_window(onset, dur_frames, fall, n_frames, post_frames):
    """[start, stop): onset to the fall frame, or to onset + duration + post window (not fallen)."""
    if fall is not None:
        return onset, fall
    return onset, min(onset + dur_frames + post_frames, n_frames)


def evaluable_stop(n_frames, fall):
    """Frames used for a twin's threshold value: the pick phase up to (not including) the fall."""
    return n_frames if fall is None else int(fall)


def max_before(signal, stop):
    s = np.asarray(signal, float)[:stop]
    s = s[np.isfinite(s)]
    return float(s.max()) if len(s) else float("nan")


def main_range(grid, shares, lo=0.3, hi=0.7):
    """Pilot rule: the interval between the first two adjacent grid points (grid order) whose
    failure shares bracket 0.5; 'steep' when a bracket end lies outside lo-hi (the range cannot
    be narrower than the grid); None (dropped) when no adjacent pair brackets 0.5."""
    for i in range(len(grid) - 1):
        a, b = shares[i], shares[i + 1]
        if (a - 0.5) * (b - 0.5) <= 0 and a != b:
            return {
                "range": [grid[i], grid[i + 1]],
                "shares": [a, b],
                "steep": bool(not (lo <= a <= hi) or not (lo <= b <= hi)),
            }
    return None


def detrend_projector(n, degree):
    """(n x n) matrix taking a column to its residual after a polynomial fit of `degree`."""
    t = np.linspace(-1.0, 1.0, n)
    a = np.vander(t, degree + 1)
    return np.eye(n) - a @ np.linalg.pinv(a)


def window_pair_z(vel, pairs, window=D_WINDOW, degree=D_DETREND, floor=D_STATIC_FLOOR):
    """Fisher z of each pair over the sliding window ending at each frame (NaN before the first
    full window, and for a pair with a static joint: velocity SD below the floor)."""
    vel = np.asarray(vel, float)
    n, _ = vel.shape
    out = np.full((n, len(pairs)), np.nan)
    if n < window:
        return out
    w = np.lib.stride_tricks.sliding_window_view(vel, window, axis=0)  # (n-W+1, J, W)
    sd = w.std(axis=2)
    res = np.einsum("ij,nkj->nki", detrend_projector(window, degree), w)
    for p, (a, b) in enumerate(pairs):
        ra, rb_ = res[:, a], res[:, b]
        den = np.sqrt((ra**2).sum(1) * (rb_**2).sum(1))
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (ra * rb_).sum(1) / den
        ok = (sd[:, a] >= floor) & (sd[:, b] >= floor) & (den > 0)
        z = np.arctanh(np.clip(r, -FISHER_CLIP, FISHER_CLIP))
        out[window - 1 :, p] = np.where(ok, z, np.nan)
    return out


def d_signal(z, ref):
    """RMS over pairs of (window z - reference z), pairs with NaN left out; NaN if none."""
    dz = np.asarray(z, float) - np.asarray(ref, float)[None]
    with np.errstate(invalid="ignore"):
        cnt = np.isfinite(dz).sum(1)
        ms = np.nansum(dz**2, axis=1) / np.where(cnt > 0, cnt, 1)
    return np.where(cnt > 0, np.sqrt(ms), np.nan)


def s3_signal(abs_err, mu, sd):
    """RMS over the 15 policy joints of the z score of |policy target - measured|."""
    z = (np.asarray(abs_err, float) - mu[None]) / sd[None]
    return np.sqrt(np.mean(z**2, axis=1))


def r4_value(finger_res, close, fps):
    a, b = (int(round(s * fps)) for s in R4_WINDOW_S)
    seg = np.asarray(finger_res, float)[close + a : close + b]
    return float(seg.mean()) if len(seg) else float("nan")


def r7_value(finger_res, close):
    """Lowest level the residual stays below for R7_SUSTAIN frames in the hold (real R7 rule)."""
    idx = np.arange(close + HOLD_SETTLE_FRAMES, len(finger_res))
    v = rf.hold_floor(np.asarray(finger_res, float), idx, R7_SUSTAIN)
    return float("nan") if v is None else float(v)


def closure_fraction(target, open_q, closed_q):
    """Median over the finger joints that move of (target - open) / (closed - open)."""
    span = np.asarray(closed_q, float) - np.asarray(open_q, float)
    use = np.abs(span) > 1e-3
    if not use.any():
        return np.zeros(len(target))
    f = (np.asarray(target, float)[:, use] - open_q[use]) / span[use]
    return np.median(f, axis=1)


def grasp_label(touch, fraction, dist_at_close, lift_end, close, fps):
    """Contact-based label (config complete_failure_track.labels); NO_REACH before EMPTY_CLOSE."""
    w = slice(close, close + int(round(CONTACT_WINDOW_S * fps)) + 1)
    most = int(np.max(touch[w])) if len(touch[w]) else 0
    closed = bool(np.max(fraction[w]) > 0.5) if len(fraction[w]) else False
    if most >= 2 and lift_end >= LIFT_MIN_M:
        return "GRASPED"
    if dist_at_close > NO_REACH_M and most == 0:
        return "NO_REACH"
    if closed and most < 2:
        return "EMPTY_CLOSE"
    return "OTHER"


def provenance(config_sha, commit, profile):
    """Fields every stage-1 run record carries."""
    return {
        "config_sha256": config_sha,
        "git_commit_sha": commit,
        "controller_profile": ctl.profile_record(profile),
    }


def plan_pilot(config, sources):
    """Every pilot job (track, mod, value, episode, k), twins first."""
    fall_grid = {
        m["id"]: m["calibration_grid"]["value"]
        for m in config["fall_track"]["modifications"]
        + config["fall_track"]["environment_controls"]
    }
    grasp_grid = {
        m["id"]: m["calibration_grid"]["value"]
        for m in config["complete_failure_track"]["modifications"]
    }
    if tuple(fall_grid) != FALL_MODS or tuple(grasp_grid) != GRASP_MODS:
        raise ValueError("modification ids differ from the runner")
    jobs = []
    for track, grid in (("fall", fall_grid), ("grasp", grasp_grid)):
        jobs += [(track, "twin", None, e, k) for e in sources for k in range(N_TWINS)]
        jobs += [(track, m, v, e, 0) for m, vals in grid.items() for v in vals for e in sources]
    return jobs


# ---- simulation ------------------------------------------------------------------------------
class Stage1Balanced(ctl.BalancedG1):
    """BalancedG1 with an additive offset on the 15 lower-body targets after inference.

    `policy_lower` keeps the policy's own target (before the offset) for S3."""

    lower_offset = np.zeros(15)
    policy_lower = np.zeros(15)

    def step(self):
        self.history.append(self.observation())
        x = np.concatenate(self.history).astype(np.float32)[None]
        name = "Balance" if np.linalg.norm(self.cmd) < 0.05 else "Walk"
        self.action = self.policy[name].run(None, {"input": x})[0][0].astype(float)
        self.policy_lower = self.action * ctl.ACTION_SCALE + ctl.DEFAULT_LOWER
        target = np.concatenate([self.policy_lower + self.lower_offset, self.arm_target])
        d = self.d
        for _ in range(ctl.DECIMATION):
            d.ctrl[self.ba] = self.kp * (target - d.qpos[self.bq]) - ctl.KD * d.qvel[self.bv]
            if self.arm_gravity_comp:
                d.ctrl[self.ba[15:]] += d.qfrc_bias[self.bv[15:]]
            d.ctrl[self.ha] = (
                ctl.HAND_KP * (self.hand_target - d.qpos[self.hq]) - ctl.HAND_KD * d.qvel[self.hv]
            )
            self.mujoco.mj_step(self.m, d)
        self.steps += 1


class FallSim(rb.FreeG1):
    def __init__(self, scene, palm, gravity_comp, policy_dir, profile):
        super().__init__(scene, palm, gravity_comp, policy_dir=None, profile=profile)
        self.policy = Stage1Balanced(self.m, policy_dir, profile=profile)
        self.d = self.policy.d
        m = self.m
        self.torso = m.body("torso_link").id
        self.foot_friction = m.geom_friction[self.foot_geoms, 0].copy()
        self.sp = [ctl.BODY.index(f"{s}_shoulder_pitch_joint") for s in ("left", "right")]
        self.sp_range = np.array([m.jnt_range[m.joint(ctl.BODY[i]).id] for i in self.sp])


def fall_replay(
    sim, state, b0, b1, lag, fps, settle_s, init, offset, mod=None, value=None, rng=None
):
    """Free-pelvis replay of frames b0..b1-1 (stage-0b balance_policy) with twin noise and one
    modification. Returns per-frame arrays and the modification onset/duration (frames)."""
    p, d = sim.policy, sim.d
    n = b1 - lag - b0
    post = int(round(POST_WINDOW_S * fps))
    if mod in (None, "E2_low_foot_friction"):
        onset, dur = 0, n
    else:
        dur = int(round(DURATION_S[mod] * fps))
        onset = onset_frame(rng, n, dur, post)
    push = None
    if mod == "E1_push":
        ang = rng.uniform(0, 2 * np.pi)
        push = value * np.array([np.cos(ang), np.sin(ang), 0.0])
    p.reset()
    d.qpos[sim.qadr[:15]] = ctl.DEFAULT_LOWER + init[:15]
    d.qpos[sim.qadr[15:29]] = state[b0][15:29] + init[15:29]
    d.qpos[sim.qadr[29:]] = state[b0][29:]
    sim.mj.mj_forward(sim.m, d)
    p.lower_offset = offset[:15].copy()
    if mod == "E2_low_foot_friction":
        sim.m.geom_friction[sim.foot_geoms, 0] = value
    try:
        tgt0 = state[b0].copy()
        tgt0[:29] += offset
        for _ in range(int(round(settle_s * fps))):
            sim.step_policy(tgt0)
        out = {k: [] for k in ("pelvis_z", "tilt", "bad", "q", "lower_target", "lower_q")}
        for i, k in enumerate(range(b0, b1 - lag)):
            tgt = state[k + lag].copy()
            tgt[:29] += offset
            on = onset <= i < onset + dur
            if mod == "F1_arm_swing" and on:
                tgt[sim.sp] += value * np.sin(2 * np.pi * F1_HZ * (i - onset) / fps)
                tgt[sim.sp] = np.clip(tgt[sim.sp], sim.sp_range[:, 0], sim.sp_range[:, 1])
            if mod == "F2_waist_pitch_command":
                p.rpy = np.array([0.0, value, 0.0]) if on else np.zeros(3)
            if mod == "F3_leg_target_offset":
                p.lower_offset = offset[:15].copy()
                if on:
                    p.lower_offset[ctl.KNEE] += value
            if mod == "E1_push":
                d.xfrc_applied[sim.torso, :3] = push if on else 0.0
            sim.step_policy(tgt)
            out["pelvis_z"].append(float(d.xpos[sim.pelvis][2]))
            out["tilt"].append(sim.tilt())
            out["bad"].append(sim.bad_floor_contact())
            out["q"].append(d.qpos[sim.qadr[:29]].copy())
            out["lower_target"].append(p.policy_lower.copy())
            out["lower_q"].append(d.qpos[sim.qadr[:15]].copy())
    finally:
        sim.m.geom_friction[sim.foot_geoms, 0] = sim.foot_friction
    r = {k: np.array(v) for k, v in out.items()}
    r.update(onset=onset, dur=min(dur, n), n=n)
    return r


def _handle_edit(obj):
    """Free capsule handle along y, a mocap pedestal under it; collision bits so that the handle
    touches only the left palm/finger geoms and the pedestal."""

    def edit(spec):
        import mujoco

        v = obj
        h = spec.worldbody.add_body(name="stage1_handle", pos=[0, 0, -2])
        h.add_freejoint(name="stage1_handle_free")
        r, half = 0.015, 0.06
        h.add_geom(
            name="stage1_handle_geom",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0, -half, 0, 0, half, 0],
            size=[r, 0, 0],
            mass=v["mass_kg"],
            friction=[v["friction"], 0.005, 0.0001],
            contype=2,
            conaffinity=4,
        )
        ped = spec.worldbody.add_body(name="stage1_pedestal", mocap=True, pos=[0, 0, -2.1])
        ped.add_geom(
            name="stage1_pedestal_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.04, 0.08, 0.01],
            contype=4,
            conaffinity=0,
        )
        hand = {"left_wrist_yaw_link", *(f"left_hand_{f}_link" for f in ctl.FINGERS)}
        for g in spec.geoms:
            if g.parent.name in hand and g.contype == 1:
                g.conaffinity = 3  # bit 2 lets the handle (contype 2) touch the hand

    return edit


class GraspSim(s0.FixedPelvisG1):
    PED_HALF_Z, HANDLE_R = 0.01, 0.015

    def __init__(self, xml, palm, gravity_comp, profile, obj):
        super().__init__(xml, palm, gravity_comp, profile=profile, extra_edit=_handle_edit(obj))
        m = self.m
        self.hj = m.joint("stage1_handle_free").id
        self.hq = m.jnt_qposadr[self.hj]
        self.hv = m.jnt_dofadr[self.hj]
        self.hg = m.geom("stage1_handle_geom").id
        self.ped = m.body_mocapid[m.body("stage1_pedestal").id]
        self.lfing = np.array([self.names.index(n) for n in ctl.hand("left")])

    def place(self, pos):
        d = self.d
        d.qpos[self.hq : self.hq + 7] = [*pos, 1, 0, 0, 0]
        d.qvel[self.hv : self.hv + 6] = 0
        d.mocap_pos[self.ped] = np.asarray(pos) - [0, 0, self.HANDLE_R + self.PED_HALF_Z]
        self.mj.mj_forward(self.m, d)

    def handle_pos(self):
        return self.d.qpos[self.hq : self.hq + 3].copy()

    def touching(self):
        m, d, hb = self.m, self.d, self.hand_bodies
        links = set()
        for i in range(d.ncon):
            c = d.contact[i]
            if self.hg in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == self.hg else c.geom1
                b = int(m.geom_bodyid[other])
                if b in hb:
                    links.add(b)
        return len(links)


def grasp_replay(
    sim,
    state,
    b0,
    b1,
    cf,
    lag,
    fps,
    settle_s,
    init,
    offset,
    ik,
    handle=None,
    mod=None,
    value=None,
    rng=None,
):
    """Fixed-pelvis state replay (stage-0 state_replay) of frames b0..b1-1 with the handle placed
    at `handle` (None: parked away) and one modification. cf = close frame (data index)."""
    shift = int(round(value * fps)) if mod == "C2_early_close" else 0
    c3_dir = None
    if mod == "C3_endpoint_offset":
        ang = rng.uniform(0, 2 * np.pi)
        c3_dir = value / 100.0 * np.array([np.cos(ang), np.sin(ang), 0.0])
    q0 = state[b0].copy()
    q0[:29] += init
    sim.reset(q0)
    sim.place(handle if handle is not None else [0.0, 2.0, -1.0])
    start = state[b0].copy()
    for _ in range(int(round(settle_s * fps))):
        t0 = start.copy()
        t0[:29] += offset
        sim.step(t0)
    out = {k: [] for k in ("q", "palm", "target", "touch", "handle")}
    warm = state[b0][sim.larm]
    last = len(state) - 1
    for k in range(b0, b1 - lag):
        j = k + lag
        tgt = state[j].copy()
        if mod == "C1_under_reach" and j < cf:
            tgt[sim.larm] = state[j][sim.larm] - value * (state[j][sim.larm] - start[sim.larm])
        if mod == "C2_early_close":
            tgt[sim.lfing] = state[min(j + shift, last)][sim.lfing]
        if mod == "C3_endpoint_offset" and j >= cf - int(round(C3_LEAD_S * fps)):
            warm = sim.ik_left_arm(state[j], sim.palm(state[j]) + c3_dir, warm, ik)
            tgt[sim.larm] = warm
        tgt[:29] += offset
        sim.step(tgt)
        out["q"].append(sim.q())
        out["palm"].append(sim.palm())
        out["target"].append(tgt)
        out["touch"].append(sim.touching())
        out["handle"].append(sim.handle_pos())
    return {k: np.array(v) for k, v in out.items()}


# ---- worker ----------------------------------------------------------------------------------
_W = {}


def _init_worker(setup):
    _W.clear()
    _W.update(setup)
    _W["fall"] = FallSim(
        setup["scene"], setup["palm"], setup["gc"], setup["policy_dir"], setup["profile"]
    )
    _W["grasp"] = GraspSim(
        setup["model"], setup["palm"], setup["gc"], setup["profile"], setup["object"]
    )


def _job(job):
    track, mod, value, e, k = job
    src = _W["episodes"][e]
    fps, lag = _W["fps"], _W["lag"]
    init, offset = twin_noise(e, k)
    rng = None if mod == "twin" else mod_rng(e, k, mod)
    m = None if mod == "twin" else mod
    t0 = time.perf_counter()
    if track == "fall":
        r = fall_replay(
            _W["fall"],
            src["state"],
            src["b0"],
            src["b1"],
            lag,
            fps,
            _W["settle_s"],
            init,
            offset,
            m,
            value,
            rng,
        )
        ff = rb.fall_frame(
            r["bad"],
            r["pelvis_z"],
            _W["fall_rule"]["min_pelvis_z_m"],
            _W["fall_rule"]["sustain_frames"],
        )
        res = {
            "fell": ff is not None,
            "fall_frame": ff,
            "onset": r["onset"],
            "dur": r["dur"],
            "n": r["n"],
        }
        if mod == "twin":
            res["traj"] = {
                "pelvis_z": r["pelvis_z"],
                "tilt": r["tilt"],
                "q": r["q"],
                "abs_err": np.abs(r["lower_target"] - r["lower_q"]),
            }
    else:
        sim = _W["grasp"]
        cf = src["cf"]
        r = grasp_replay(
            sim,
            src["state"],
            src["b0"],
            src["b1"],
            cf,
            lag,
            fps,
            _W["grasp_settle_s"],
            init,
            offset,
            _W["ik"],
            src["handle"],
            m,
            value,
            rng,
        )
        ci = cf - (src["b0"] + lag)
        fing = _W["r4_joints"]
        res_f = np.linalg.norm(r["target"][:, fing] - r["q"][:, fing], axis=1)
        frac = closure_fraction(r["target"][:, fing], src["open_f"], src["closed_f"])
        dist = float(np.linalg.norm(r["palm"][ci] - src["handle"]))
        lift = float(r["handle"][-1][2] - src["handle"][2])
        label = grasp_label(r["touch"], frac, dist, lift, ci, fps)
        res = {
            "label": label,
            "failed": label in FAILED_LABELS,
            "palm_handle_dist_close_m": dist,
            "palm_handle_dist_min_m": float(
                np.min(np.linalg.norm(r["palm"] - src["handle"], axis=1))
            ),
            "max_touch": int(r["touch"].max()),
            "lift_end_m": lift,
            "R4": r4_value(res_f, ci, fps),
            "R7": r7_value(res_f, ci),
        }
    res["seconds"] = round(time.perf_counter() - t0, 2)
    return job, res


# ---- run -------------------------------------------------------------------------------------
def _pinned(c, key):
    pin = c["pinned_configs"][key]
    if sha256(pin["path"]) != pin["sha256"]:
        raise ValueError(f"pinned {key} config SHA-256 differs")
    return json.loads(Path(pin["path"]).read_text(encoding="utf-8"))


def _source_data(root, sums, meta, idx, c0, e):
    import pyarrow.parquet as pq

    rel = f"data/chunk-000/episode_{e:06d}.parquet"
    if hashlib.sha256((root / rel).read_bytes()).hexdigest() != sums[rel]:
        raise ValueError(f"{rel} SHA-256 differs from SHA256SUMS")
    t = pq.read_table(
        root / rel, columns=["observation.state", "teleop.left_hand_joints"]
    ).to_pydict()
    state = np.stack(t["observation.state"]).astype(float)[:, idx]
    bi = c0["window"]["boundary_index"]
    b = np.rint(np.asarray(meta[e]["phase_boundaries_s"]) * c0["fps"]).astype(int)
    b0, b1 = int(b[bi[0]]), int(b[bi[1]])
    cf = s0.close_frame(t["teleop.left_hand_joints"], b0, b1, c0["debounce_frames"])
    return {"state": state, "b0": b0, "b1": b1, "cf": cf}


def run(config_path, output_root, command, lockfile, workers=1, phase="pilot"):
    if phase == "main":  # rules fixed in replay_stage1_main before the main run
        from g1_failure.simfail import replay_stage1_main

        return replay_stage1_main.run_main(config_path, output_root, command, lockfile, workers)
    if phase != "pilot":
        raise ValueError(f"unknown phase {phase}")
    cfg_sha = check_config_sha(config_path)
    c = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("real-action-replay-stage1-config", c)
    if c["status"] != "FROZEN" or c["config_version"] != 2:
        raise ValueError("stage-1 config is not the frozen v2")
    prof = c["controller_profile"]["value"]
    c0 = _pinned(c, "stage0")
    cb = _pinned(c, "stage0b_deploy")
    if cb["stage0_config"]["sha256"] != c["pinned_configs"]["stage0"]["sha256"]:
        raise ValueError("stage-0b deploy config pins another stage-0 config")
    if cb["controller_profile"]["name"] != prof:
        raise ValueError("controller profile differs from the stage-0b deploy config")
    for path_sha in (c0["model"], cb["scene"], c0["split"]):
        if sha256(path_sha["path"]) != path_sha["sha256"]:
            raise ValueError(f"{path_sha['path']} SHA-256 differs")
    yml = cb["controller_profile"]["source_yaml"]
    if sha256(yml["path"]) != yml["sha256"]:
        raise ValueError("controller profile yaml SHA-256 differs")
    ctl.check_profile_yaml(prof, Path(yml["path"]).expanduser().read_text(encoding="utf-8"))
    pdir = Path(cb["balance_policy_dir"]).expanduser()
    for k, h in cb["balance_policy_sha256"].items():
        if sha256(pdir / f"GR00T-WholeBodyControl-{k}.onnx") != h:
            raise ValueError(f"{k} policy SHA-256 differs")
    split = load_split(c0["split"]["path"])
    stage0_sources = s0.select_sources(
        split[c0["sources"]["role"]],
        split["flags"],
        c0["sources"]["exclude_flags"],
        c0["sources"]["n"],
        c0["sources"]["seed"],
    )
    sources = c["sources"]["pilot"]["value"]["episodes"]
    if sources != stage0_sources:
        raise ValueError("pilot sources differ from the stage-0 selection")
    sources = require_allowed(sources, split, [c0["sources"]["role"]])

    root = Path(c0["dataset"]["root"]).expanduser()
    sums = {}
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, rel = line.split(None, 1)
            sums[rel.strip()] = h
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    names = info["features"]["observation.state"]["names"]
    meta = {
        m["episode_index"]: m
        for m in map(json.loads, (root / "meta" / "episodes.jsonl").read_text().splitlines())
    }
    obj = c["complete_failure_track"]["object"]["value"]
    gc = c0["controller"]["gravity_compensation"]
    gsim = GraspSim(c0["model"]["path"], c0["palm_point"], gc, prof, obj)
    idx = s0.name_index(names, gsim.names)
    r4_joints = np.array([gsim.names.index(names[i]) for i in c0["left_finger_joints"]])
    fps, lag = c0["fps"], c0["lag_frames"]

    episodes = {}
    for e in sources:
        src = _source_data(root, sums, meta, idx, c0, e)
        if src["cf"] is None or not (src["b0"] + lag <= src["cf"] < src["b1"]):
            raise ValueError(f"source {e}: no close frame inside the pick phase")
        # handle placement: palm point of the noiseless unmodified replay at the close frame
        zero = np.zeros(N_BODY)
        r = grasp_replay(
            gsim,
            src["state"],
            src["b0"],
            src["b1"],
            src["cf"],
            lag,
            fps,
            c0["settle_s"],
            zero,
            zero,
            c0["ik"],
        )
        ci = src["cf"] - (src["b0"] + lag)
        src["handle"] = r["palm"][ci].copy()
        st = src["state"]
        src["open_f"] = st[src["b0"]][r4_joints]
        a, b = (int(round(s * fps)) for s in R4_WINDOW_S)
        src["closed_f"] = np.median(st[src["cf"] + a : src["cf"] + b][:, r4_joints], axis=0)
        episodes[e] = src

    setup = {
        "scene": cb["scene"]["path"],
        "model": c0["model"]["path"],
        "palm": c0["palm_point"],
        "gc": gc,
        "policy_dir": str(pdir),
        "profile": prof,
        "object": obj,
        "episodes": episodes,
        "fps": fps,
        "lag": lag,
        "settle_s": cb["settle_s"],
        "grasp_settle_s": c0["settle_s"],
        "fall_rule": cb["fall"],
        "ik": c0["ik"],
        "r4_joints": r4_joints,
    }
    jobs = plan_pilot(c, sources)
    t_start = time.perf_counter()
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(setup,)) as ex:
            results = list(ex.map(_job, jobs, chunksize=4))
    else:
        _init_worker(setup)
        results = [_job(j) for j in jobs]
    wall = time.perf_counter() - t_start
    out_summary, files = analyse_pilot(c, sources, results, fps)
    out_summary["controller_profile"] = ctl.profile_record(prof)
    out_summary["wall_seconds"] = round(wall, 1)
    out_summary["workers"] = workers

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{c['run_label']}-pilot-{uuid4().hex[:8]}"
    out = Path(output_root) / c["analysis_id"] / run_id
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in files["csv"].items():
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    np.savez_compressed(out / "references.npz", **files["npz"])
    (out / "thresholds.json").write_text(
        json.dumps(files["thresholds"], indent=2) + "\n", encoding="utf-8"
    )
    (out / "summary.json").write_text(
        json.dumps(out_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    n_exp = len(jobs)
    tests = [
        (
            "config is the frozen v2 (SHA-256 checked before the run)",
            cfg_sha == EXPECTED_CONFIG_SHA256,
            cfg_sha[:12],
        ),
        (
            "pilot sources equal the stage-0 selection, reference split only",
            len(sources) == 10,
            f"{len(sources)} sources",
        ),
        ("every planned pilot job ran", len(results) == n_exp, f"{len(results)}/{n_exp}"),
        (
            "40 twins per track",
            all(out_summary[t]["n_twins"] == 40 for t in ("fall", "grasp")),
            "fall, grasp",
        ),
        (
            "thresholds finite for every signal and detector",
            all(v["threshold"] is not None for v in files["thresholds"].values()),
            ", ".join(files["thresholds"]),
        ),
    ]
    limitations = list(c["limitations"]) + [
        "Pilot only: thresholds and main ranges are inputs of the main phase, which runs after the user approves this pilot.",
        "S3 uses the policy's own lower-body target (before the twin offset and the F3 offset) minus the measured angle.",
        "S4 related pairs and D settings are copied into the runner (RELATED_PICK_PAIRS, D_*) from the A07 stage-2 run; the arm pairs can respond to F1 directly.",
        "An alarm is the first frame of a 5-frame run above the threshold that ends before the fall frame (same convention as the fall rule).",
        "Complete-failure failure share = EMPTY_CLOSE or NO_REACH; NO_REACH takes precedence over EMPTY_CLOSE.",
        "Modification onset uniform over the frames that keep the modification and the 2 s post window inside the pick phase (rng [20261231, episode, k, modification code]); E2 and twins use onset 0 and the whole replay.",
    ]
    if git("status", "--porcelain"):
        limitations.append(
            "Working tree had uncommitted changes; git_commit_sha is the base commit."
        )
    prov = provenance(cfg_sha, git("rev-parse", "--verify", "HEAD"), prof)
    record = {
        "schema_version": "0.1.0",
        "analysis_id": c["analysis_id"],
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": prov["git_commit_sha"],
        "data_category": c["data_category"],
        "inputs": [
            {
                "source": c0["dataset"]["id"],
                "version": c0["dataset"]["revision"],
                "sha256": sha256(root / "SHA256SUMS"),
            },
            {
                "source": c0["split"]["path"],
                "version": split["version"],
                "sha256": c0["split"]["sha256"],
            },
            {
                "source": cb["scene"]["source"],
                "version": cb["scene"]["version"],
                "sha256": cb["scene"]["sha256"],
            },
            {
                "source": c0["model"]["source"],
                "version": c0["model"]["version"],
                "sha256": c0["model"]["sha256"],
            },
            {
                "source": "GR00T-WholeBodyControl Balance ONNX",
                "version": "1e1ec4f",
                "sha256": cb["balance_policy_sha256"]["Balance"],
            },
            *(
                {"source": v["path"], "version": f"pinned {k} config", "sha256": v["sha256"]}
                for k, v in c["pinned_configs"].items()
            ),
            {
                "source": "controller profile {name}: ang_vel_scale {ang_vel_scale}, cmd_scale {cmd_scale}, knee_kp {knee_kp}; {source}".format(
                    **prov["controller_profile"]
                ),
                "version": prof,
                "sha256": yml["sha256"],
            },
        ],
        "config": {"path": str(config_path), "sha256": cfg_sha},
        "command": [sys.executable, "-m", "g1_failure.simfail.replay_stage1", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": sha256(lockfile)},
        },
        "results": {
            "status": "PASS" if all(ok for _, ok, _ in tests) else "FAIL",
            "summary": f"stage-1 pilot, config v2 {cfg_sha[:12]}, controller profile {prof}; "
            + out_summary["headline"],
        },
        "generated_files": [
            {"path": f.name, "sha256": sha256(f)} for f in sorted(out.iterdir()) if f.is_file()
        ],
        "tests": [
            {"name": n, "status": "PASS" if ok else "FAIL", "evidence": e} for n, ok, e in tests
        ],
        "limitations": limitations,
        "next_stage_ready": False,
    }
    validate("run", record)
    (out / "run.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def fall_references(twins):
    """S2-S4 references from the evaluable frames of the pilot twins (list of traj dicts)."""
    pz, err, zs = [], [], []
    pairs = [(ctl.BODY.index(a), ctl.BODY.index(b)) for a, b in RELATED_PICK_PAIRS]
    for t in twins:
        stop = t["stop"]
        pz.append(t["pelvis_z"][:stop])
        err.append(t["abs_err"][:stop])
        zs.append(t["z"][:stop])
    err = np.concatenate(err)
    sd = err.std(axis=0)
    return {
        "S2_pelvis_mean_m": float(np.mean(np.concatenate(pz))),
        "S3_mu": err.mean(axis=0),
        "S3_sd": np.where(sd > 0, sd, np.nan),
        "S4_ref_z": np.nanmean(np.concatenate(zs), axis=0),
        "S4_pairs": np.array([f"{ctl.BODY[a]}|{ctl.BODY[b]}" for a, b in pairs]),
    }


def fall_signals(t, ref):
    return {
        "S1_R5_tilt": t["tilt"],
        "S2_pelvis_drop": ref["S2_pelvis_mean_m"] - t["pelvis_z"],
        "S3_tracking_departure": s3_signal(t["abs_err"], ref["S3_mu"], ref["S3_sd"]),
        "S4_D": d_signal(t["z"], ref["S4_ref_z"]),
    }


def analyse_pilot(c, sources, results, fps):
    pairs = [(ctl.BODY.index(a), ctl.BODY.index(b)) for a, b in RELATED_PICK_PAIRS]
    rows, grid = {"fall": [], "grasp": []}, {}
    twins = {"fall": {}, "grasp": {}}
    for (track, mod, value, e, k), res in results:
        row = {"track": track, "mod": mod, "value": value, "episode": e, "k": k}
        row.update({key: v for key, v in res.items() if key != "traj"})
        rows[track].append(row)
        if mod == "twin":
            twins[track][(e, k)] = res
        else:
            fail = res["fell"] if track == "fall" else res["failed"]
            grid.setdefault((track, mod), {}).setdefault(value, []).append(bool(fail))
    # fall references and twin values
    ft = []
    for e in sources:
        for k in range(N_TWINS):
            res = twins["fall"][(e, k)]
            tr = dict(res["traj"])
            tr["stop"] = evaluable_stop(res["n"], res["fall_frame"])
            vel = np.gradient(tr["q"], 1.0 / fps, axis=0)
            tr["z"] = window_pair_z(vel, pairs)
            ft.append(tr)
    ref = fall_references(ft)
    vals = {s: np.full((len(sources), N_TWINS), np.nan) for s in SIGNALS}
    for i, tr in enumerate(ft):
        sig = fall_signals(tr, ref)
        for s in SIGNALS:
            vals[s][i // N_TWINS, i % N_TWINS] = max_before(sig[s], tr["stop"])
    for d in DETECTORS:
        vals[d] = np.array([[twins["grasp"][(e, k)][d] for k in range(N_TWINS)] for e in sources])
    thresholds = {
        s: fit_threshold(vals[s], "high" if s in SIGNALS else "low") for s in (*SIGNALS, *DETECTORS)
    }
    for s, t in thresholds.items():
        t["per_twin_values"] = vals[s].tolist()
        t["note"] = (
            "gate passed: 40 independent twins"
            if t["gate_passed"]
            else "gate failed (ratio < 0.1): independent units are the 10 sources; threshold = the most extreme of the 10 per-source extremes"
        )
    grid_rows, ranges = [], {}
    for (track, mod), by_v in grid.items():
        vals_ = list(by_v)  # grid order (jobs are planned in grid order)
        shares = [float(np.mean(by_v[v])) for v in vals_]
        for v, s_ in zip(vals_, shares, strict=True):
            grid_rows.append(
                {
                    "track": track,
                    "mod": mod,
                    "value": v,
                    "n": len(by_v[v]),
                    "failures": int(sum(by_v[v])),
                    "share": s_,
                }
            )
        ranges[mod] = main_range(vals_, shares) or {
            "dropped": "no adjacent grid points bracket a failure share of 0.5"
        }
    tw_fall = sum(twins["fall"][(e, k)]["fell"] for e in sources for k in range(N_TWINS))
    labels = [twins["grasp"][(e, k)]["label"] for e in sources for k in range(N_TWINS)]
    summary = {
        "fall": {"n_twins": len(ft), "twins_fell": int(tw_fall)},
        "grasp": {
            "n_twins": len(labels),
            "twin_labels": {lab: labels.count(lab) for lab in sorted(set(labels))},
        },
        "main_ranges": ranges,
        "gate": {
            s: {"ratio": t["ratio"], "passed": t["gate_passed"], "threshold": t["threshold"]}
            for s, t in thresholds.items()
        },
    }
    kept = [m for m, r in ranges.items() if "range" in r]
    summary["headline"] = (
        f"fall twins fell {tw_fall}/40; grasp twins GRASPED {labels.count('GRASPED')}/40; "
        f"main ranges for {len(kept)}/{len(ranges)} modifications; gate failed for "
        + (", ".join(s for s, t in thresholds.items() if not t["gate_passed"]) or "none")
    )
    npz = {k: np.asarray(v) for k, v in ref.items()}
    return _finite(summary), {
        "csv": {
            "fall_runs.csv": rows["fall"],
            "grasp_runs.csv": rows["grasp"],
            "grid.csv": grid_rows,
        },
        "npz": npz,
        "thresholds": _finite(thresholds),
    }


def _finite(x):
    """JSON-safe copy: nan and inf become None."""
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_finite(v) for v in x]
    if isinstance(x, float | np.floating) and not np.isfinite(x):
        return None
    return x


def main(argv):
    def arg(flag, default):
        return argv[argv.index(flag) + 1] if flag in argv else default

    out = run(
        arg("--config", "configs/real_action_replay_stage1_prereg.json"),
        arg("--output-root", "outputs"),
        argv,
        arg("--lockfile", "uv.lock"),
        workers=int(arg("--workers", "1")),
        phase=arg("--phase", "pilot"),
    )
    print(out)
    print((out / "summary.json").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
