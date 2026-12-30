# ruff: noqa: E501
"""Where can stage-1 fall-track modifications enter the GR00T Balance policy? (synthetic probe)

Usage: python -m g1_failure.simfail.policy_injection_probe [--config configs/real_action_replay_stage0b.json]

No dataset is read. The robot stands in the policy's default stance (arms at REST_ARMS) and each
probe holds one injection for 3 s after a 1 s settle:
- command inputs of the policy observation (upstream g1_gear_wbc_policy.py: obs[3] base height
  command, obs[4:7] torso roll/pitch/yaw command): pitch and height commands;
- output override: an offset added to the policy's waist-pitch or knee targets after inference
  (the policy keeps running and sees the result through its joint observations);
- arm targets (external to the policy): shoulder-pitch swing.
Reported per probe: torso tilt and waist-pitch angle reached, pelvis height, and whether the
robot fell (stage-0b rule). Used to decide which modifications stay in the stage-1 draft.
"""

import json
import sys
from pathlib import Path

import numpy as np

from g1_failure.simfail import controller as ctl
from g1_failure.simfail import replay_stage0b as rb


class ProbeG1(ctl.BalancedG1):
    """BalancedG1 with an additive offset on the 15 lower-body targets after policy inference."""

    lower_offset = np.zeros(15)

    def step(self):
        self.history.append(self.observation())
        x = np.concatenate(self.history).astype(np.float32)[None]
        name = "Balance" if np.linalg.norm(self.cmd) < 0.05 else "Walk"
        self.action = self.policy[name].run(None, {"input": x})[0][0].astype(float)
        lower = self.action * ctl.ACTION_SCALE + ctl.DEFAULT_LOWER + self.lower_offset
        target = np.concatenate([lower, self.arm_target])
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


PROBES = [
    ("baseline", {}),
    *[(f"cmd_pitch_{v}", {"rpy": [0, v, 0]}) for v in (0.2, 0.4, 0.8)],
    *[(f"cmd_height_{v}", {"height": v}) for v in (0.65, 0.55, 0.45)],
    *[(f"out_waist_pitch_{v}", {"offset": {14: v}}) for v in (0.2, 0.4, 0.8)],
    *[(f"out_knees_{v}", {"offset": {3: v, 9: v}}) for v in (0.2, 0.4, 0.8)],
    *[(f"out_left_hip_pitch_{v}", {"offset": {0: v}}) for v in (-0.4, 0.4)],
    *[(f"arm_swing_{a}", {"swing": a}) for a in (0.5, 1.0, 1.5)],
]


def probe(scene, policy_dir, spec, settle_s=1.0, hold_s=3.0):
    import mujoco

    m = ctl.build_model(scene)
    g = ProbeG1(m, policy_dir)
    g.lower_offset = np.zeros(15)
    floor = m.geom("floor").id
    allowed = {m.body(b).id for b in rb.ALLOWED_FLOOR_BODIES}
    torso = m.body("torso_link").id
    wp = m.jnt_qposadr[m.joint("waist_pitch_joint").id]
    for _ in range(int(settle_s * 50)):
        g.step()
    if "rpy" in spec:
        g.rpy = np.array(spec["rpy"], float)
    if "height" in spec:
        g.height = spec["height"]
    for j, v in spec.get("offset", {}).items():
        g.lower_offset[j] = v
    tilt, wpitch, pz, bad = [], [], [], []
    for k in range(int(hold_s * 50)):
        if "swing" in spec:
            a = spec["swing"] * np.sin(2 * np.pi * 1.0 * k / 50)
            g.arm_target = ctl.REST_ARMS.copy()
            g.arm_target[0] += a
            g.arm_target[7] += a
        g.step()
        z = g.d.xmat[torso].reshape(3, 3)[:, 2]
        tilt.append(float(np.degrees(np.arccos(np.clip(z[2], -1, 1)))))
        wpitch.append(float(g.d.qpos[wp]))
        pz.append(float(g.d.qpos[2]))
        hit = False
        for i in range(g.d.ncon):
            c = g.d.contact[i]
            if floor in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == floor else c.geom1
                hit |= m.geom_bodyid[other] not in allowed
        bad.append(hit)
    del mujoco
    ff = rb.fall_frame(bad, pz, 0.3, 5)
    return {
        "torso_tilt_end_deg": round(float(np.mean(tilt[-25:])), 1),
        "waist_pitch_end_rad": round(float(np.mean(wpitch[-25:])), 3),
        "pelvis_z_end_m": round(float(np.mean(pz[-25:])), 3),
        "pelvis_z_min_m": round(float(np.min(pz)), 3),
        "fell": ff is not None,
        "fall_s": None if ff is None else round(ff / 50, 2),
    }


def main(argv):
    cfg = (
        argv[argv.index("--config") + 1]
        if "--config" in argv
        else "configs/real_action_replay_stage0b.json"
    )
    c = json.loads(Path(cfg).read_text(encoding="utf-8"))
    scene = c["scene"]["path"]
    pdir = Path(c["balance_policy_dir"]).expanduser()
    out = {name: probe(scene, pdir, spec) for name, spec in PROBES}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
