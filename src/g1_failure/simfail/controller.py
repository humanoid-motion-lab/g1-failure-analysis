"""G1 with 3-finger hands (mujoco_menagerie g1_with_hands) balanced by the GR00T decoupled-WBC
Balance/Walk ONNX policies. Lower body (legs + waist) from the policy, arms and hands from
external joint targets. CPU only. Gains and observation layout follow the upstream
decoupled_wbc g1_gear_wbc teleop configuration."""

import collections
from pathlib import Path

import numpy as np

LEGS = [
    f"{s}_{j}_joint"
    for s in ("left", "right")
    for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
]
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARM_JOINTS = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_roll",
    "wrist_pitch",
)
FINGERS = ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")


def arm(side):
    return [f"{side}_{j}_joint" for j in (*ARM_JOINTS, "wrist_yaw")]


def hand(side):
    return [f"{side}_hand_{f}_joint" for f in FINGERS]


BODY = LEGS + WAIST + arm("left") + arm("right")  # policy joint order, 29
KP = np.array(
    [150, 150, 150, 300, 40, 40] * 2 + [250] * 3 + [100, 100, 40, 40, 20, 20, 20] * 2, float
)
KD = np.array([2, 2, 2, 4, 2, 2] * 2 + [5] * 3 + [5, 5, 2, 2, 2, 2, 2] * 2, float)
DEFAULT_LOWER = np.array([-0.1, 0, 0, 0.3, -0.2, 0] * 2 + [0, 0, 0], float)
REST_ARMS = np.array([0.3, 0.25, 0, 0.9, 0, 0, 0, 0.3, -0.25, 0, 0.9, 0, 0, 0], float)
ANG_VEL_SCALE, DOF_VEL_SCALE, ACTION_SCALE = 0.25, 0.05, 0.25
CMD_SCALE = np.array([2.0, 2.0, 0.25])
PHYS_DT, DECIMATION = 0.002, 10  # 50 Hz policy
HAND_KP, HAND_KD = 3.0, 0.05
OBS_DIM, HISTORY = 86, 6


def gravity_in_body(q):
    """R(q)^T [0, 0, -1] for a (w, x, y, z) quaternion."""
    w, x, y, z = q
    return np.array([2 * (-x * z + w * y), -2 * (y * z + w * x), -(w * w - x * x - y * y + z * z)])


def tilt_deg(q):
    return float(np.degrees(np.arccos(np.clip(-gravity_in_body(q)[2], -1, 1))))


def build_model(scene, edit=None):
    """Compile the scene with all actuators turned into torque motors (PD is done here)."""
    import mujoco

    spec = mujoco.MjSpec.from_file(str(Path(scene).expanduser()))
    for a in spec.actuators:
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.gainprm[:] = 0
        a.gainprm[0] = 1
        a.biastype = mujoco.mjtBias.mjBIAS_NONE
        a.biasprm[:] = 0
        a.ctrlrange = a.forcerange
        a.ctrllimited = True
    if edit:
        edit(spec)
    model = spec.compile()
    model.opt.timestep = PHYS_DT
    return model


class BalancedG1:
    def __init__(self, model, policy_dir, arm_gravity_comp=True):
        import mujoco
        import onnxruntime as ort

        self.mujoco = mujoco
        self.m = model
        self.d = mujoco.MjData(model)
        jq = lambda n: model.jnt_qposadr[model.joint(n).id]  # noqa: E731
        jv = lambda n: model.jnt_dofadr[model.joint(n).id]  # noqa: E731
        by_joint = {int(model.actuator_trnid[i, 0]): i for i in range(model.nu)}
        hands = hand("left") + hand("right")
        self.bq = np.array([jq(n) for n in BODY])
        self.bv = np.array([jv(n) for n in BODY])
        self.ba = np.array([by_joint[model.joint(n).id] for n in BODY])
        self.hq = np.array([jq(n) for n in hands])
        self.hv = np.array([jv(n) for n in hands])
        self.ha = np.array([by_joint[model.joint(n).id] for n in hands])
        policy_dir = Path(policy_dir).expanduser()
        self.policy = {
            k: ort.InferenceSession(
                str(policy_dir / f"GR00T-WholeBodyControl-{k}.onnx"),
                providers=["CPUExecutionProvider"],
            )
            for k in ("Balance", "Walk")
        }
        self.arm_gravity_comp = arm_gravity_comp
        self.reset()

    def reset(self, pelvis_z=0.793):
        m, d = self.m, self.d
        self.mujoco.mj_resetData(m, d)
        d.qpos[2] = pelvis_z
        d.qpos[3:7] = [1, 0, 0, 0]
        d.qpos[self.bq[:15]] = DEFAULT_LOWER
        d.qpos[self.bq[15:]] = REST_ARMS
        self.action = np.zeros(15)
        self.history = collections.deque([np.zeros(OBS_DIM)] * HISTORY, maxlen=HISTORY)
        self.arm_target = REST_ARMS.copy()
        self.hand_target = np.zeros(14)
        self.cmd = np.zeros(3)
        self.height = 0.74
        self.rpy = np.zeros(3)
        self.steps = 0
        self.mujoco.mj_forward(m, d)

    def observation(self):
        d = self.d
        pad = np.zeros(29)
        pad[:15] = DEFAULT_LOWER
        o = np.zeros(OBS_DIM)
        o[0:3] = self.cmd * CMD_SCALE
        o[3] = self.height
        o[4:7] = self.rpy
        o[7:10] = d.qvel[3:6] * ANG_VEL_SCALE
        o[10:13] = gravity_in_body(d.qpos[3:7])
        o[13:42] = d.qpos[self.bq] - pad
        o[42:71] = d.qvel[self.bv] * DOF_VEL_SCALE
        o[71:86] = self.action
        return o

    def lower_target(self):
        """PD target of the 15 leg and waist joints from the last policy action (BODY order)."""
        return self.action * ACTION_SCALE + DEFAULT_LOWER

    def step(self):
        """One 50 Hz control step."""
        self.history.append(self.observation())
        x = np.concatenate(self.history).astype(np.float32)[None]
        name = "Balance" if np.linalg.norm(self.cmd) < 0.05 else "Walk"
        self.action = self.policy[name].run(None, {"input": x})[0][0].astype(float)
        target = np.concatenate([self.lower_target(), self.arm_target])
        d = self.d
        for _ in range(DECIMATION):
            d.ctrl[self.ba] = KP * (target - d.qpos[self.bq]) - KD * d.qvel[self.bv]
            if self.arm_gravity_comp:
                d.ctrl[self.ba[15:]] += d.qfrc_bias[self.bv[15:]]
            d.ctrl[self.ha] = (
                HAND_KP * (self.hand_target - d.qpos[self.hq]) - HAND_KD * d.qvel[self.hv]
            )
            self.mujoco.mj_step(self.m, d)
        self.steps += 1

    def tilt(self):
        return tilt_deg(self.d.qpos[3:7])
