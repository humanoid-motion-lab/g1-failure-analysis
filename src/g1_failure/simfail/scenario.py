"""Bimanual squeeze-lift of a box from a table by the WBC-balanced G1 (scripted operator).

Synthetic simplifications (reported as limitations): rigid box; the grasp is a palm squeeze through
four spring-mounted spheres per palm (the box collides only with these pads, the table and the
floor); arm joints get IK targets, PD and gravity compensation."""

import numpy as np

from g1_failure.simfail import controller

CTRL_DT = controller.PHYS_DT * controller.DECIMATION
Q_NOM = np.array([-0.3, 0.3, 0.0, 0.8, 0.0, 0.0, 0.0])
MIRROR = np.array([1, -1, -1, 1, -1, 1, -1])
RATE = 0.03  # max arm target change per control step (rad), 1.5 rad/s
TABLE_TOP = 0.70
CLOSE_DIR = np.array([0, 0.5, 1, -1, -1, -1, -1, 0, -0.5, -1, 1, 1, 1, 1], float)
PADS = [(-0.04, -0.035), (-0.04, 0.035), (0.04, -0.035), (0.04, 0.035)]
PHASES = [
    ("settle", 2.0),
    ("raise", 1.5),
    ("reach", 1.5),
    ("descend", 1.0),
    ("squeeze", 1.5),
    ("lift", 2.0),
    ("hold", None),
    ("lower", 2.0),
    ("release", 1.0),
]


def make_model(scene, p):
    import mujoco

    bh = p["box_half"]

    def edit(spec):
        wb = spec.worldbody
        table = wb.add_body(name="table", pos=[p["box_x"] + 0.08, 0, TABLE_TOP / 2])
        table.add_geom(
            name="table",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.2, 0.35, TABLE_TOP / 2],
            rgba=[0.5, 0.4, 0.3, 1],
            contype=5,
            conaffinity=5,
        )
        floor = spec.geom("floor")
        floor.contype = 5
        floor.conaffinity = 5
        box = wb.add_body(
            name="box", pos=[p["box_x"] + p["pos_err"][0], p["pos_err"][1], TABLE_TOP + bh[2]]
        )
        box.add_freejoint(name="box_free")
        box.add_geom(
            name="box",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=bh,
            mass=p["mass"],
            priority=1,
            contype=6,
            conaffinity=6,
            friction=[p["mu"], 0.02, 0.002],
            condim=6,
            rgba=[0.8, 0.3, 0.3, 1],
        )
        for side, sg in (("left", -1), ("right", 1)):
            wrist = spec.body(f"{side}_wrist_yaw_link")
            for i, (px, pz) in enumerate(PADS):
                pad = wrist.add_body(name=f"{side}_padb{i}", pos=[0.09 + px, sg * 0.075, pz])
                pad.add_joint(
                    name=f"{side}_padj{i}",
                    type=mujoco.mjtJoint.mjJNT_SLIDE,
                    axis=[0, sg, 0],
                    stiffness=1500,
                    damping=8,
                    range=[-0.015, 0.0],
                    limited=True,
                    armature=0.001,
                )
                pad.add_geom(
                    name=f"{side}_pad{i}",
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    size=[0.012, 0, 0],
                    contype=2,
                    conaffinity=2,
                    friction=[1.0, 0.02, 0.002],
                    condim=6,
                    mass=0.005,
                )
            wrist.add_site(name=f"{side}_palm", pos=[0.09, sg * 0.082, 0], size=[0.01] * 3)

    m = controller.build_model(scene, edit)
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    m.opt.impratio = 10
    m.opt.noslip_iterations = 5
    return m


class BoxSqueeze:
    def __init__(self, scene, policy_dir, params):
        import mujoco

        self.mujoco = mujoco
        self.p = params
        self.m = m = make_model(scene, params)
        self.s = controller.BalancedG1(m, policy_dir)
        self.box = m.body("box").id
        self.box_geom = m.geom("box").id
        self.table = m.body("table").id
        self.site = {s: m.site(f"{s}_palm").id for s in ("left", "right")}
        self.arm_q = {
            s: self.s.bq[15 + 7 * i : 22 + 7 * i] for i, s in enumerate(("left", "right"))
        }
        self.arm_v = {
            s: self.s.bv[15 + 7 * i : 22 + 7 * i] for i, s in enumerate(("left", "right"))
        }
        self.hand_bodies = {
            s: {m.body(f"{s}_wrist_yaw_link").id}
            | {m.body(f"{s}_hand_{f}_link").id for f in controller.FINGERS}
            | {m.body(f"{s}_padb{i}").id for i in range(len(PADS))}
            for s in ("left", "right")
        }
        self.ik_data = mujoco.MjData(m)
        self.q_ik = None
        self.push_body = m.body("torso_link").id

    def ik(self, targets, iters=15):
        """Palm-site position + world-aligned wrist orientation, on a kinematic copy."""
        mj, m, d2 = self.mujoco, self.m, self.ik_data
        d2.qpos[:] = self.s.d.qpos
        warm = self.q_ik if self.q_ik is not None else self.s.arm_target
        for i, side in enumerate(("left", "right")):
            d2.qpos[self.arm_q[side]] = warm[7 * i : 7 * i + 7]
        for _ in range(iters):
            mj.mj_kinematics(m, d2)
            mj.mj_comPos(m, d2)
            for side, tgt in targets.items():
                sid = self.site[side]
                jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
                mj.mj_jacSite(m, d2, jp, jr, sid)
                rot = d2.site_xmat[sid].reshape(3, 3)
                er = 0.5 * sum(np.cross(rot[:, i], np.eye(3)[:, i]) for i in range(3))
                e = np.concatenate([tgt - d2.site_xpos[sid], 0.5 * er])
                jac = np.vstack([jp, 0.5 * jr])[:, self.arm_v[side]]
                pinv = jac.T @ np.linalg.inv(jac @ jac.T + 3e-3 * np.eye(6))
                qa = self.arm_q[side]
                qn = Q_NOM if side == "left" else Q_NOM * MIRROR
                dq = pinv @ e + (np.eye(7) - pinv @ jac) @ (0.2 * (qn - d2.qpos[qa]))
                d2.qpos[qa] += np.clip(dq, -0.2, 0.2)
                lo, hi = m.jnt_range[[m.dof_jntid[v] for v in self.arm_v[side]]].T
                d2.qpos[qa] = np.clip(d2.qpos[qa], lo, hi)
        self.q_ik = np.concatenate([d2.qpos[self.arm_q["left"]], d2.qpos[self.arm_q["right"]]])
        return self.q_ik.copy()

    def contact_forces(self):
        mj, m, d = self.mujoco, self.m, self.s.d
        f = {"left": 0.0, "right": 0.0, "table": 0.0}
        c6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if self.box_geom not in (c.geom1, c.geom2):
                continue
            other = m.geom_bodyid[c.geom2 if c.geom1 == self.box_geom else c.geom1]
            mj.mj_contactForce(m, d, i, c6)
            for s in ("left", "right"):
                if other in self.hand_bodies[s]:
                    f[s] += abs(c6[0])
            if other == self.table:
                f["table"] += abs(c6[0])
        return f

    def run(self):
        p, s = self.p, self.s
        bh = p["box_half"]
        xb, zb = p["box_x"] + p["grasp_dx"], TABLE_TOP + bh[2]  # where the operator believes it is
        yw, ys = bh[1] + 0.12, bh[1] - p["squeeze"]
        goal = {
            "raise": (0.05, yw, zb + 0.2, 0.0),
            "reach": (xb, yw, zb + 0.18, 0.0),
            "descend": (xb, yw, zb, 0.0),
            "squeeze": (xb, ys, zb, p["close"]),
            "lift": (xb, ys, zb + p["lift"], p["close"]),
            "hold": (xb, ys, zb + p["lift"], p["close"]),
            "lower": (xb, ys, zb + 0.005, p["close"]),
            "release": (xb, yw, zb + 0.005, 0.0),
        }
        left_off = np.array(p["left_off"])
        er = p["early_release"]
        rec, prev = [], None
        for ph, dur in PHASES:
            n = int(round((p["hold_s"] if dur is None else dur) / CTRL_DT))
            if ph != "settle":
                start = prev if prev is not None else (*s.d.site_xpos[self.site["left"]], 0.0)
            for k in range(n):
                a = (k + 1) / n
                sm = a * a * (3 - 2 * a)
                close = 0.0
                released = bool(er) and (
                    ph == er[0] and a >= er[1] or (er[0] == "lift" and ph == "hold")
                )
                if ph != "settle":
                    x, y, z, close = (start[i] + (goal[ph][i] - start[i]) * sm for i in range(4))
                    yl = yw if released and er[2] in ("left", "both") else y
                    yr = yw if released and er[2] in ("right", "both") else y
                    q_ik = self.ik(
                        {"left": np.array([x, yl, z]) + left_off, "right": np.array([x, -yr, z])}
                    )
                    s.arm_target = s.arm_target + np.clip(q_ik - s.arm_target, -RATE, RATE)
                hc = close * CLOSE_DIR
                if er and ph == er[0] and a >= er[1]:
                    hc = hc.copy()
                    if er[2] in ("left", "both"):
                        hc[:7] = 0
                    if er[2] in ("right", "both"):
                        hc[7:] = 0
                s.hand_target = hc
                s.cmd = np.array([p["walk_vx"], 0, 0]) if ph == "hold" else np.zeros(3)
                s.d.xfrc_applied[:] = 0
                if ph == "hold" and p["push_N"] > 0 and abs(k * CTRL_DT - p["push_t"]) < 0.1:
                    dx, dy = p["push_dir"]
                    s.d.xfrc_applied[self.push_body, :3] = [p["push_N"] * dx, p["push_N"] * dy, 0]
                s.step()
                if ph != "settle" and k == n - 1:
                    prev = goal[ph]
                d = s.d
                f = self.contact_forces()
                bz_axis = d.xmat[self.box].reshape(3, 3)[:, 2]
                rec.append(
                    {
                        "phase": ph,
                        "hand_target": s.hand_target.copy(),
                        "hand_q": d.qpos[s.hq].copy(),
                        "arm_target": s.arm_target.copy(),
                        "arm_q": d.qpos[s.bq[15:]].copy(),
                        "lower_target": s.lower_target(),
                        "lower_q": d.qpos[s.bq[:15]].copy(),
                        "palm_L": d.site_xpos[self.site["left"]].copy(),
                        "palm_R": d.site_xpos[self.site["right"]].copy(),
                        "box_pos": d.xpos[self.box].copy(),
                        "box_tilt": float(np.degrees(np.arccos(np.clip(bz_axis[2], -1, 1)))),
                        "f_L": f["left"],
                        "f_R": f["right"],
                        "f_table": f["table"],
                        "pelvis": d.qpos[:3].copy(),
                        "tilt": s.tilt(),
                        "cmd": s.cmd.copy(),
                        "push": float(np.linalg.norm(d.xfrc_applied[self.push_body, :3])),
                    }
                )
        return {k: np.array([r[k] for r in rec]) for k in rec[0]}


def box_rest_z(params):
    return TABLE_TOP + params["box_half"][2]
