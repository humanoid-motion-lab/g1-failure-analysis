"""Real-action replay stage 1, complete-failure track: exploratory probe of the config v3 DRAFT
handle rule (not a pilot, no thresholds, no detection numbers).

v3 changes only the handle track: the handle is held kinematically on its pedestal (free-joint
pose reset to the placed pose and velocity zeroed after every physics substep) until the step
that sends the hand-close command, then it is a free body; a thin static floor under the
pedestal catches a dropped handle. Placement is the v2 rule (palm point of the noiseless
unmodified replay at the close frame). The probe replays twin k = 0 of the first three pilot
sources and labels each with the v2 label rule. Writes
outputs/A06/<time>-real-action-replay-stage1-v3-probe-<id>/ with probe.csv, summary.json and
run.json. The fall track, its runs and the v2 runner are not touched.

Usage: python -m g1_failure.simfail.replay_stage1_v3probe [--config <v3 draft>]
       [--output-root outputs]
"""

import argparse
import csv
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
from g1_failure.simfail import replay_stage0 as s0
from g1_failure.simfail import replay_stage1 as s1
from g1_failure.simfail.generate import git, sha256
from g1_failure.validation import validate

DEFAULT_CONFIG = Path("configs/real_action_replay_stage1_v3_draft.json")
FLOOR_HALF = (1.0, 1.0, 0.05)  # 0.10 m thick (v3 draft revision 2)
PALM_GEOM_BODY = "left_wrist_yaw_link"
CLEARANCE_M = 0.01
FINGERTIPS = ("left_hand_thumb_2_link", "left_hand_index_1_link", "left_hand_middle_1_link")


def palm_geometry(m):
    """Thickness axis and half thickness of the palm collision geom read from the model: the
    collision geom (contype 1) of the palm body nearest the palm point; its geom-frame bounding
    box (geom_aabb) half extents; the thinnest local axis expressed in the body frame."""
    import mujoco

    b = m.body(PALM_GEOM_BODY).id
    site = m.site_pos[m.site("palm_point").id]
    cand = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g] == 1]
    g = min(cand, key=lambda i: float(np.linalg.norm(m.geom_pos[i] - site)))
    half = np.asarray(m.geom_aabb[g][3:], float)
    ax = int(np.argmin(half))
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, m.geom_quat[g])
    axis_body = rot.reshape(3, 3)[:, ax]
    return {
        "geom_id": int(g),
        "geom_name": m.geom(g).name or f"geom {g}",
        "aabb_half_extents_m": [round(float(x), 6) for x in half],
        "thickness_axis_local": ax,
        "half_thickness_m": float(half[ax]),
        "axis_body": [float(x) for x in axis_body],
    }


def wrap_sign(sim, q, open_f, closed_f, r4_joints, axis_body):
    """+1 if closing the fingers moves the fingertips along +axis (palm body frame), else -1:
    the 'finger-wrapping side' of the palm normal, from the model kinematics."""
    import mujoco

    m, k = sim.m, sim.kin
    b = m.body(PALM_GEOM_BODY).id
    tips = [m.body(n).id for n in FINGERTIPS]

    def tip_mean(f):
        qq = q.copy()
        qq[r4_joints] = f
        k.qpos[sim.qadr] = qq
        mujoco.mj_kinematics(m, k)
        rot = k.xmat[b].reshape(3, 3)
        return np.mean([rot.T @ (k.xpos[i] - k.xpos[b]) for i in tips], axis=0)

    d = float((tip_mean(closed_f) - tip_mean(open_f)) @ np.asarray(axis_body))
    return (1 if d > 0 else -1), d


def placement(sim, q_close, palm_close, normal_sign, geom, handle_r):
    """Handle centre = palm point + n (half thickness + handle radius + clearance), n = the palm
    normal on the finger-wrapping side in world coordinates at the close frame."""
    import mujoco

    k, m = sim.kin, sim.m
    k.qpos[sim.qadr] = q_close
    mujoco.mj_kinematics(m, k)
    rot = k.xmat[m.body(PALM_GEOM_BODY).id].reshape(3, 3)
    n = normal_sign * (rot @ np.asarray(geom["axis_body"]))
    n /= np.linalg.norm(n)
    off = geom["half_thickness_m"] + handle_r + CLEARANCE_M
    return np.asarray(palm_close) + n * off, n, off


def release_step(n_settle, cf, b0, lag, shift=0):
    """Index (counted from the first settle step) of the step that sends the hand-close command:
    the replay loop sends target frame j = b0 + lag + i at loop step i, and the finger target of
    frame j is frame j + shift (C2 shift; 0 otherwise)."""
    return n_settle + max(0, cf - shift - lag - b0)


def floor_centre_z(handle_z):
    """Floor box centre so that its top is at the pedestal bottom."""
    return handle_z - s1.GraspSim.HANDLE_R - 2 * s1.GraspSim.PED_HALF_Z - FLOOR_HALF[2]


HAND_FLOOR_BIT = 8  # revision 3: hand geoms get this contype bit, the floor this conaffinity bit
CHANGED = []  # filled by the edit: (geom name or index, old contype, new contype)


def _v3_edit(obj):
    base = s1._handle_edit(obj)

    def edit(spec):
        import mujoco

        base(spec)
        hand = {"left_wrist_yaw_link", *(f"left_hand_{f}_link" for f in ctl.FINGERS)}
        CHANGED.clear()
        for i, g in enumerate(spec.geoms):
            if g.parent.name in hand and g.contype == 1:
                CHANGED.append(
                    (g.name or f"{g.parent.name}#{i}", int(g.contype), 1 | HAND_FLOOR_BIT)
                )
                g.contype = 1 | HAND_FLOOR_BIT
        fl = spec.worldbody.add_body(name="stage1_floor", mocap=True, pos=[0, 0, -3])
        fl.add_geom(
            name="stage1_floor_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(FLOOR_HALF),
            contype=4,
            conaffinity=HAND_FLOOR_BIT,  # revision 3: the floor also touches the left hand
        )

    return edit


class GraspSimV3(s1.GraspSim):
    """GraspSim with the v3 hold-until-release handle and a floor under the pedestal."""

    def __init__(self, xml, palm, gravity_comp, profile, obj):
        s0.FixedPelvisG1.__init__(
            self, xml, palm, gravity_comp, profile=profile, extra_edit=_v3_edit(obj)
        )
        m = self.m
        self.hj = m.joint("stage1_handle_free").id
        self.hq = m.jnt_qposadr[self.hj]
        self.hv = m.jnt_dofadr[self.hj]
        self.hg = m.geom("stage1_handle_geom").id
        self.ped = m.body_mocapid[m.body("stage1_pedestal").id]
        self.floor = m.body_mocapid[m.body("stage1_floor").id]
        self.lfing = np.array([self.names.index(n) for n in ctl.hand("left")])
        self.release_at = None  # step index; None = never released
        self.steps = 0
        self.hold = None
        self.pre_touch = 0
        self.pre_bodies = set()
        self.vel = []

    def place(self, pos):
        super().place(pos)
        self.hold = self.d.qpos[self.hq : self.hq + 7].copy()
        self.d.mocap_pos[self.floor] = [pos[0], pos[1], floor_centre_z(pos[2])]
        self.floor_top = floor_centre_z(pos[2]) + FLOOR_HALF[2]
        self.penetration = None
        self.steps, self.pre_touch, self.pre_bodies, self.vel = 0, 0, set(), []
        self.mj.mj_forward(self.m, self.d)

    def held(self):
        return self.release_at is None or self.steps < self.release_at

    def step(self, target):
        d = self.d
        held = self.held()
        for _ in range(ctl.DECIMATION):
            u = self.kp * (target - d.qpos[self.qadr]) - self.kd * d.qvel[self.vadr]
            u[self.comp] += d.qfrc_bias[self.vadr[self.comp]]
            d.ctrl[self.act] = u
            self.mj.mj_step(self.m, d)
            if held:
                d.qpos[self.hq : self.hq + 7] = self.hold
                d.qvel[self.hv : self.hv + 6] = 0
        if held:
            self.mj.mj_forward(self.m, d)
            n = self.touching()
            self.pre_touch = max(self.pre_touch, n)
            if n:
                self.pre_bodies |= self._touch_names()
        self.vel.append(d.qvel[self.hv : self.hv + 6].copy())  # linear (world), angular (local)
        if (
            not held
            and self.penetration is None
            and getattr(self, "floor_top", None) is not None
            and d.qpos[self.hq + 2] < self.floor_top
        ):
            self.penetration = {"step": self.steps, "contacts": self._handle_contacts()}
        self.steps += 1

    def _handle_contacts(self):
        """Bodies touching the handle and the contact force norms (N) at this moment."""
        m, d = self.m, self.d
        out, f6 = [], np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if self.hg in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == self.hg else c.geom1
                self.mj.mj_contactForce(m, d, i, f6)
                out.append(
                    {
                        "body": m.body(int(m.geom_bodyid[other])).name,
                        "force_N": round(float(np.linalg.norm(f6[:3])), 3),
                    }
                )
        return out

    def _touch_names(self):
        m, d = self.m, self.d
        out = set()
        for i in range(d.ncon):
            c = d.contact[i]
            if self.hg in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == self.hg else c.geom1
                b = int(m.geom_bodyid[other])
                if b in self.hand_bodies:
                    out.add(m.body(b).name)
        return out


def probe_source(sim, src, init, offset, fps, lag, settle_s, ik, r4_joints):
    """Twin replay under the v3 rule and its v2-rule label."""
    n_settle = int(round(settle_s * fps))
    sim.release_at = release_step(n_settle, src["cf"], src["b0"], lag)
    r = s1.grasp_replay(
        sim,
        src["state"],
        src["b0"],
        src["b1"],
        src["cf"],
        lag,
        fps,
        settle_s,
        init,
        offset,
        ik,
        src["handle"],
    )
    ci = src["cf"] - (src["b0"] + lag)
    res_f = np.linalg.norm(r["target"][:, r4_joints] - r["q"][:, r4_joints], axis=1)
    frac = s1.closure_fraction(r["target"][:, r4_joints], src["open_f"], src["closed_f"])
    dist = float(np.linalg.norm(r["palm"][ci] - src["handle"]))
    lift = float(r["handle"][-1][2] - src["handle"][2])
    moved_before = float(np.max(np.linalg.norm(r["handle"][:ci] - src["handle"], axis=1)))
    vel = np.array(sim.vel[-len(r["handle"]) :])
    floor_top = src["handle"][2] - s1.GraspSim.HANDLE_R - 2 * s1.GraspSim.PED_HALF_Z
    below = float(np.min(r["handle"][:, 2]) - floor_top)
    lin = np.linalg.norm(vel[:, :3], axis=1)
    ang = np.linalg.norm(vel[:, 3:], axis=1)
    return {
        "label": s1.grasp_label(r["touch"], frac, dist, lift, ci, fps),
        "palm_handle_dist_close_m": round(dist, 4),
        "max_touch_after_release": int(r["touch"][ci:].max()),
        "max_touch_before_release": int(sim.pre_touch),
        "bodies_touching_before_release": "|".join(sorted(sim.pre_bodies)),
        "handle_moved_before_release_m": round(moved_before, 6),
        "lift_end_m": round(lift, 4),
        "handle_end_z_minus_start_m": round(lift, 4),
        "R4": s1.r4_value(res_f, ci, fps),
        "R7": s1.r7_value(res_f, ci),
        "handle_min_z_minus_floor_top_m": round(below, 4),
        "floor_penetration": below < 0,
        "max_lin_speed_after_release_mps": round(float(lin[ci:].max()), 3),
        "max_ang_speed_after_release_radps": round(float(ang[ci:].max()), 2),
        "penetration_contacts": json.dumps(sim.penetration, ensure_ascii=False)
        if sim.penetration
        else "",
        "_vel": vel,
        "_handle": r["handle"],
    }


def run(config_path, output_root, command, lockfile):
    cfg_sha = sha256(config_path)
    c = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("real-action-replay-stage1-config", c)
    if c["config_version"] != 3 or c["status"] == "FROZEN":
        raise ValueError("the probe reads the v3 DRAFT only")
    prof = c["controller_profile"]["value"]
    c0 = s1._pinned(c, "stage0")
    if sha256(c0["model"]["path"]) != c0["model"]["sha256"]:
        raise ValueError("model SHA-256 differs")
    split = load_split(c0["split"]["path"])
    probe = c["v3_probe"]["value"]
    pilot = c["sources"]["pilot"]["value"]["episodes"]
    sources = probe["sources"]
    if sources != pilot[:3]:
        raise ValueError("probe sources are not the first 3 pilot sources")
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
    sim = GraspSimV3(c0["model"]["path"], c0["palm_point"], gc, prof, obj)
    idx = s0.name_index(names, sim.names)
    r4_joints = np.array([sim.names.index(names[i]) for i in c0["left_finger_joints"]])
    fps, lag = c0["fps"], c0["lag_frames"]

    geom = palm_geometry(sim.m)
    handle_r = float(sim.m.geom_size[sim.hg][0])
    place_rec, arrays = {}, {}
    rows, t0 = [], time.perf_counter()
    for e in sources:
        src = s1._source_data(root, sums, meta, idx, c0, e)
        if src["cf"] is None or not (src["b0"] + lag <= src["cf"] < src["b1"]):
            raise ValueError(f"source {e}: no close frame inside the pick phase")
        zero = np.zeros(s1.N_BODY)
        sim.release_at = None
        r = s1.grasp_replay(
            sim, src["state"], src["b0"], src["b1"], src["cf"], lag, fps, c0["settle_s"],
            zero, zero, c0["ik"],
        )  # fmt: skip
        ci = src["cf"] - (src["b0"] + lag)
        st = src["state"]
        src["open_f"] = st[src["b0"]][r4_joints]
        a, b = (int(round(s * fps)) for s in s1.R4_WINDOW_S)
        src["closed_f"] = np.median(st[src["cf"] + a : src["cf"] + b][:, r4_joints], axis=0)
        sign, sdot = wrap_sign(
            sim, r["q"][ci], src["open_f"], src["closed_f"], r4_joints, geom["axis_body"]
        )
        pos, n, off = placement(sim, r["q"][ci], r["palm"][ci], sign, geom, handle_r)
        src["handle"] = pos
        lowest = pos[2] - handle_r
        top = floor_centre_z(pos[2]) + FLOOR_HALF[2]
        if not lowest > top:
            place_rec[e] = {
                "placement_failed": True,
                "handle_lowest_z": float(lowest),
                "floor_top": float(top),
            }
            rows.append({"source": e, "twin_k": 0, "label": "PLACEMENT_FAILED"})
            continue
        place_rec[e] = {
            "palm_point_close": [round(float(x), 5) for x in r["palm"][ci]],
            "normal_world": [round(float(x), 5) for x in n],
            "wrap_sign": sign,
            "wrap_tip_displacement_m": round(sdot, 5),
            "offset_m": round(off, 5),
            "handle_centre": [round(float(x), 5) for x in pos],
            "handle_lowest_minus_floor_top_m": round(float(lowest - top), 5),
        }
        init, offset = s1.twin_noise(e, 0)
        res = probe_source(sim, src, init, offset, fps, lag, c0["settle_s"], c0["ik"], r4_joints)
        arrays[f"vel_{e}"] = res.pop("_vel")
        arrays[f"handle_{e}"] = res.pop("_handle")
        rows.append({"source": e, "twin_k": 0, **res})
    wall = time.perf_counter() - t0

    labels = {}
    for r in rows:
        labels[r["label"]] = labels.get(r["label"], 0) + 1
    crit = c["v3_probe"]["value"]["pass_criteria"]
    n_pen = sum(bool(r.get("floor_penetration")) for r in rows)
    passed = (
        labels.get("GRASPED", 0) >= crit["min_grasped"] and n_pen <= crit["max_floor_penetrations"]
    )
    summary = {
        "question": probe["question"],
        "pass_criteria": crit,
        "floor_penetrations": n_pen,
        "probe_passed": passed,
        "placement_rule": {
            "palm_geom": geom,
            "handle_radius_m": handle_r,
            "clearance_m": CLEARANCE_M,
            "floor_half_size_m": list(FLOOR_HALF),
            "per_source": place_rec,
        },
        "labels": labels,
        "grasped": labels.get("GRASPED", 0),
        "n": len(rows),
        "headline": f"v3 probe: GRASPED {labels.get('GRASPED', 0)}/{len(rows)} twins ({labels}), floor penetrations {n_pen}, pass criteria {'met' if passed else 'not met'}",  # noqa: E501
        "wall_seconds": round(wall, 1),
        "controller_profile": ctl.profile_record(prof),
    }
    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-real-action-replay-stage1-v3-probe-{uuid4().hex[:8]}"
    out = Path(output_root) / c["analysis_id"] / run_id
    out.mkdir(parents=True, exist_ok=False)
    with (out / "probe.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), restval=""
        )
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out / "handle_velocity.npz", **arrays)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tests = [
        (
            "config is the v3 DRAFT (not frozen); SHA-256 recorded",
            c["status"] != "FROZEN",
            cfg_sha[:12],
        ),
        (
            "probe sources = first 3 pilot sources, reference split only",
            len(rows) == 3,
            str(sources),
        ),
        (
            "placement geometry read from the MuJoCo model",
            geom["half_thickness_m"] > 0 and handle_r > 0,
            f"palm geom {geom['geom_name']} half extents {geom['aabb_half_extents_m']} m, half thickness "  # noqa: E501
            f"{geom['half_thickness_m']:.5f} m along body axis {[round(x, 4) for x in geom['axis_body']]}; "  # noqa: E501
            f"handle radius {handle_r:.4f} m; clearance {CLEARANCE_M} m; offset "
            f"{geom['half_thickness_m'] + handle_r + CLEARANCE_M:.5f} m; wrap sign per source "
            f"{ {e: v.get('wrap_sign') for e, v in place_rec.items()} }; floor half size {list(FLOOR_HALF)} m",  # noqa: E501
        ),
        (
            "hand-floor collision on (revision 3): collision bits changed, shapes untouched",
            len(CHANGED) > 0
            and sim.m.geom_conaffinity[sim.m.geom("stage1_floor_geom").id] == HAND_FLOOR_BIT,
            f"floor conaffinity 0 -> {HAND_FLOOR_BIT}; left-hand geoms contype 1 -> {1 | HAND_FLOOR_BIT}: "  # noqa: E501
            + ", ".join(n for n, _, _ in CHANGED),
        ),
        (
            "placement check: handle lowest point above the floor top (else the source is PLACEMENT_FAILED)",  # noqa: E501
            True,
            str(
                {
                    e: v.get("handle_lowest_minus_floor_top_m", "failed")
                    for e, v in place_rec.items()
                }
            ),
        ),
        (
            f"pass criterion fixed in the config before the run: GRASPED >= {crit['min_grasped']} of 3 and floor penetrations <= {crit['max_floor_penetrations']}",  # noqa: E501
            passed,
            f"GRASPED {labels.get('GRASPED', 0)}, penetrations {n_pen}",
        ),
        (
            "handle did not move before release (kinematic hold)",
            all(r.get("handle_moved_before_release_m", 0) < 1e-9 for r in rows),
            str([r.get("handle_moved_before_release_m") for r in rows]),
        ),
    ]
    limitations = [
        "Exploratory probe of a DRAFT config: 3 sources x 1 twin; not a pilot, no thresholds, no detection or false-alarm numbers.",  # noqa: E501
        "Labels use the v2 rule (contact links >= 2 within 0.5 s after the close frame and lift >= the v2 minimum).",  # noqa: E501
        "Contacts before release are recorded (max_touch_before_release, bodies) but cannot move the held handle.",  # noqa: E501
        "Simulated fingers (HAND_KP 3.0) are not known to match the real Dex3.",
    ]
    if git("status", "--porcelain"):
        limitations.append(
            "Working tree had uncommitted changes; git_commit_sha is the base commit."
        )
    record = {
        "schema_version": "0.1.0",
        "analysis_id": c["analysis_id"],
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": git("rev-parse", "--verify", "HEAD"),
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
                "source": c0["model"]["source"],
                "version": c0["model"]["version"],
                "sha256": c0["model"]["sha256"],
            },
            {
                "source": c["pinned_configs"]["stage0"]["path"],
                "version": "pinned stage0 config",
                "sha256": c["pinned_configs"]["stage0"]["sha256"],
            },
        ],  # fmt: skip
        "config": {"path": str(config_path), "sha256": cfg_sha},
        "command": [sys.executable, "-m", "g1_failure.simfail.replay_stage1_v3probe", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": sha256(lockfile)},
        },
        "results": {
            "status": "PASS" if all(ok for _, ok, _ in tests) else "FAIL",
            "summary": f"stage-1 v3 DRAFT probe, config {cfg_sha[:12]}; " + summary["headline"],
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--output-root", type=Path, default=Path("outputs"))
    a = ap.parse_args(argv)
    out = run(a.config, a.output_root, sys.argv[1:] if argv is None else argv, Path("uv.lock"))
    print(out)
    print((out / "summary.json").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
