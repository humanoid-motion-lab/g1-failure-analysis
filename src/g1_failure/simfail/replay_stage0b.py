# ruff: noqa: E501
"""Real action replay, stage 0b (fall track): free pelvis on the floor, no modification.

Usage: python -m g1_failure.simfail.replay_stage0b --config configs/real_action_replay_stage0b.json
       [--output-root outputs] [--lockfile uv.lock]

Reuses the stage-0 config (sources, window, palm point, gains) and replays the same ten normal
episodes with the pelvis free on the floor by two lower-body methods: leg_state_pd (every joint
PD-tracks observation.state, no balance controller) and balance_policy (GR00T Balance legs and
waist, arms and fingers track observation.state). The gate counts sources whose unmodified
replay does not fall. Falls are floor contacts by bodies other than the feet and hands (or a
very low pelvis); the v1 fall rule (pelvis below 0.5 m or tilt above 40 deg) is recorded only.
"""

import csv
import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.reference.split import load_split, require_allowed
from g1_failure.simfail import controller as ctl
from g1_failure.simfail import replay_stage0 as s0
from g1_failure.simfail.generate import git, sha256
from g1_failure.validation import validate

METHODS = ("leg_state_pd", "balance_policy")
ALLOWED_FLOOR_BODIES = [f"{s}_ankle_roll_link" for s in ("left", "right")] + [
    f"{s}_{b}"
    for s in ("left", "right")
    for b in (
        "wrist_roll_link",
        "wrist_pitch_link",
        "wrist_yaw_link",
        *(f"hand_{f}_link" for f in ctl.FINGERS),
    )
]


# ---- pure helpers (tested on synthetic input) -------------------------------------------------
def fall_frame(bad_contact, pelvis_z, min_z, sustain):
    """First frame of a run of >= sustain frames with a forbidden floor contact or a low pelvis."""
    bad = np.asarray(bad_contact, bool) | (np.asarray(pelvis_z, float) < min_z)
    run = 0
    for i, b in enumerate(bad):
        run = run + 1 if b else 0
        if run >= sustain:
            return i - sustain + 1
    return None


def quat_aligning(v, target=(0.0, 0.0, 1.0)):
    """(w, x, y, z) quaternion of the shortest rotation taking unit vector v onto target."""
    v = np.asarray(v, float) / np.linalg.norm(v)
    t = np.asarray(target, float)
    c = float(np.clip(v @ t, -1, 1))
    axis = np.cross(v, t)
    s = np.linalg.norm(axis)
    if s < 1e-9:
        return np.array([1.0, 0, 0, 0]) if c > 0 else np.array([0.0, 1, 0, 0])
    ang = np.arctan2(s, c)
    return np.concatenate([[np.cos(ang / 2)], np.sin(ang / 2) * axis / s])


def gate_count(fell, min_standing):
    standing = sum(1 for f in fell if not f)
    return {"standing": standing, "n": len(fell), "pass": bool(standing >= min_standing)}


# ---- simulation ------------------------------------------------------------------------------
def _edit(palm):
    def edit(spec):
        spec.body(palm["body"]).add_site(name="palm_point", pos=palm["pos"], size=[0.01] * 3)

    return edit


class FreeG1:
    """Free-floating G1 on the floor; either own torque PD on all joints or the GR00T policy."""

    def __init__(self, scene, palm, gravity_comp, policy_dir=None, profile=ctl.DEFAULT_PROFILE):
        import mujoco

        self.mj = mujoco
        self.m = m = ctl.build_model(scene, _edit(palm))
        self.policy = None
        if policy_dir is not None:
            self.policy = ctl.BalancedG1(m, policy_dir, profile=profile)
            self.d = self.policy.d
        else:
            self.d = mujoco.MjData(m)
        self.kin = mujoco.MjData(m)
        self.names = ctl.BODY + ctl.hand("left") + ctl.hand("right")
        jid = [m.joint(n).id for n in self.names]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.vadr = np.array([m.jnt_dofadr[j] for j in jid])
        by_joint = {int(m.actuator_trnid[i, 0]): i for i in range(m.nu)}
        self.act = np.array([by_joint[j] for j in jid])
        self.profile = profile
        self.kp = np.concatenate([ctl.profile_gains(profile)[0], np.full(14, ctl.HAND_KP)])
        self.kd = np.concatenate([ctl.KD, np.full(14, ctl.HAND_KD)])
        groups = {"waist": ctl.WAIST, "arms": ctl.arm("left") + ctl.arm("right"), "legs": ctl.LEGS}
        comp = {n for g in gravity_comp for n in groups[g]}
        self.comp = np.array([n in comp for n in self.names])
        self.site = m.site("palm_point").id
        self.pelvis = m.body("pelvis").id
        self.floor = m.geom("floor").id
        allowed = {m.body(b).id for b in ALLOWED_FLOOR_BODIES}
        self.allowed = allowed
        self.foot_geoms = [
            g
            for g in range(m.ngeom)
            if m.geom_bodyid[g] in {m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")}
            and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
        ]
        self.feet = [m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
        self.larm = np.array([self.names.index(n) for n in ctl.arm("left")])

    # -- pose helpers
    def palm_in_pelvis(self, d=None):
        d = self.d if d is None else d
        r = d.xmat[self.pelvis].reshape(3, 3)
        return r.T @ (d.site_xpos[self.site] - d.xpos[self.pelvis])

    def real_palm(self, q):
        k = self.kin
        k.qpos[:] = 0
        k.qpos[3] = 1.0
        k.qpos[self.qadr] = q
        self.mj.mj_kinematics(self.m, k)
        return self.palm_in_pelvis(k)

    def place_on_floor(self, q):
        """Set joints to q, level the feet, then lower the robot until the lowest foot point is at z=0."""
        mj, m, d = self.mj, self.m, self.d
        d.qpos[:] = 0
        d.qpos[3] = 1.0
        d.qpos[self.qadr] = q
        mj.mj_kinematics(m, d)
        zf = np.mean([d.xmat[b].reshape(3, 3)[:, 2] for b in self.feet], axis=0)
        d.qpos[3:7] = quat_aligning(zf)
        mj.mj_kinematics(m, d)
        low = min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in self.foot_geoms)
        d.qpos[2] -= low - 0.001
        d.qvel[:] = 0
        mj.mj_forward(m, d)

    def step_pd(self, target):
        d = self.d
        for _ in range(ctl.DECIMATION):
            u = self.kp * (target - d.qpos[self.qadr]) - self.kd * d.qvel[self.vadr]
            u[self.comp] += d.qfrc_bias[self.vadr[self.comp]]
            d.ctrl[self.act] = u
            self.mj.mj_step(self.m, d)

    def step_policy(self, target):
        p = self.policy
        p.arm_target = target[15:29].copy()
        p.hand_target = target[29:43].copy()
        p.step()

    def bad_floor_contact(self):
        m, d = self.m, self.d
        for i in range(d.ncon):
            c = d.contact[i]
            if self.floor in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == self.floor else c.geom1
                if m.geom_bodyid[other] not in self.allowed:
                    return True
        return False

    def tilt(self):
        return ctl.tilt_deg(self.d.qpos[3:7])


def replay(sim, method, state, b0, b1, c0, settle_s):
    lag = c0["lag_frames"]
    if method == "leg_state_pd":
        sim.mj.mj_resetData(sim.m, sim.d)
        sim.place_on_floor(state[b0])
        step = sim.step_pd
    else:
        sim.policy.reset()
        sim.d.qpos[sim.qadr[15:]] = state[b0][15:]
        sim.mj.mj_forward(sim.m, sim.d)
        step = sim.step_policy
    for _ in range(int(round(settle_s * c0["fps"]))):
        step(state[b0])
    out = {"palm": [], "pelvis_z": [], "tilt": [], "bad": []}
    for k in range(b0, b1 - lag):
        step(state[k + lag])
        out["palm"].append(sim.palm_in_pelvis())
        out["pelvis_z"].append(float(sim.d.xpos[sim.pelvis][2]))
        out["tilt"].append(sim.tilt())
        out["bad"].append(sim.bad_floor_contact())
    return {k: np.array(v) for k, v in out.items()}


# ---- run -------------------------------------------------------------------------------------
def run(config_path, output_root, command, lockfile):
    c = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("real-action-replay-stage0b-config", c)
    if sha256(c["stage0_config"]["path"]) != c["stage0_config"]["sha256"]:
        raise ValueError("stage-0 config SHA-256 differs")
    c0 = json.loads(Path(c["stage0_config"]["path"]).read_text(encoding="utf-8"))
    validate("real-action-replay-stage0-config", c0)
    if (
        sha256(c["scene"]["path"]) != c["scene"]["sha256"]
        or sha256(c0["model"]["path"]) != c0["model"]["sha256"]
    ):
        raise ValueError("scene or robot model SHA-256 differs")
    pdir = Path(c["balance_policy_dir"]).expanduser()
    for k, h in c["balance_policy_sha256"].items():
        if sha256(pdir / f"GR00T-WholeBodyControl-{k}.onnx") != h:
            raise ValueError(f"{k} policy SHA-256 differs")
    if sha256(c0["split"]["path"]) != c0["split"]["sha256"]:
        raise ValueError("reference split SHA-256 differs")
    split = load_split(c0["split"]["path"])
    sources = s0.select_sources(
        split[c0["sources"]["role"]],
        split["flags"],
        c0["sources"]["exclude_flags"],
        c0["sources"]["n"],
        c0["sources"]["seed"],
    )
    sources = require_allowed(sources, split, [c0["sources"]["role"]])
    root = Path(c0["dataset"]["root"]).expanduser()
    sums = {}
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, rel = line.split(None, 1)
            sums[rel.strip()] = h
    names = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))["features"][
        "observation.state"
    ]["names"]
    meta = {
        m["episode_index"]: m
        for m in map(json.loads, (root / "meta" / "episodes.jsonl").read_text().splitlines())
    }
    prof = c.get("controller_profile", {}).get("name", ctl.DEFAULT_PROFILE)
    prof_src = c.get("controller_profile", {}).get("source_yaml")
    if prof_src is not None:
        if sha256(prof_src["path"]) != prof_src["sha256"]:
            raise ValueError("controller profile yaml SHA-256 differs")
        ctl.check_profile_yaml(
            prof, Path(prof_src["path"]).expanduser().read_text(encoding="utf-8")
        )
    gc = c0["controller"]["gravity_compensation"]
    sims = {
        "leg_state_pd": FreeG1(c["scene"]["path"], c0["palm_point"], gc, profile=prof),
        "balance_policy": FreeG1(
            c["scene"]["path"], c0["palm_point"], gc, policy_dir=pdir, profile=prof
        ),
    }
    idx = s0.name_index(names, sims["leg_state_pd"].names)
    import pyarrow.parquet as pq

    rows, finite, n_files = [], True, 0
    v1 = c["v1_fall_rule_recorded"]
    for e in sources:
        rel = f"data/chunk-000/episode_{e:06d}.parquet"
        if hashlib.sha256((root / rel).read_bytes()).hexdigest() != sums[rel]:
            raise ValueError(f"{rel} SHA-256 differs from SHA256SUMS")
        n_files += 1
        t = pq.read_table(root / rel, columns=["observation.state"]).to_pydict()
        state = np.stack(t["observation.state"]).astype(float)[:, idx]
        bi = c0["window"]["boundary_index"]
        b = np.rint(np.asarray(meta[e]["phase_boundaries_s"]) * c0["fps"]).astype(int)
        b0, b1 = int(b[bi[0]]), int(b[bi[1]])
        lag = c0["lag_frames"]
        for method in METHODS:
            sim = sims[method]
            real = np.array([sim.real_palm(q) for q in state[b0 + lag : b1]])
            r = replay(sim, method, state, b0, b1, c0, c["settle_s"])
            finite &= bool(np.isfinite(r["palm"]).all() and np.isfinite(r["pelvis_z"]).all())
            ff = fall_frame(
                r["bad"], r["pelvis_z"], c["fall"]["min_pelvis_z_m"], c["fall"]["sustain_frames"]
            )
            upto = len(r["palm"]) if ff is None else ff
            err = (
                np.linalg.norm(r["palm"][:upto] - real[:upto], axis=1)
                if upto
                else np.array([np.nan])
            )
            v1f = np.flatnonzero((r["pelvis_z"] < v1["pelvis_z_m"]) | (r["tilt"] > v1["tilt_deg"]))
            rows.append(
                {
                    "source": sources.index(e) + 1,
                    "method": method,
                    "n_frames": len(r["palm"]),
                    "fell": ff is not None,
                    "fall_s": None if ff is None else round(ff / c0["fps"], 2),
                    "palm_err_median_m_before_fall": float(np.median(err)),
                    "pelvis_z_median_m": float(np.median(r["pelvis_z"][:upto])) if upto else None,
                    "pelvis_z_min_m": float(np.min(r["pelvis_z"])),
                    "tilt_median_deg": float(np.median(r["tilt"][:upto])) if upto else None,
                    "tilt_max_deg": float(np.max(r["tilt"])),
                    "v1_rule_fires": bool(len(v1f)),
                    "v1_rule_first_s": None if not len(v1f) else round(int(v1f[0]) / c0["fps"], 2),
                }
            )
    summary = {
        "controller_profile": ctl.profile_record(prof),
        "sources_n": len(sources),
        "gate_min_standing": c["gate"]["min_standing"],
        "methods": {},
    }
    for method in METHODS:
        mr = [r for r in rows if r["method"] == method]
        g = gate_count([r["fell"] for r in mr], c["gate"]["min_standing"])
        summary["methods"][method] = {
            **g,
            "fall_s": [r["fall_s"] for r in mr if r["fell"]],
            "palm_err_median_m_before_fall": float(
                np.nanmedian([r["palm_err_median_m_before_fall"] for r in mr])
            ),
            "pelvis_z_median_m": _med(mr, "pelvis_z_median_m"),
            "tilt_max_deg_median": float(np.median([r["tilt_max_deg"] for r in mr])),
            "v1_rule_fires": sum(r["v1_rule_fires"] for r in mr),
        }
    summary["any_method_passes"] = any(v["pass"] for v in summary["methods"].values())
    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{c['run_label']}-{uuid4().hex[:8]}"
    out = Path(output_root) / c["analysis_id"] / run_id
    out.mkdir(parents=True, exist_ok=False)
    with (out / "per_source.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tests = [
        (
            "same sources as stage 0 (stage-0 config by SHA-256), reference split only",
            len(sources) == c0["sources"]["n"],
            f"{len(sources)} sources",
        ),
        ("all episode files match SHA256SUMS", n_files == len(sources), f"{n_files} files"),
        (
            "scene, robot model and both policies match their SHA-256",
            True,
            c["scene"]["sha256"][:12],
        ),
        (
            "every source replayed by both methods with finite values",
            finite and len(rows) == 2 * len(sources),
            f"{len(rows)} replays",
        ),
    ]
    limitations = list(c["limitations"])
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
                "source": c["scene"]["source"],
                "version": c["scene"]["version"],
                "sha256": c["scene"]["sha256"],
            },
            {
                "source": c0["model"]["source"],
                "version": c0["model"]["version"],
                "sha256": c0["model"]["sha256"],
            },
            {
                "source": "GR00T-WholeBodyControl Balance ONNX",
                "version": "1e1ec4f",
                "sha256": c["balance_policy_sha256"]["Balance"],
            },
            {
                "source": c["stage0_config"]["path"],
                "version": "stage-0 config",
                "sha256": c["stage0_config"]["sha256"],
            },
            {
                "source": "controller profile {name}: ang_vel_scale {ang_vel_scale}, cmd_scale "
                "{cmd_scale}, knee_kp {knee_kp}; {source}".format(**ctl.profile_record(prof)),
                "version": prof,
                "sha256": prof_src["sha256"] if prof_src else sha256(Path(ctl.__file__)),
            },
        ],
        "config": {"path": str(config_path), "sha256": sha256(config_path)},
        "command": [sys.executable, "-m", "g1_failure.simfail.replay_stage0b", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": sha256(lockfile)},
        },
        "results": {
            "status": "PASS" if all(ok for _, ok, _ in tests) else "FAIL",
            "summary": f"controller profile {prof}; stage-0b fall gate (unmodified replay stays up): "
            + ", ".join(
                f"{k} {v['standing']}/{v['n']} standing ({'pass' if v['pass'] else 'fail'})"
                for k, v in summary["methods"].items()
            ),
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


def _med(rows, key):
    v = [r[key] for r in rows if r[key] is not None]
    return float(np.median(v)) if v else None


def main(argv):
    def arg(flag, default):
        return argv[argv.index(flag) + 1] if flag in argv else default

    out = run(
        arg("--config", "configs/real_action_replay_stage0b.json"),
        arg("--output-root", "outputs"),
        argv,
        arg("--lockfile", "uv.lock"),
    )
    print(out)
    print((out / "summary.json").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
