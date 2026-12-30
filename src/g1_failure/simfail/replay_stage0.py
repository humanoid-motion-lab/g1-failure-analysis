# ruff: noqa: E501
"""Real action.wbc replay, stage 0: replay-fidelity gate (no modification, no object).

Usage: python -m g1_failure.simfail.replay_stage0 --config configs/real_action_replay_stage0.json
       [--output-root outputs] [--lockfile uv.lock]

Ten reference-split normal episodes are replayed over the publisher pick phase on the MuJoCo
G1 (menagerie g1_with_hands, pelvis fixed, no floor) by three methods: target replay of
action.wbc, state replay of observation.state, and end-point retarget of the left palm. Joints
are matched by name: the dataset hand order (index, middle, thumb) differs from the model's
(thumb, middle, index). The gate is the left palm position error only (pelvis frame); left-arm
joint RMSE, the palm error at the hand-close frame and the left finger command-minus-measured
residual are recorded descriptively. Simulated replay of normal demonstrations.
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

from g1_failure.phase import align as al
from g1_failure.reference.split import flagged, load_split, require_allowed
from g1_failure.simfail import controller as ctl
from g1_failure.simfail.generate import git, sha256
from g1_failure.validation import validate

METHODS = ("target_replay", "state_replay", "endpoint_retarget")
COLUMNS = ("observation.state", "action.wbc", "teleop.left_hand_joints")


# ---- pure helpers (tested on synthetic input) -------------------------------------------------
def select_sources(reference, split_flags, exclude, n, seed):
    """Seeded sample of n reference episodes without any excluded flag, sorted."""
    bad = {int(e) for e, fl in split_flags.items() if set(fl) & set(exclude)}
    pool = sorted(int(e) for e in reference if int(e) not in bad)
    if len(pool) < n:
        raise ValueError(f"only {len(pool)} eligible episodes for n={n}")
    rng = np.random.default_rng(seed)
    return sorted(int(e) for e in rng.choice(pool, size=n, replace=False))


def name_index(data_names, model_names):
    """For each model joint name, its column in the dataset vectors (names must match as sets)."""
    if sorted(data_names) != sorted(model_names):
        raise ValueError("dataset and model joint names differ")
    pos = {n: i for i, n in enumerate(data_names)}
    return np.array([pos[n] for n in model_names])


def gate_verdict(episode_medians, max_m):
    med = float(np.median(episode_medians))
    return {"median_of_episode_medians_m": med, "pass": bool(med <= max_m)}


def rmse(a, b, axis=0):
    return np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2, axis=axis))


def close_frame(hand_joints, b0, b1, debounce):
    """Rising edge of the longest debounced left-hand closure whose edge lies in [b0, b1)."""
    closed = al.debounce(np.abs(np.asarray(hand_joints)).sum(axis=1) > 0, debounce)
    span, _ = al.select_closure(al.closures(closed), np.arange(len(closed)), b0, b1, "longest")
    return None if span is None else span[0]


# ---- simulation ------------------------------------------------------------------------------
class FixedPelvisG1:
    """G1 with the free joint removed (pelvis welded to the world) and torque PD on every joint."""

    def __init__(self, xml, palm, gravity_comp, profile=ctl.DEFAULT_PROFILE, extra_edit=None):
        import mujoco

        self.mj = mujoco

        def edit(spec):
            spec.delete(spec.joint("floating_base_joint"))
            for key in list(spec.keys):  # keyframes carry the 7 free-joint qpos values
                spec.delete(key)
            spec.body(palm["body"]).add_site(name="palm_point", pos=palm["pos"], size=[0.01] * 3)
            if extra_edit is not None:  # stage 1 adds the handle and pedestal
                extra_edit(spec)

        self.m = m = ctl.build_model(xml, edit)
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
        self.larm = np.array([self.names.index(n) for n in ctl.arm("left")])
        self.hand_bodies = {m.body("left_wrist_yaw_link").id} | {
            m.body(f"left_hand_{f}_link").id for f in ctl.FINGERS
        }

    def reset(self, q):
        self.mj.mj_resetData(self.m, self.d)
        self.d.qpos[self.qadr] = q
        self.mj.mj_forward(self.m, self.d)

    def step(self, target):
        d = self.d
        for _ in range(ctl.DECIMATION):
            u = self.kp * (target - d.qpos[self.qadr]) - self.kd * d.qvel[self.vadr]
            u[self.comp] += d.qfrc_bias[self.vadr[self.comp]]
            d.ctrl[self.act] = u
            self.mj.mj_step(self.m, d)

    def q(self):
        return self.d.qpos[self.qadr].copy()

    def palm(self, q=None):
        if q is None:
            return self.d.site_xpos[self.site].copy()
        self.kin.qpos[self.qadr] = q
        self.mj.mj_kinematics(self.m, self.kin)
        return self.kin.site_xpos[self.site].copy()

    def ik_left_arm(self, q_context, target, warm, ik):
        """Position-only damped least squares over the 7 left-arm joints (kinematic copy)."""
        mj, m, k = self.mj, self.m, self.kin
        k.qpos[self.qadr] = q_context
        qa, va = self.qadr[self.larm], self.vadr[self.larm]
        k.qpos[qa] = warm
        lo, hi = m.jnt_range[[m.dof_jntid[v] for v in va]].T
        for _ in range(ik["iters"]):
            mj.mj_kinematics(m, k)
            mj.mj_comPos(m, k)
            jp = np.zeros((3, m.nv))
            mj.mj_jacSite(m, k, jp, None, self.site)
            jac = jp[:, va]
            e = target - k.site_xpos[self.site]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + ik["damping"] * np.eye(3), e)
            k.qpos[qa] = np.clip(
                k.qpos[qa] + np.clip(dq, -ik["step_clip_rad"], ik["step_clip_rad"]), lo, hi
            )
        return k.qpos[qa].copy()

    def hand_self_contact(self):
        m, d = self.m, self.d
        for i in range(d.ncon):
            b1, b2 = m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]
            if (b1 in self.hand_bodies) != (b2 in self.hand_bodies):
                return True
        return False


def replay(sim, method, state, action, b0, b1, c):
    """Replay frames b0..b1-1. Returns arrays aligned to the compared real frames k+lag."""
    lag = c["lag_frames"]
    n_settle = int(round(c["settle_s"] * c["fps"]))
    sim.reset(state[b0])
    for _ in range(n_settle):
        sim.step(state[b0])
    lf = np.array([sim.names.index(n) for n in ctl.hand("left")])
    out = {"q": [], "palm": [], "target": [], "contact": []}
    warm = state[b0][sim.larm]
    for k in range(b0, b1 - lag):
        if method == "target_replay":
            tgt = action[k].copy()
        elif method == "state_replay":
            tgt = state[k + lag].copy()
        else:
            tgt = state[k + lag].copy()
            tgt[lf] = action[k][lf]
            warm = sim.ik_left_arm(state[k + lag], sim.palm(state[k + lag]), warm, c["ik"])
            tgt[sim.larm] = warm
        sim.step(tgt)
        out["q"].append(sim.q())
        out["palm"].append(sim.palm())
        out["target"].append(tgt)
        out["contact"].append(sim.hand_self_contact())
    return {k: np.array(v) for k, v in out.items()}


# ---- run -------------------------------------------------------------------------------------
def run(config_path, output_root, command, lockfile):
    c = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("real-action-replay-stage0-config", c)
    if sha256(c["split"]["path"]) != c["split"]["sha256"]:
        raise ValueError("reference split SHA-256 differs from the config")
    if sha256(c["model"]["path"]) != c["model"]["sha256"]:
        raise ValueError("model SHA-256 differs from the config")
    split = load_split(c["split"]["path"])
    sources = select_sources(
        split[c["sources"]["role"]],
        split["flags"],
        c["sources"]["exclude_flags"],
        c["sources"]["n"],
        c["sources"]["seed"],
    )
    sources = require_allowed(sources, split, [c["sources"]["role"]])
    n_selected = len(sources)
    check = c.get("check", {})
    if "subset_n" in check:  # first n of the stage-0 selection order, so source numbers match
        sources = sources[: check["subset_n"]]
    methods = tuple(check.get("methods", METHODS))
    prof = c.get("controller_profile", {}).get("name", ctl.DEFAULT_PROFILE)
    prof_src = c.get("controller_profile", {}).get("source_yaml")
    if prof_src is not None:
        if sha256(prof_src["path"]) != prof_src["sha256"]:
            raise ValueError("controller profile yaml SHA-256 differs")
        ctl.check_profile_yaml(
            prof, Path(prof_src["path"]).expanduser().read_text(encoding="utf-8")
        )
    root = Path(c["dataset"]["root"]).expanduser()
    sums = {}
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, rel = line.split(None, 1)
            sums[rel.strip()] = h
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    names_state = info["features"]["observation.state"]["names"]
    names_action = info["features"]["action.wbc"]["names"]
    meta = {
        m["episode_index"]: m
        for m in map(json.loads, (root / "meta" / "episodes.jsonl").read_text().splitlines())
    }
    sim = FixedPelvisG1(
        c["model"]["path"], c["palm_point"], c["controller"]["gravity_compensation"], profile=prof
    )
    idx = name_index(names_state, sim.names)
    if names_action != names_state:
        raise ValueError("action.wbc and observation.state joint orders differ")
    import pyarrow.parquet as pq

    larm_data = c["left_arm_joints"]
    if [names_state[i] for i in larm_data] != ctl.arm("left"):
        raise ValueError("left_arm_joints do not name the left arm")
    fing_names = [names_state[i] for i in c["left_finger_joints"]]
    fing = np.array([sim.names.index(n) for n in fing_names])
    rows, series_ok, n_files = [], True, 0
    for e in sources:
        rel = f"data/chunk-000/episode_{e:06d}.parquet"
        path = root / rel
        if hashlib.sha256(path.read_bytes()).hexdigest() != sums[rel]:
            raise ValueError(f"{rel} SHA-256 differs from SHA256SUMS")
        n_files += 1
        t = pq.read_table(path, columns=list(COLUMNS)).to_pydict()
        state = np.stack(t["observation.state"]).astype(float)[:, idx]
        action = np.stack(t["action.wbc"]).astype(float)[:, idx]
        bi = c["window"]["boundary_index"]
        b = np.rint(np.asarray(meta[e]["phase_boundaries_s"]) * c["fps"]).astype(int)
        b0, b1 = int(b[bi[0]]), int(b[bi[1]])
        cf = close_frame(t["teleop.left_hand_joints"], b0, b1, c["debounce_frames"])
        lag = c["lag_frames"]
        real = state[b0 + lag : b1]
        real_palm = np.array([sim.palm(q) for q in real])
        real_res = np.linalg.norm(
            action[b0 + lag : b1][:, fing] - state[b0 + lag : b1][:, fing], axis=1
        )
        frames = np.arange(b0 + lag, b1)
        closed = np.zeros(len(frames), dtype=bool)
        if cf is not None:
            hj = al.debounce(
                np.abs(np.asarray(t["teleop.left_hand_joints"])).sum(axis=1) > 0,
                c["debounce_frames"],
            )
            closed = hj[frames]
        for method in methods:
            r = replay(sim, method, state, action, b0, b1, c)
            err = np.linalg.norm(r["palm"] - real_palm, axis=1)
            series_ok &= bool(np.isfinite(err).all() and np.isfinite(r["q"]).all())
            jr = rmse(r["q"][:, sim.larm], real[:, sim.larm])
            sim_res = np.linalg.norm(r["target"][:, fing] - r["q"][:, fing], axis=1)
            ci = None if cf is None or not (b0 + lag <= cf < b1) else cf - (b0 + lag)
            rows.append(
                {
                    "source": sources.index(e) + 1,
                    "method": method,
                    "n_frames": len(err),
                    "palm_err_median_m": float(np.median(err)),
                    "palm_err_p90_m": float(np.percentile(err, 90)),
                    "palm_err_at_close_m": None if ci is None else float(err[ci]),
                    "larm_rmse_rad": float(np.sqrt(np.mean(jr**2))),
                    **{
                        f"rmse_{n.removeprefix('left_').removesuffix('_joint')}": float(v)
                        for n, v in zip(ctl.arm("left"), jr, strict=True)
                    },
                    "finger_res_closed_sim": float(np.median(sim_res[closed]))
                    if closed.any()
                    else None,
                    "finger_res_open_sim": float(np.median(sim_res[~closed]))
                    if (~closed).any()
                    else None,
                    "finger_res_closed_real": float(np.median(real_res[closed]))
                    if closed.any()
                    else None,
                    "finger_res_open_real": float(np.median(real_res[~closed]))
                    if (~closed).any()
                    else None,
                    "hand_self_contact_share": float(np.mean(r["contact"])),
                }
            )
    summary = {
        "controller_profile": ctl.profile_record(prof),
        "sources_n": len(sources),
        "gate_max_m": c["gate"]["max_m"],
        "methods": {},
    }
    for method in methods:
        mr = [r for r in rows if r["method"] == method]
        g = gate_verdict([r["palm_err_median_m"] for r in mr], c["gate"]["max_m"])
        close = [r["palm_err_at_close_m"] for r in mr if r["palm_err_at_close_m"] is not None]
        summary["methods"][method] = {
            **g,
            "episode_median_range_m": [
                min(r["palm_err_median_m"] for r in mr),
                max(r["palm_err_median_m"] for r in mr),
            ],
            "palm_err_at_close_median_m": float(np.median(close)) if close else None,
            "larm_rmse_median_rad": float(np.median([r["larm_rmse_rad"] for r in mr])),
            "larm_rmse_per_joint_median_rad": {
                k.removeprefix("rmse_"): float(np.median([r[k] for r in mr]))
                for k in mr[0]
                if k.startswith("rmse_")
            },
            "finger_res_closed_sim_median": _med(mr, "finger_res_closed_sim"),
            "finger_res_closed_real_median": _med(mr, "finger_res_closed_real"),
            "finger_res_open_sim_median": _med(mr, "finger_res_open_sim"),
            "finger_res_open_real_median": _med(mr, "finger_res_open_real"),
            "hand_self_contact_share_median": float(
                np.median([r["hand_self_contact_share"] for r in mr])
            ),
        }
    summary["any_method_passes"] = any(v["pass"] for v in summary["methods"].values())
    m = sim.m
    summary["finger_model"] = {
        "left_finger_joints_in_model": ctl.hand("left"),
        "left_finger_collision_geoms": sum(
            1
            for g in range(m.ngeom)
            if m.geom_bodyid[g] in sim.hand_bodies - {m.body("left_wrist_yaw_link").id}
            and m.geom_contype[g] != 0
        ),
    }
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
            "sources are reference-split episodes, none forbidden or flagged",
            not (
                set(sources)
                & set().union(*(flagged(split, f) for f in c["sources"]["exclude_flags"]))
            )
            and n_selected == c["sources"]["n"]
            and len(sources) == check.get("subset_n", n_selected),
            f"{len(sources)} sources",
        ),
        ("all episode files match SHA256SUMS", n_files == len(sources), f"{n_files} files"),
        ("model and split SHA-256 match the config", True, c["model"]["sha256"][:12]),
        (
            "dataset and model joint names match as sets (mapped by name)",
            True,
            f"{len(idx)} joints",
        ),
        (
            "every source replayed by every method with finite values",
            series_ok and len(rows) == len(sources) * len(methods),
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
                "source": c["dataset"]["id"],
                "version": c["dataset"]["revision"],
                "sha256": sha256(root / "SHA256SUMS"),
            },
            {
                "source": c["split"]["path"],
                "version": split["version"],
                "sha256": c["split"]["sha256"],
            },
            {
                "source": c["model"]["source"],
                "version": c["model"]["version"],
                "sha256": c["model"]["sha256"],
            },
            {
                "source": "controller profile {name}: ang_vel_scale {ang_vel_scale}, cmd_scale "
                "{cmd_scale}, knee_kp {knee_kp}; {source}".format(**ctl.profile_record(prof)),
                "version": prof,
                "sha256": prof_src["sha256"] if prof_src else sha256(Path(ctl.__file__)),
            },
        ],
        "config": {"path": str(config_path), "sha256": sha256(config_path)},
        "command": [sys.executable, "-m", "g1_failure.simfail.replay_stage0", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": sha256(lockfile)},
        },
        "results": {
            "status": "PASS" if all(ok for _, ok, _ in tests) else "FAIL",
            "summary": f"controller profile {prof}; stage-0 replay fidelity gate: "
            + ", ".join(
                f"{k} {v['median_of_episode_medians_m'] * 100:.1f} cm ({'pass' if v['pass'] else 'fail'})"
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

    cfg = arg("--config", "configs/real_action_replay_stage0.json")
    out = run(cfg, arg("--output-root", "outputs"), argv, arg("--lockfile", "uv.lock"))
    print(out)
    print((out / "summary.json").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
