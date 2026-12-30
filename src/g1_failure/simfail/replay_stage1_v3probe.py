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
FLOOR_HALF = (1.0, 1.0, 0.01)


def release_step(n_settle, cf, b0, lag, shift=0):
    """Index (counted from the first settle step) of the step that sends the hand-close command:
    the replay loop sends target frame j = b0 + lag + i at loop step i, and the finger target of
    frame j is frame j + shift (C2 shift; 0 otherwise)."""
    return n_settle + max(0, cf - shift - lag - b0)


def floor_centre_z(handle_z):
    """Floor box centre so that its top is at the pedestal bottom."""
    return handle_z - s1.GraspSim.HANDLE_R - 2 * s1.GraspSim.PED_HALF_Z - FLOOR_HALF[2]


def _v3_edit(obj):
    base = s1._handle_edit(obj)

    def edit(spec):
        import mujoco

        base(spec)
        fl = spec.worldbody.add_body(name="stage1_floor", mocap=True, pos=[0, 0, -3])
        fl.add_geom(
            name="stage1_floor_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(FLOOR_HALF),
            contype=4,
            conaffinity=0,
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

    def place(self, pos):
        super().place(pos)
        self.hold = self.d.qpos[self.hq : self.hq + 7].copy()
        self.d.mocap_pos[self.floor] = [pos[0], pos[1], floor_centre_z(pos[2])]
        self.steps, self.pre_touch, self.pre_bodies = 0, 0, set()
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
        self.steps += 1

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
        src["handle"] = r["palm"][ci].copy()
        st = src["state"]
        src["open_f"] = st[src["b0"]][r4_joints]
        a, b = (int(round(s * fps)) for s in s1.R4_WINDOW_S)
        src["closed_f"] = np.median(st[src["cf"] + a : src["cf"] + b][:, r4_joints], axis=0)
        init, offset = s1.twin_noise(e, 0)
        res = probe_source(sim, src, init, offset, fps, lag, c0["settle_s"], c0["ik"], r4_joints)
        rows.append({"source": e, "twin_k": 0, **res})
    wall = time.perf_counter() - t0

    labels = {}
    for r in rows:
        labels[r["label"]] = labels.get(r["label"], 0) + 1
    summary = {
        "question": probe["question"],
        "labels": labels,
        "grasped": labels.get("GRASPED", 0),
        "n": len(rows),
        "headline": f"v3 probe: GRASPED {labels.get('GRASPED', 0)}/{len(rows)} twins ({labels})",
        "wall_seconds": round(wall, 1),
        "controller_profile": ctl.profile_record(prof),
    }
    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-real-action-replay-stage1-v3-probe-{uuid4().hex[:8]}"
    out = Path(output_root) / c["analysis_id"] / run_id
    out.mkdir(parents=True, exist_ok=False)
    with (out / "probe.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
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
            "handle did not move before release (kinematic hold)",
            all(r["handle_moved_before_release_m"] < 1e-9 for r in rows),
            str([r["handle_moved_before_release_m"] for r in rows]),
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
