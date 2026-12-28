"""Generate synthetic grasp runs with failure injection (SIM_FAILURE / SIM_SUCCESS, simulated).

Large per-run arrays go to the derived root outside the repository; the run folder under
outputs/A06/ keeps run.json, the run manifest and label counts."""

import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from multiprocessing import Pool
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.validation import validate

DEFAULT_DERIVED_ROOT = "~/.local/share/humanoid-motion-lab/derived/sim-failures"


def sha256(path):
    return hashlib.sha256(Path(path).expanduser().read_bytes()).hexdigest()


def draw(spec, rng):
    """Value spec: literal, list of specs, {"uniform": [lo, hi]}, {"choice": [...]},
    {"signed_uniform": [lo, hi]} or {"unit_vector_2d": true}."""
    if isinstance(spec, list):
        return [draw(x, rng) for x in spec]
    if not isinstance(spec, dict):
        return spec
    if "uniform" in spec:
        return float(rng.uniform(*spec["uniform"]))
    if "signed_uniform" in spec:
        return float(rng.choice([-1, 1]) * rng.uniform(*spec["signed_uniform"]))
    if "choice" in spec:
        v = spec["choice"][int(rng.integers(len(spec["choice"])))]
        return v
    if spec.get("unit_vector_2d"):
        a = rng.uniform(0, 2 * np.pi)
        return [float(np.cos(a)), float(np.sin(a))]
    raise ValueError(f"unknown value spec {spec}")


def sample(config, family, seed):
    rng = np.random.default_rng(seed)
    p = dict(config["task"])
    for k, v in config["jitter"].items():
        p[k] = draw(v, rng)
    for k, v in config["families"][family].items():
        p[k] = draw(v, rng)
    p["seed"] = seed
    return p


def _one(job):
    scene, policy_dir, out, run_id, family, params = job
    from g1_failure.simfail import labels, scenario

    try:
        arr = scenario.BoxSqueeze(scene, policy_dir, params).run()
    except Exception as e:  # recorded in the manifest, never hidden
        return {"run_id": run_id, "family": family, "params": params, "error": repr(e)}
    primary, events = labels.label(
        {
            "phase": arr["phase"],
            "box_z": arr["box_pos"][:, 2],
            "f_L": arr["f_L"],
            "f_R": arr["f_R"],
            "pelvis_z": arr["pelvis"][:, 2],
            "tilt": arr["tilt"],
            "box_tilt": arr["box_tilt"],
        },
        scenario.box_rest_z(params),
        params["lift"],
    )
    path = Path(out) / "runs" / f"{run_id}.npz"
    np.savez_compressed(path, **arr)
    return {
        "run_id": run_id,
        "family": family,
        "params": params,
        "label": primary,
        "events": events,
        "n_steps": int(len(arr["phase"])),
        "file": f"runs/{run_id}.npz",
        "sha256": sha256(path),
        "data_category": "SIM_SUCCESS" if primary == "SUCCESS" else "SIM_FAILURE",
        "provenance": "simulated",
    }


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def run(config_path, output_root, derived_root, command, lockfile, workers):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("sim-failure-config", config)
    models = config["models"]
    for key in ("scene", "robot_xml", "balance_policy", "walk_policy"):
        got = sha256(models[key]["path"])
        if got != models[key]["sha256"]:
            raise ValueError(f"{key} SHA-256 mismatch: {got}")
    policy_dir = Path(models["balance_policy"]["path"]).expanduser().parent
    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{config['run_label']}-{uuid4().hex[:8]}"
    out = Path(output_root) / config["analysis_id"] / run_id
    data = Path(derived_root).expanduser() / run_id
    (data / "runs").mkdir(parents=True, exist_ok=False)
    out.mkdir(parents=True, exist_ok=False)
    families = list(config["families"])
    jobs = [
        (
            models["scene"]["path"],
            str(policy_dir),
            str(data),
            f"{fam}-{i:03d}",
            fam,
            sample(config, fam, config["seed_stride"] * j + i),
        )
        for j, fam in enumerate(families)
        for i in range(config["runs_per_family"])
    ]
    rows = []
    with Pool(workers) as pool:
        for r in pool.imap_unordered(_one, jobs):
            rows.append(r)
    rows.sort(key=lambda r: r["run_id"])
    manifest = data / "manifest.jsonl"
    manifest.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    (out / "manifest.jsonl").write_bytes(manifest.read_bytes())
    errors = [r for r in rows if "error" in r]
    counts = {
        f: dict(Counter(r.get("label", "ERROR") for r in rows if r["family"] == f))
        for f in families
    }
    totals = dict(Counter(r.get("label", "ERROR") for r in rows))
    (out / "label_counts.json").write_text(
        json.dumps({"by_family": counts, "total": totals}, indent=2) + "\n", encoding="utf-8"
    )
    tests = [
        ("all runs finished without error", not errors, f"{len(errors)} errors of {len(rows)}"),
        (
            "nominal family mostly succeeds",
            counts.get("nominal", {}).get("SUCCESS", 0) >= 0.8 * config["runs_per_family"],
            json.dumps(counts.get("nominal", {})),
        ),
    ]
    limitations = list(config["limitations"])
    if git("status", "--porcelain"):
        limitations.append(
            "Working tree had uncommitted changes; git_commit_sha is the base commit."
        )
    record = {
        "schema_version": "0.1.0",
        "analysis_id": config["analysis_id"],
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": git("rev-parse", "--verify", "HEAD"),
        "data_category": "SIM_FAILURE",
        "inputs": [
            {
                "source": models[k]["source"],
                "version": models[k]["version"],
                "sha256": models[k]["sha256"],
            }
            for k in ("scene", "robot_xml", "balance_policy", "walk_policy")
        ],
        "config": {"path": str(config_path), "sha256": sha256(config_path)},
        "command": [sys.executable, "-m", "g1_failure", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": sha256(lockfile)},
        },
        "results": {
            "status": "PASS" if all(ok for _, ok, _ in tests) else "FAIL",
            "summary": (
                f"{len(rows)} synthetic runs "
                f"({len(families)} families x {config['runs_per_family']}); "
                f"labels {json.dumps(totals, sort_keys=True)}; arrays in derived root {run_id}"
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
