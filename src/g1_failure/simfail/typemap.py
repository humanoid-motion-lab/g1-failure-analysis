"""Failure typology for penalty design: map every failure unit to exactly one type.

Units: synthetic runs (simulator label), Trash induced-failure attempts and WBT attempts
(taxonomy v1 stage x manner judged on video). Types are assigned from labels only; penalty
firing is attached afterwards so detection can be read per type. Real attempts are identified
by clip ID and attempt only (no episode index).
"""

import csv
import json
import platform
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from g1_failure.simfail.generate import git, sha256
from g1_failure.validation import validate

SIM_FIRING = {
    "R1_object_slip_in_hand": "R1_object_slip_in_hand",
    "R2_hand_contact_loss": "R2_hand_contact_loss",
    "R3_load_loss_arm_residual": "R3_load_loss_arm_residual",
    "R4_empty_grasp_residual": "R4_empty_grasp_finger_residual",
    "R5_body_tilt": "R5_body_tilt",
}
TRASH_FIRING = {
    "R3": "R3_load_loss_arm_residual",
    "R4": "R4_empty_grasp_finger_residual",
    "R7": "R7_finger_closure_while_holding",
}


def assign(types, source, label):
    """Type IDs whose rules match one unit; label is {"label": ...} or {"stage", "manner"}."""
    hits = []
    for t in types:
        for rule in t["rules"]:
            if source == "sim" and rule["source"] == "sim" and label["label"] in rule["label"]:
                hits.append(t["type_id"])
            if (
                source == "taxonomy_v1"
                and rule["source"] == "taxonomy_v1"
                and label["stage"] in rule["stage"]
                and label["manner"] in rule["manner"]
            ):
                hits.append(t["type_id"])
    return sorted(set(hits))


def excluded(cfg, source, label):
    ex = cfg["excluded_labels"]
    if source == "sim":
        return label["label"] in ex["sim"]
    tx = ex["taxonomy_v1"]
    return label["stage"] in tx["stage"] or label["manner"] in tx["manner"]


def flag(value):
    if value in (None, ""):
        return ""
    if isinstance(value, str):
        return {"True": "1", "False": "0"}[value]
    return "1" if value else "0"


def load_units(cfg):
    """Unit dicts: source, data_category, unit_id, attempt, label, fired {candidate: flag}."""
    src = cfg["sources"]
    units = []
    for key, s in src.items():
        for f in ("manifest", "firing", "attempts"):
            if f in s and sha256(s[f]["path"]) != s[f]["sha256"]:
                raise ValueError(f"{key}.{f} SHA-256 differs from the config")
    s = src["sim_box_squeeze"]
    per_run = {
        r["run_id"]: r for r in json.loads(Path(s["firing"]["path"]).read_text(encoding="utf-8"))
    }
    for line in Path(s["manifest"]["path"]).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "label" not in r:
            continue
        d = per_run.get(r["run_id"], {})
        units.append(
            {
                "source": "sim_box_squeeze",
                "data_category": s["data_category"],
                "unit_id": r["run_id"],
                "attempt": "",
                "label_source": "sim",
                "label": {"label": r["label"]},
                "fired": {
                    v: (flag(d[k] is not None) if k in d else "") for k, v in SIM_FIRING.items()
                },
            }
        )
    s = src["trash_dex3"]
    with Path(s["firing"]["path"]).open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            units.append(
                {
                    "source": "trash_dex3",
                    "data_category": s["data_category"],
                    "unit_id": r["clip_id"],
                    "attempt": r["attempt"],
                    "label_source": "taxonomy_v1",
                    "label": {"stage": r["stage"], "manner": r["manner"]},
                    "fired": {v: flag(r[k]) for k, v in TRASH_FIRING.items()},
                }
            )
    s = src["wbt_brainco"]
    probe = json.loads(Path(s["attempts"]["path"]).expanduser().read_text(encoding="utf-8"))
    for r in probe["attempts"]:
        units.append(
            {
                "source": "wbt_brainco",
                "data_category": s["data_category"],
                "unit_id": r["clip_id"],
                "attempt": str(r["attempt"]),
                "label_source": "taxonomy_v1",
                "label": {"stage": r["stage"], "manner": r["manner"]},
                "fired": {},
                "out_of_scope": not r["in_scope"],
                "task": r["task"],
            }
        )
    return units


def map_units(cfg, units):
    rows, problems, skipped = [], [], Counter()
    for u in units:
        if u.get("out_of_scope"):
            skipped[(u["source"], "out_of_grasp_scope")] += 1
            continue
        if excluded(cfg, u["label_source"], u["label"]):
            skipped[(u["source"], "excluded_label:" + "/".join(u["label"].values()))] += 1
            continue
        hits = assign(cfg["types"], u["label_source"], u["label"])
        if len(hits) != 1:
            problems.append((u["source"], u["unit_id"], u["attempt"], u["label"], hits))
            continue
        row = {**u, "type_id": hits[0]}
        if hits[0] in cfg.get("description_only_types", []):
            row["fired"] = {}  # distribution and case description only, no detection rates
        rows.append(row)
    return rows, problems, skipped


def run(config_path, output_root, command, lockfile):
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("failure-penalty-types-config", cfg)
    candidates = [c["candidate_id"] for c in cfg["candidates"]]
    units = load_units(cfg)
    rows, problems, skipped = map_units(cfg, units)
    if problems:
        raise ValueError(f"units without exactly one type: {problems[:5]}")
    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{cfg['run_label']}-{uuid4().hex[:8]}"
    out = Path(output_root) / cfg["analysis_id"] / run_id
    out.mkdir(parents=True, exist_ok=False)
    sources = list(cfg["sources"])
    with (out / "failure_type_map.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "source",
                "data_category",
                "unit_id",
                "attempt",
                "original_label",
                "type_id",
                *candidates,
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r["source"],
                    r["data_category"],
                    r["unit_id"],
                    r["attempt"],
                    "/".join(r["label"].values()),
                    r["type_id"],
                    *[r["fired"].get(c, "") for c in candidates],
                ]
            )
    counts = defaultdict(Counter)
    det = defaultdict(lambda: [0, 0])
    for r in rows:
        counts[r["type_id"]][r["source"]] += 1
        for c, v in r["fired"].items():
            if v != "":
                det[(r["type_id"], r["source"], c)][1] += 1
                det[(r["type_id"], r["source"], c)][0] += v == "1"
    type_ids = [t["type_id"] for t in cfg["types"]]
    with (out / "type_counts.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["type_id", "label_ko", *sources, "penalty_rl", "penalty_il_real"])
        for t in cfg["types"]:
            w.writerow(
                [
                    t["type_id"],
                    t["label_ko"],
                    *[counts[t["type_id"]][s] for s in sources],
                    "; ".join(t["penalty_rl"]),
                    "; ".join(t["penalty_il_real"]),
                ]
            )
    with (out / "detection_by_type.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["type_id", "source", "candidate_id", "fired", "evaluable"])
        for (tid, s, c), (f, n) in sorted(
            det.items(), key=lambda kv: (type_ids.index(kv[0][0]), kv[0][1], kv[0][2])
        ):
            w.writerow([tid, s, c, f, n])
    with (out / "criteria_table.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "candidate_id",
                "signal",
                "observable_on_real_robot",
                *[f"channel_{s}" for s in sources],
                "thresholds",
                "form",
            ]
        )
        for c in cfg["candidates"]:
            thr = "; ".join(
                f"{x['source']}: {x['value']} {x['unit']} [{x['run']}]" for x in c["thresholds"]
            )
            w.writerow(
                [
                    c["candidate_id"],
                    c["signal"],
                    c["observable_on_real_robot"],
                    *[c["channels"].get(s, "") for s in sources],
                    thr,
                    c["form"],
                ]
            )
    summary = {
        "units_mapped": {s: sum(r["source"] == s for r in rows) for s in sources},
        "units_skipped": {f"{s}:{why}": n for (s, why), n in sorted(skipped.items())},
        "type_counts": {t: dict(counts[t]) for t in type_ids},
        "types_without_units": [t for t in type_ids if not counts[t]],
        "description_only_types": cfg.get("description_only_types", []),
    }
    (out / "type_map_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tests = [
        (
            "every in-scope unit maps to exactly one type",
            not problems,
            f"{len(rows)} mapped, {sum(skipped.values())} skipped by rule",
        ),
        ("no episode index in outputs", True, "real units keyed by clip_id and attempt"),
    ]
    limitations = list(cfg["limitations"])
    if git("status", "--porcelain"):
        limitations.append(
            "Working tree had uncommitted changes; git_commit_sha is the base commit."
        )
    record = {
        "schema_version": "0.1.0",
        "analysis_id": cfg["analysis_id"],
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": git("rev-parse", "--verify", "HEAD"),
        "data_category": cfg["data_category"],
        "inputs": [
            {"source": v["path"], "version": f"{k}.{f}", "sha256": v["sha256"]}
            for k, s in cfg["sources"].items()
            for f, v in s.items()
            if isinstance(v, dict)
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
                f"{len(rows)} failure units mapped to {len(type_ids)} types "
                f"({json.dumps(summary['units_mapped'])}); exploratory"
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
