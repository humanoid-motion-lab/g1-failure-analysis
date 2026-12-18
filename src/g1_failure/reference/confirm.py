"""Confirmation run: frozen thresholds applied to the confirm split, references from the 72.

Nothing here is tuned. The stop rule is per part: if any part flags at least
`confirm_stop_count` of the confirm episodes, the run is marked as stopped (FAIL).
"""

import json
import platform
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from scipy.stats import beta

from g1_failure.phase import departure as dp
from g1_failure.phase import envelope as ev
from g1_failure.reference import calibrate as v1
from g1_failure.reference import calibrate_v2 as v2
from g1_failure.reference import data
from g1_failure.reference import split as sp
from g1_failure.tracking import deviation as dv
from g1_failure.validation import validate


def clopper_pearson(hits, n, level=0.95):
    alpha = 1 - level
    low = 0.0 if hits == 0 else float(beta.ppf(alpha / 2, hits, n - hits + 1))
    high = 1.0 if hits == n else float(beta.ppf(1 - alpha / 2, hits + 1, n - hits))
    return round(low, 4), round(high, 4)


def layout_for(config):
    joints = config["joints"]
    excluded = set(config["excluded_joints"])
    columns = [i for i, n in enumerate(joints) if n not in excluded]
    body = [joints[i] for i in columns]
    parts = {p: [body.index(n) for n in names] for p, names in config["parts"].items()}
    tracking_columns = [i for i in columns if joints[i] not in config["separated_joints"]]
    tracking_body = [joints[i] for i in tracking_columns]
    tracking_parts = {
        p: [tracking_body.index(n) for n in names if n in tracking_body]
        for p, names in config["parts"].items()
    }
    return columns, parts, tracking_columns, tracking_parts


def tracking_check(
    episodes, raw_bins, reference, confirm, tracking_columns, tracking_parts, usable, config, spec
):
    """L3 tracking: confirm episodes against the reference LOO normal range (descriptive)."""
    mode = config["tracking"]["stream_mode"]
    floor = config["tracking"]["mad_floor_rad"]
    values, bins = {}, {}
    for e in list(reference) + list(confirm):
        if e not in raw_bins:
            continue
        ep = episodes[e]
        values[e] = (ep.target - ep.position)[:, tracking_columns]
        bins[e] = np.where(ep.stream_mode == mode, raw_bins[e], -1)
    refs = [e for e in reference if e in values]
    pooled = {e: ev.pooled_bins(values[e], bins[e]) for e in values}
    loo = []
    for held in refs:
        stats = dv.reference_stats(pooled, [e for e in refs if e != held], spec["min_reference"])
        summary = dv.part_summary(
            dv.robust_z(values[held], bins[held], stats, usable, floor), tracking_parts
        )
        loo.append({"episode": held, **{p: s["p95"] for p, s in summary.items()}})
    loo = pd.DataFrame(loo)
    pct = config["tracking"]["normal_range_percentile"]
    normal = {
        p: float(np.nanpercentile(loo[p], pct)) if loo[p].notna().any() else float("nan")
        for p in tracking_parts
    }
    stats = dv.reference_stats(pooled, refs, spec["min_reference"])
    rows = []
    for e in confirm:
        if e not in values:
            continue
        summary = dv.part_summary(
            dv.robust_z(values[e], bins[e], stats, usable, floor), tracking_parts
        )
        for p, s in summary.items():
            rows.append(
                {
                    "episode": e,
                    "part": p,
                    "p95": s["p95"],
                    "normal_range_p95": normal[p],
                    "above_normal_range": bool(s["p95"] > normal[p]),
                }
            )
    return pd.DataFrame(rows), normal


def criterion_confirm(
    name, spec, episodes, reference, confirm, flagged_30, config, layout, out_dir
):
    columns, parts, tracking_columns, tracking_parts = layout
    fps = config["fps"]
    raw, corrected, raw_bins, eval_bins, rel, anchors = v2.prepare(episodes, spec, config, columns)
    refs = [e for e in reference if e in corrected]
    per_ref = {e: ev.pooled_bins(corrected[e], eval_bins[e]) for e in refs}
    full = ev.build(per_ref, refs, spec["quantiles"], spec["coverage_min"], spec["min_reference"])
    usable = ev.defined_prefix(full)
    stats = dv.reference_stats(per_ref, refs, spec["min_reference"])
    eval_start = v2._eval_start_s(spec)
    unjudgeable = spec.get("unjudgeable_after_start_s")
    rows = []
    for e in confirm:
        if e not in corrected:
            rows.append({"episode": e, "evaluable": False})
            continue
        z = dv.robust_z(
            corrected[e], eval_bins[e], stats, usable, config["tracking"]["mad_floor_rad"]
        )
        score = dp.part_rms(z, parts)
        row = {"episode": e, "evaluable": True}
        for j, part in enumerate(parts):
            flagged, start, first = dp.departure(score[:, j], spec["c"][part], spec["k_frames"])
            time = None if start is None else round(float(rel[e][start]) / fps, 3)
            in_unjudgeable = (
                flagged and unjudgeable is not None and time - eval_start <= unjudgeable
            )
            row[f"{part}_flagged"] = bool(flagged and not in_unjudgeable)
            row[f"{part}_unjudgeable"] = bool(in_unjudgeable)
            row[f"{part}_departure_s"] = time
            row[f"{part}_first_above_s"] = (
                None if first is None else round(float(rel[e][first]) / fps, 3)
            )
        rows.append(row)
    frame = pd.DataFrame(rows)
    stop = config["calibration"]["confirm_stop_count"]
    counts = []
    for subset_name, members in (
        ("n9", confirm),
        ("n8_without_flagged_30", [e for e in confirm if e not in flagged_30]),
    ):
        sub = frame[frame["episode"].isin(members) & frame["evaluable"]]
        n = len(sub)
        any_hits = int(sub[[f"{p}_flagged" for p in parts]].any(axis=1).sum()) if n else 0
        for part in parts:
            hits = int(sub[f"{part}_flagged"].sum()) if n else 0
            counts.append(
                {
                    "subset": subset_name,
                    "part": part,
                    "n": n,
                    "false_alarms": hits,
                    "rate": hits / n if n else None,
                    "ci95": clopper_pearson(hits, n) if n else None,
                    "loo_expected_rate": spec.get("loo_reference", {})
                    .get("part_false_alarm", {})
                    .get(part),
                    "stop_triggered": subset_name == "n9" and hits >= stop,
                }
            )
        counts.append(
            {
                "subset": subset_name,
                "part": "ANY",
                "n": n,
                "false_alarms": any_hits,
                "rate": any_hits / n if n else None,
                "ci95": clopper_pearson(any_hits, n) if n else None,
                "loo_expected_rate": spec.get("loo_reference", {}).get("any_part_false_alarm"),
                "stop_triggered": False,
            }
        )
    counts = pd.DataFrame(counts)
    tracking, normal = tracking_check(
        episodes,
        raw_bins,
        reference,
        confirm,
        tracking_columns,
        tracking_parts,
        usable,
        config,
        spec,
    )
    out_dir.mkdir(parents=True)
    frame.to_csv(out_dir / "confirm_departures.csv", index=False)
    counts.to_csv(out_dir / "confirm_counts.csv", index=False)
    tracking.to_csv(out_dir / "tracking_confirm.csv", index=False)
    pd.DataFrame(anchors).to_csv(out_dir / "anchors.csv", index=False)
    stopped = counts[counts["stop_triggered"]]["part"].tolist()
    return {
        "criterion": name,
        "c": spec["c"],
        "eval_start_s": eval_start,
        "unjudgeable_after_start_s": unjudgeable,
        "stop_count": stop,
        "stopped_parts": stopped,
        "counts": counts.to_dict(orient="records"),
        "tracking_normal_range_p95": normal,
        "tracking_above_range": tracking[tracking["above_normal_range"]][
            ["episode", "part"]
        ].to_dict(orient="records")
        if len(tracking)
        else [],
        "anchors_missing": [
            a["episode"] for a in anchors if a["anchor_frame"] is None and a["episode"] in confirm
        ],
        "not_evaluable": frame.loc[~frame["evaluable"], "episode"].tolist(),
    }


def run(config_path, output_root, command, lockfile):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("envelope-config", config)
    if config["stage"] != "confirmation":
        raise ValueError("confirm runs confirmation configs only")
    for name, spec in config["criteria"].items():
        if not isinstance(spec.get("c"), dict) or any(v is None for v in spec["c"].values()):
            raise ValueError(f"criterion {name} has no frozen c for every part")
    split_path = Path(config["split_path"])
    split = sp.load_split(split_path)
    reference = sp.require_allowed(split["reference"], split, ["reference"])
    confirm = sp.require_allowed(split["confirm"], split, ["confirm"])
    flagged_30 = set(sp.flagged(split, "grasp_contact_unverified"))
    layout = layout_for(config)
    paths = {k: v1.expand(v["path"]) for k, v in config["inputs"].items()}
    meta = data.read_meta(paths["episodes_jsonl"])
    episodes = data.load_episodes(
        paths["a02_parquet"],
        paths["frame_channels"],
        meta,
        reference + confirm,
        config["joints"],
        config["fps"],
    )
    episodes_read = sorted(episodes)

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{config['run_label']}-{uuid4().hex[:8]}"
    out = Path(output_root) / config["analysis_id"] / run_id
    out.mkdir(parents=True)
    results = {
        name: criterion_confirm(
            name,
            spec,
            episodes,
            reference,
            confirm,
            flagged_30,
            config,
            layout,
            out / f"criterion_{name}",
        )
        for name, spec in config["criteria"].items()
    }
    (out / "confirmation_summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8"
    )
    (out / "episodes_read.json").write_text(json.dumps(episodes_read) + "\n", encoding="utf-8")
    shutil.copyfile(config_path, out / "config.json")
    shutil.copyfile(split_path, out / "reference_split.json")

    leaked = []
    for path in out.rglob("*.csv"):
        if path.name in v1.ALIGNMENT_FILES:
            continue
        header = path.read_text(encoding="utf-8").splitlines()[0].lower()
        leaked += [f"{path.relative_to(out)}:{t}" for t in v1.HAND_TERMS if t in header]
    low, high = split["forbidden_range"]
    tests = [
        (
            "loaded-episodes-within-split",
            episodes_read == sorted(reference + confirm)
            and not any(low <= e <= high for e in episodes_read),
            f"read {len(episodes_read)} episodes (reference {len(reference)} + confirm {confirm})",
        ),
        (
            "no-hand-signal-in-comparison-outputs",
            not leaked,
            ", ".join(leaked) or "only anchors.csv",
        ),
    ]
    for name, r in results.items():
        tests.append(
            (
                f"criterion-{name}-stop-rule",
                not r["stopped_parts"],
                f"parts with >= {r['stop_count']}/9 false alarms: {r['stopped_parts'] or 'none'}",
            )
        )
        tests.append(
            (
                f"criterion-{name}-evaluable",
                not r["anchors_missing"] and not r["not_evaluable"],
                f"missing anchors {r['anchors_missing']}, not evaluable {r['not_evaluable']}",
            )
        )
    status = "PASS" if all(ok for _, ok, _ in tests) else "FAIL"
    inputs = [
        {
            "source": config["inputs"][k]["path"],
            "version": config["inputs"][k]["version"],
            "sha256": v1.sha256(paths[k]),
        }
        for k in ("a02_parquet", "frame_channels", "episodes_jsonl")
    ]
    inputs.append(
        {"source": str(split_path), "version": split["version"], "sha256": v1.sha256(split_path)}
    )
    limitations = [
        "Normal-reference departure thresholds were calibrated four times (v1 FAIL, v2, v3, v4)"
        " on the 72 reference episodes; the 9 confirm episodes were never used for calibration.",
        "Confirm episodes are a systematic every-10th sample reviewed on video; episode 30 lacks"
        " a visible grasp contact, so an n=8 sensitivity is reported.",
        "False-alarm counts on 9 episodes have wide intervals (Clopper-Pearson 95% CI reported).",
        "Hand-close edges are alignment anchors only and are not comparison features.",
    ]
    if v1.git("status", "--porcelain"):
        limitations.append(
            "Working tree had uncommitted changes; git_commit_sha is the base commit."
        )
    record = {
        "schema_version": "0.1.0",
        "analysis_id": config["analysis_id"],
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": v1.git("rev-parse", "--verify", "HEAD"),
        "data_category": config["data_category"],
        "inputs": inputs,
        "config": {"path": str(config_path), "sha256": v1.sha256(config_path)},
        "command": [sys.executable, "-m", "g1_failure", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": v1.sha256(lockfile)},
        },
        "results": {
            "status": status,
            "summary": "; ".join(
                f"{n}: stopped {r['stopped_parts'] or 'none'}" for n, r in results.items()
            ),
        },
        "generated_files": [
            {"path": str(p.relative_to(out)), "sha256": v1.sha256(p)}
            for p in sorted(out.rglob("*"))
            if p.is_file()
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
