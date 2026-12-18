"""T1-1 calibration v2: baseline-corrected part-score departure rule.

v1 outputs are preserved per criterion under `preserved/` (raw-unit envelope with
per-joint out-of-band rates, L3 tracking reference and normal range).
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

from g1_failure.phase import align as al
from g1_failure.phase import departure as dp
from g1_failure.phase import envelope as ev
from g1_failure.reference import calibrate as v1
from g1_failure.reference import data
from g1_failure.reference import split as sp
from g1_failure.tracking import deviation as dv
from g1_failure.validation import validate


def prepare(episodes, spec, config, columns):
    """Raw and baseline-corrected values with evaluation bins (baseline frames excluded)."""
    fps = config["fps"]
    baseline = (
        None if spec.get("baseline_s") is None else [round(x * fps) for x in spec["baseline_s"]]
    )
    guard = None if spec.get("guard_s") is None else [round(x * fps) for x in spec["guard_s"]]
    raw, corrected, raw_bins, eval_bins, rel, anchors = {}, {}, {}, {}, {}, []
    for number, episode in episodes.items():
        alignment = al.align(episode, spec, fps)
        if alignment is None:
            anchors.append({"episode": number, "anchor_frame": None, "baseline_frames": 0})
            continue
        values = episode.position[:, columns]
        usable = alignment.bins >= 0
        if baseline is None:
            fixed, mask = values, np.zeros(len(values), dtype=bool)
        else:
            fixed, mask = dp.baseline_correct(values, alignment.rel_frames, usable, baseline)
        excluded = mask.copy()
        if guard is not None:
            excluded |= (alignment.rel_frames >= guard[0]) & (alignment.rel_frames < guard[1])
        anchors.append(
            {
                "episode": number,
                "anchor_frame": alignment.anchor_frame,
                "baseline_frames": int(mask.sum()),
            }
        )
        if fixed is None:
            continue
        raw[number] = values
        corrected[number] = fixed
        raw_bins[number] = alignment.bins
        eval_bins[number] = np.where(usable & ~excluded, alignment.bins, -1)
        rel[number] = alignment.rel_frames
    return raw, corrected, raw_bins, eval_bins, rel, anchors


def loo_scores(per_corr, corrected, eval_bins, members, usable, parts, spec, config):
    scores = {}
    for held in members:
        others = [e for e in members if e != held]
        stats = dv.reference_stats(per_corr, others, spec["min_reference"])
        z = dv.robust_z(
            corrected[held], eval_bins[held], stats, usable, config["tracking"]["mad_floor_rad"]
        )
        scores[held] = dp.part_rms(z, parts)
    return scores


def calibrate_members(members, per_corr, corrected, eval_bins, parts, spec, config):
    full = ev.build(
        per_corr, members, spec["quantiles"], spec["coverage_min"], spec["min_reference"]
    )
    usable = ev.defined_prefix(full)
    scores = loo_scores(per_corr, corrected, eval_bins, members, usable, parts, spec, config)
    names = list(parts)
    table, chosen = dp.calibrate_thresholds(
        scores, names, spec["c_grid"], spec["k_frames"], config["calibration"]["alpha"]
    )
    any_part = dp.any_part_false_alarm(scores, names, chosen, spec["k_frames"])
    return full, usable, scores, table, chosen, any_part


def top_differences(a, b, usable, joint_names, spec, fps, top):
    rows = []
    for bin_ in sorted(usable):
        if bin_ not in a or bin_ not in b:
            continue
        width = a[bin_]["high"] - a[bin_]["low"]
        for key in ("median", "low", "high"):
            delta = np.abs(a[bin_][key] - b[bin_][key])
            for j, joint in enumerate(joint_names):
                rows.append(
                    {
                        "bin": bin_,
                        "t_start_s": v1.bin_start_s(bin_, spec, fps),
                        "joint": joint,
                        "statistic": key,
                        "abs_diff_rad": float(delta[j]),
                        "rel_to_band": float(delta[j] / width[j]) if width[j] > 0 else float("nan"),
                    }
                )
    frame = pd.DataFrame(rows).sort_values("abs_diff_rad", ascending=False)
    return frame.head(top)


def run_distribution(rows, parts, label):
    out = []
    for part in parts:
        values = np.array([r[f"{part}_longest_run"] for r in rows])
        out.append(
            {
                "space": label,
                "part": part,
                "p50": float(np.median(values)),
                "p90": float(np.percentile(values, 90)),
                "max": int(values.max()),
            }
        )
    return out


def criterion_v2(name, spec, episodes, config, layout, out_dir, split):
    columns, parts, *_ = layout
    fps = config["fps"]
    joint_names = [config["joints"][c] for c in columns]
    raw, corrected, raw_bins, eval_bins, rel, anchors = prepare(episodes, spec, config, columns)
    members = sorted(corrected)
    per_corr = {e: ev.pooled_bins(corrected[e], eval_bins[e]) for e in members}
    per_raw = {e: ev.pooled_bins(raw[e], raw_bins[e]) for e in members}
    full, usable, scores, table, chosen, any_part = calibrate_members(
        members, per_corr, corrected, eval_bins, parts, spec, config
    )

    out_dir.mkdir(parents=True)
    spec_v1 = {
        k: v for k, v in spec.items() if k not in ("rule", "baseline_s", "k_frames", "c_grid", "c")
    }
    spec_v1 |= {"k_candidates": [spec["k_frames"]], "k": None}
    v1.criterion_run(
        name, spec_v1, episodes, config, layout, out_dir / "preserved", joint_rates=True
    )

    pd.DataFrame(table).to_csv(out_dir / "c_candidates.csv", index=False)
    departures = []
    for e in members:
        row = {"episode": e}
        for j, part in enumerate(parts):
            c = chosen[part]
            if c is None:
                row[f"{part}_flagged"] = None
                continue
            flagged, start, first = dp.departure(scores[e][:, j], c, spec["k_frames"])
            row[f"{part}_flagged"] = flagged
            row[f"{part}_departure_s"] = _time(start, rel[e], fps)
            row[f"{part}_first_above_s"] = _time(first, rel[e], fps)
        departures.append(row)
    pd.DataFrame(departures).to_csv(out_dir / "loo_departures.csv", index=False)
    pd.DataFrame(
        [
            {
                "bin": b,
                "t_start_s": v1.bin_start_s(b, spec, fps),
                "n_episodes": full[b]["n_episodes"],
                "fraction": full[b]["n_episodes"] / len(members),
                "defined": b in usable,
            }
            for b in sorted(full)
        ]
    ).to_csv(out_dir / "coverage.csv", index=False)
    stats = dv.reference_stats(per_corr, members, spec["min_reference"])
    pd.DataFrame(
        [
            {
                "bin": b,
                "t_start_s": v1.bin_start_s(b, spec, fps),
                "joint": joint,
                "median_rad": stats[b]["median"][j],
                "mad_rad": stats[b]["mad"][j],
                "n_episodes": stats[b]["n_episodes"],
            }
            for b in sorted(usable)
            if b in stats
            for j, joint in enumerate(joint_names)
        ]
    ).to_csv(out_dir / "reference_corrected.csv", index=False)

    raw_rows, _ = ev.leave_one_out(per_raw, raw, raw_bins, members, parts, spec_v1)
    corr_rows, corr_envelopes = ev.leave_one_out(
        per_corr, corrected, eval_bins, members, parts, spec_v1
    )
    pd.DataFrame(
        run_distribution(raw_rows, parts, "raw_band_any_joint")
        + run_distribution(corr_rows, parts, "baseline_corrected_band_any_joint")
    ).to_csv(out_dir / "longest_run_before_after.csv", index=False)
    stable = ev.stability(
        full, corr_envelopes, usable, config["calibration"]["stability_threshold"]
    )
    pd.DataFrame(
        {
            "bin": sorted(usable),
            "max_relative_change": stable["per_bin_max"],
            "unstable": [
                v > config["calibration"]["stability_threshold"] for v in stable["per_bin_max"]
            ],
        }
    ).to_csv(out_dir / "stability.csv", index=False)
    pd.DataFrame(anchors).to_csv(out_dir / "anchors.csv", index=False)

    sensitivity = None
    flag = config["sensitivity"].get("exclude_flag", {}).get(name)
    if flag:
        dropped = set(sp.flagged(split, flag))
        subset = [e for e in members if e not in dropped]
        sub_corr = {e: per_corr[e] for e in subset}
        sub_full, sub_usable, _, sub_table, sub_chosen, sub_any = calibrate_members(
            subset, sub_corr, corrected, eval_bins, parts, spec, config
        )
        raw_full = ev.build(
            per_raw, members, spec["quantiles"], spec["coverage_min"], spec["min_reference"]
        )
        raw_sub = ev.build(
            per_raw, subset, spec["quantiles"], spec["coverage_min"], spec["min_reference"]
        )
        raw_usable = ev.defined_prefix(raw_full) & ev.defined_prefix(raw_sub)
        top = pd.concat(
            [
                top_differences(raw_full, raw_sub, raw_usable, joint_names, spec, fps, 20).assign(
                    space="raw"
                ),
                top_differences(
                    full, sub_full, usable & sub_usable, joint_names, spec, fps, 20
                ).assign(space="baseline_corrected"),
            ]
        )
        top.to_csv(out_dir / "multi_edge_top_diff.csv", index=False)
        sensitivity = [
            {
                "criterion": name,
                "variant": f"{flag}_included",
                "episodes": len(members),
                **{f"c_{p}": chosen[p] for p in parts},
                "any_part_false_alarm": any_part,
            },
            {
                "criterion": name,
                "variant": f"{flag}_excluded",
                "episodes": len(subset),
                **{f"c_{p}": sub_chosen[p] for p in parts},
                "any_part_false_alarm": sub_any,
            },
        ]

    at_chosen = {
        part: next((r[f"{part}_false_alarm"] for r in table if r["c"] == chosen[part]), None)
        for part in parts
    }
    flagged = pd.DataFrame(departures)
    departure_summary = {}
    for part in parts:
        if chosen[part] is None:
            continue
        hit = flagged[flagged[f"{part}_flagged"] == True]  # noqa: E712
        times = hit[f"{part}_departure_s"].dropna().to_numpy()
        departure_summary[part] = {
            "false_alarms": int(len(hit)),
            "median_departure_s": float(np.median(times)) if len(times) else None,
            "departure_s_quantiles_10_50_90": (
                np.percentile(times, [10, 50, 90]).round(3).tolist() if len(times) else None
            ),
            "fraction_in_early_window": _early_fraction(times, config, name),
        }
    pooled = np.concatenate(
        [
            flagged.loc[flagged[f"{p}_flagged"] == True, f"{p}_departure_s"].dropna().to_numpy()  # noqa: E712
            for p in parts
            if chosen[p] is not None
        ]
        or [np.array([])]
    )
    eval_start = _eval_start_s(spec)
    eval_end = v1.bin_start_s(max(usable), spec, fps) + spec["bin_frames"] / fps if usable else None
    early_s = _early_s(config, name)
    relative = pooled - eval_start
    summary = {
        "criterion": name,
        "family": spec.get("family", name),
        "eval_start_s": eval_start,
        "eval_end_s": eval_end,
        "early_s": early_s,
        "early_fraction_relative": (
            float(((relative >= 0) & (relative <= early_s)).mean()) if len(pooled) else None
        ),
        "early_uniform_expectation": (
            round(early_s / (eval_end - eval_start), 4) if eval_end is not None else None
        ),
        "departure_relative_quantiles_10_50_90": (
            np.percentile(relative, [10, 50, 90]).round(3).tolist() if len(pooled) else None
        ),
        "baseline_s": spec.get("baseline_s"),
        "guard_s": spec.get("guard_s"),
        "all_parts_have_c": all(chosen[p] is not None for p in parts),
        "pooled_false_alarm_departures": int(len(pooled)),
        "pooled_fraction_in_early_window": _early_fraction(pooled, config, name),
        "episodes": len(members),
        "k_frames": spec["k_frames"],
        "defined_until_s": (
            v1.bin_start_s(max(usable), spec, fps) + spec["bin_frames"] / fps if usable else None
        ),
        "c_selected": chosen,
        "false_alarm_at_c": at_chosen,
        "any_part_false_alarm": any_part,
        "loo_false_alarm_departures": departure_summary,
        "stability": {k: v for k, v in stable.items() if k != "per_bin_max"},
        "anchors_missing": [a["episode"] for a in anchors if a["anchor_frame"] is None],
        "no_baseline": [
            a["episode"]
            for a in anchors
            if spec.get("baseline_s") is not None
            and a["anchor_frame"] is not None
            and a["baseline_frames"] == 0
        ],
    }
    return summary, sensitivity


def _eval_start_s(spec):
    """Seconds from the anchor where departure evaluation starts for this variant."""
    start = -spec["window_s"][0] if spec["anchor"] == "close_edge" else 0.0
    for key in ("baseline_s", "guard_s"):
        window = spec.get(key)
        if window is not None and window[0] <= start + 1e-9:
            start = max(start, window[1])
    return round(start, 3)


def _early_s(config, name):
    for rule in config.get("selection", {}).values():
        if name in rule["variants"] and "early_s" in rule:
            return rule["early_s"]
    return 0.3


def _early_fraction(times, config, name):
    """Share of departure times inside the family's early window (None if no window/times)."""
    window = None
    for rule in config.get("selection", {}).values():
        if name in rule["variants"] and "early_window_s" in rule:
            window = rule["early_window_s"]
    if window is None:
        window = [-0.5, 0.5]
    times = np.asarray(times, dtype=float)
    if not len(times):
        return None
    return float(((times >= window[0]) & (times <= window[1])).mean())


def select_variants(config, summaries):
    """Apply the pre-registered selection rules; returns {family: dict(chosen, reason)}."""
    out = {}
    for family, rule in config.get("selection", {}).items():
        if rule["rule"] == "v4_relative_early":
            chosen, reason, extra = _select_v4(rule, summaries)
            out[family] = {
                "chosen": chosen,
                "reason": reason,
                "candidates": rule["variants"],
                **extra,
            }
            continue
        complete = [v for v in rule["variants"] if summaries[v]["all_parts_have_c"]]
        if rule["rule"] == "prefer_first_with_all_parts":
            chosen = complete[0] if complete else rule.get("fallback")
            if chosen is not None and not summaries[chosen]["all_parts_have_c"]:
                chosen, reason = None, "fallback variant also lacks c for some part"
            else:
                reason = (
                    f"{chosen}: first variant in {rule['variants']} with c for every part"
                    if complete
                    else f"no variant had c for every part; fallback {chosen}"
                )
        else:
            if not complete:
                chosen, reason = None, "no variant met the per-part target"
            elif len(complete) == 1:
                chosen, reason = complete[0], f"only {complete[0]} met the per-part target"
            else:
                a, b = complete[:2]
                fa_a = summaries[a]["any_part_false_alarm"]
                fa_b = summaries[b]["any_part_false_alarm"]
                if abs(fa_a - fa_b) > rule["tie_tolerance"]:
                    chosen = a if fa_a < fa_b else b
                    reason = f"lower any-part false alarm ({fa_a:.3f} vs {fa_b:.3f})"
                else:
                    ea = summaries[a]["pooled_fraction_in_early_window"] or 0.0
                    eb = summaries[b]["pooled_fraction_in_early_window"] or 0.0
                    if ea != eb:
                        chosen = a if ea < eb else b
                        reason = (
                            f"any-part tie within {rule['tie_tolerance']} "
                            f"({fa_a:.3f} vs {fa_b:.3f}); "
                            f"lower early-window share ({ea:.3f} vs {eb:.3f})"
                        )
                    else:
                        chosen = rule["final_tie"]
                        reason = (
                            "tie on any-part false alarm and early-window share; final tie rule"
                        )
        out[family] = {"chosen": chosen, "reason": reason, "candidates": rule["variants"]}
    return out


def _select_v4(rule, summaries):
    """v4 rule: per-part c, relative early share <= early_max, prefer the preferred variant."""
    complete = [v for v in rule["variants"] if summaries[v]["all_parts_have_c"]]
    early = {v: summaries[v]["early_fraction_relative"] for v in complete}
    early = {v: (0.0 if e is None else e) for v, e in early.items()}
    passing = [v for v in complete if early[v] <= rule["early_max"]]
    detail = {"complete": complete, "early_fraction_relative": early, "passing_early": passing}
    if passing:
        if rule["preferred"] in passing:
            return (
                rule["preferred"],
                f"{rule['preferred']} passes both conditions (preferred)",
                detail,
            )
        best = min(passing, key=lambda v: summaries[v]["any_part_false_alarm"])
        ties = [
            v
            for v in passing
            if summaries[v]["any_part_false_alarm"] - summaries[best]["any_part_false_alarm"]
            <= rule["tie_tolerance"]
        ]
        chosen = min(ties, key=lambda v: (early[v], rule["variants"].index(v)))
        return chosen, "lowest any-part false alarm among passing (ties by early share)", detail
    if complete:
        chosen = min(complete, key=lambda v: (early[v], rule["variants"].index(v)))
        detail["unjudgeable_after_start_s"] = rule["early_s"]
        return (
            chosen,
            f"no variant met early share <= {rule['early_max']}; lowest early share, "
            f"first {rule['early_s']} s after evaluation start is unjudgeable",
            detail,
        )
    return None, "no variant met the per-part target", detail


def _time(index, rel_frames, fps):
    """Seconds from the anchor for a frame index of the episode arrays."""
    return None if index is None else round(float(rel_frames[index]) / fps, 3)


def run(config_path, output_root, command, lockfile):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("envelope-config", config)
    if config.get("rule_version") not in ("v2", "v3", "v4") or config["stage"] != "calibration":
        raise ValueError("calibrate_v2 runs v2/v3 calibration configs only")
    split_path = Path(config["split_path"])
    split = sp.load_split(split_path)
    reference = sp.require_allowed(split["reference"], split, ["reference"])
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
    layout = (columns, parts, tracking_columns, tracking_parts, config["separated_joints"])
    paths = {k: v1.expand(v["path"]) for k, v in config["inputs"].items()}
    meta = data.read_meta(paths["episodes_jsonl"])
    episodes = data.load_episodes(
        paths["a02_parquet"], paths["frame_channels"], meta, reference, joints, config["fps"]
    )
    episodes_read = sorted(episodes)

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{config['run_label']}-{uuid4().hex[:8]}"
    out = Path(output_root) / config["analysis_id"] / run_id
    out.mkdir(parents=True)
    summaries, sensitivity = {}, []
    for name, spec in config["criteria"].items():
        summary, sens = criterion_v2(
            name, spec, episodes, config, layout, out / f"criterion_{name}", split
        )
        summaries[name] = summary
        sensitivity += sens or []
    pd.DataFrame(sensitivity).to_csv(out / "sensitivity_exclude_flag.csv", index=False)
    (out / "calibration_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8"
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
            episodes_read == reference
            and not any(low <= e <= high for e in episodes_read)
            and not set(episodes_read) & set(split["confirm"]),
            f"read {len(episodes_read)} episodes: {episodes_read}",
        ),
        (
            "no-hand-signal-in-comparison-outputs",
            not leaked,
            ", ".join(leaked) or "only anchors.csv",
        ),
    ]
    selection = select_variants(config, summaries)
    if selection:
        (out / "selection.json").write_text(
            json.dumps(selection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        for family, choice in selection.items():
            tests.append(
                (
                    f"family-{family}-selected",
                    choice["chosen"] is not None,
                    f"chosen {choice['chosen']}: {choice['reason']}",
                )
            )
    for name, s in summaries.items():
        missing = [p for p, c in s["c_selected"].items() if c is None]
        tests.append(
            (
                f"criterion-{name}-c-selected",
                not missing or bool(selection),
                f"c={s['c_selected']}; parts without c: {missing}; "
                f"any-part FA {s['any_part_false_alarm']}",
            )
        )
        tests.append(
            (
                f"criterion-{name}-anchors-and-baseline",
                not s["anchors_missing"] and not s["no_baseline"],
                f"missing anchors {s['anchors_missing']}, no baseline {s['no_baseline']}",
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
        "Calibration stage only: per-part c is reported, not fixed; the confirm set was not read.",
        "Baseline correction removes posture-level differences; raw-unit envelopes and L3"
        " tracking are kept under preserved/.",
        "Departure time is the start of the first run of >= k frames above c; the first frame"
        " above c is a secondary value.",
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
            "summary": "; ".join(f"{n}: c={s['c_selected']}" for n, s in summaries.items()),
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


def freeze(calibration_dir, config_path, out_path):
    """Write the confirmation config: selected variants with their calibrated c filled in."""
    calibration_dir = Path(calibration_dir)
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("envelope-config", config)
    record = json.loads((calibration_dir / "run.json").read_text(encoding="utf-8"))
    if record["config"]["sha256"] != v1.sha256(config_path):
        raise ValueError("calibration run was made with a different config file")
    if record["results"]["status"] != "PASS":
        raise ValueError("calibration run did not pass; nothing to freeze")
    summaries = json.loads(
        (calibration_dir / "calibration_summary.json").read_text(encoding="utf-8")
    )
    selection = json.loads((calibration_dir / "selection.json").read_text(encoding="utf-8"))
    selected = {family: choice["chosen"] for family, choice in selection.items()}
    frozen = json.loads(json.dumps(config))
    frozen["stage"] = "confirmation"
    frozen["config_version"] = f"{config.get('config_version', 'v3')}"
    frozen["run_label"] = f"{config['run_label'].replace('calibration', 'confirmation')}"
    frozen["criteria"] = {}
    for variant in selected.values():
        spec = json.loads(json.dumps(config["criteria"][variant]))
        spec["c"] = summaries[variant]["c_selected"]
        frozen["criteria"][variant] = spec
    frozen.pop("selection", None)
    frozen["sensitivity"]["exclude_flag"] = {
        v: f
        for v, f in config["sensitivity"].get("exclude_flag", {}).items()
        if v in selected.values()
    }
    frozen["frozen_from"] = {
        "calibration_run_id": record["run_id"],
        "calibration_config_sha256": record["config"]["sha256"],
        "selected": selected,
    }
    frozen["description"] = (
        f"Frozen from calibration run {record['run_id']}: selected {selected}, per-part c fixed. "
        "Confirmation stage reads only the confirm split."
    )
    validate("envelope-config", frozen)
    Path(out_path).write_text(
        json.dumps(frozen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return selected


def freeze_merge(frozen_a_path, calibration_dir, config_path, out_path, a_calibration_dir=None):
    """v4-frozen: the frozen A variant from an earlier frozen config plus the selected B variant."""
    frozen_a = json.loads(Path(frozen_a_path).read_text(encoding="utf-8"))
    validate("envelope-config", frozen_a)
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("envelope-config", config)
    calibration_dir = Path(calibration_dir)
    record = json.loads((calibration_dir / "run.json").read_text(encoding="utf-8"))
    if record["config"]["sha256"] != v1.sha256(config_path):
        raise ValueError("calibration run was made with a different config file")
    if record["results"]["status"] != "PASS":
        raise ValueError("calibration run did not pass; nothing to freeze")
    summaries = json.loads(
        (calibration_dir / "calibration_summary.json").read_text(encoding="utf-8")
    )
    selection = json.loads((calibration_dir / "selection.json").read_text(encoding="utf-8"))
    a_variants = [v for v, s in frozen_a["criteria"].items() if s["anchor"] == "pick_start"]
    if len(a_variants) != 1:
        raise ValueError("expected exactly one pick-start variant in the earlier frozen config")
    frozen = json.loads(json.dumps(frozen_a))
    frozen["criteria"] = {a_variants[0]: frozen_a["criteria"][a_variants[0]]}
    components = {
        a_variants[0]: {
            "calibration_run_id": frozen_a["frozen_from"]["calibration_run_id"],
            "calibration_config_sha256": frozen_a["frozen_from"]["calibration_config_sha256"],
            "frozen_config_sha256": v1.sha256(frozen_a_path),
        }
    }
    selected = {"A": a_variants[0]}
    for family, choice in selection.items():
        variant = choice["chosen"]
        if variant is None:
            raise ValueError(f"no variant selected for family {family}")
        spec = json.loads(json.dumps(config["criteria"][variant]))
        spec["c"] = summaries[variant]["c_selected"]
        if "unjudgeable_after_start_s" in choice:
            spec["unjudgeable_after_start_s"] = choice["unjudgeable_after_start_s"]
        frozen["criteria"][variant] = spec
        components[variant] = {
            "calibration_run_id": record["run_id"],
            "calibration_config_sha256": record["config"]["sha256"],
        }
        selected[family] = variant
    if a_calibration_dir is not None:
        a_record = json.loads((Path(a_calibration_dir) / "run.json").read_text(encoding="utf-8"))
        if a_record["run_id"] != frozen_a["frozen_from"]["calibration_run_id"]:
            raise ValueError("A calibration run does not match the earlier frozen config")
        a_summary = json.loads(
            (Path(a_calibration_dir) / "calibration_summary.json").read_text(encoding="utf-8")
        )
        summaries = {**{a_variants[0]: a_summary[a_variants[0]]}, **summaries}
    for variant, spec in frozen["criteria"].items():
        source = summaries.get(variant)
        if source is None:
            continue
        spec["loo_reference"] = {
            "part_false_alarm": source["false_alarm_at_c"],
            "any_part_false_alarm": source["any_part_false_alarm"],
        }
    frozen["config_version"] = "v4"
    frozen["rule_version"] = "v4"
    frozen["run_label"] = "t1-1-envelope-confirmation-v4"
    frozen["sensitivity"]["exclude_flag"] = {
        v: f
        for v, f in config["sensitivity"].get("exclude_flag", {}).items()
        if v in frozen["criteria"]
    }
    frozen["calibration_history"] = config.get("calibration_history", [])
    frozen["frozen_from"] = {
        "calibration_run_id": record["run_id"],
        "calibration_config_sha256": record["config"]["sha256"],
        "selected": selected,
        "components": components,
    }
    frozen["description"] = (
        f"v4-frozen: {selected}. A variant from {components[a_variants[0]]['calibration_run_id']}, "
        f"B variant from {record['run_id']}. "
        "Confirmation stage reads the reference and confirm splits only."
    )
    validate("envelope-config", frozen)
    Path(out_path).write_text(
        json.dumps(frozen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return selected
