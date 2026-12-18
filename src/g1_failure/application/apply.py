"""Apply the frozen normal criteria to judged failure episodes (FAILURE_APPLICATION_PLAN).

- First failed attempt: criterion A (pick-start alignment), limited to the attempt window.
- Attempts with a closure and all regrasps: criterion B at that attempt's rising edge;
  post-release frames excluded; departures in the first unjudgeable seconds not counted.
- NO_REACH attempts after the first: criterion A only, limited to the attempt window.
- Transitions between a failed attempt and the next segment: descriptive statistics only.
- Robot-side tables exclude INDUCED_RELEASE; recovery comparisons group by failure state.
- L1 (operator SMPL/VR input) is reported separately as operator behaviour difference
  ("조작자 행동 차이") against the frozen L1 normal reference; descriptive only.
- Holm correction: one family per table (criterion x merge level x primary/sensitivity);
  the number of tests in the family is written on every row.
- Sessions: normal 0-80 and the failure episodes come from different source datasets
  (info.json merged_from). Primary results compare within the failure sessions (type vs type,
  first attempt vs regrasp in the same episode); type-vs-normal tables are secondary and every
  row carries "세션 차이 혼재 가능". Every output row carries source_dataset.
"""

import json
import platform
import shutil
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from g1_failure.application import gate
from g1_failure.application import l1_reference as lr
from g1_failure.application import segments as sg
from g1_failure.application import stats as st
from g1_failure.phase import align as al
from g1_failure.phase import departure as dp
from g1_failure.phase import envelope as ev
from g1_failure.reference import calibrate as v1
from g1_failure.reference import calibrate_v2 as v2
from g1_failure.reference import channel_audit as ca
from g1_failure.reference import confirm as cf
from g1_failure.reference import data
from g1_failure.reference import split as sp
from g1_failure.tracking import deviation as dv
from g1_failure.validation import validate

L1_CHANNELS = lr.L1_CHANNELS


@dataclass
class Model:
    spec: dict
    stats: dict
    usable: set
    track_stats: dict
    track_normal: dict
    l1_reference: dict


def _eval_bins(values, alignment, spec, fps):
    """Baseline/guard handling identical to the calibration (nobase variants: no change)."""
    usable = alignment.bins >= 0
    excluded = np.zeros(len(values), dtype=bool)
    corrected = values
    if spec.get("baseline_s") is not None:
        baseline = [round(x * fps) for x in spec["baseline_s"]]
        fixed, mask = dp.baseline_correct(values, alignment.rel_frames, usable, baseline)
        if fixed is None:
            return None, None
        corrected, excluded = fixed, mask.copy()
    if spec.get("guard_s") is not None:
        guard = [round(x * fps) for x in spec["guard_s"]]
        excluded |= (alignment.rel_frames >= guard[0]) & (alignment.rel_frames < guard[1])
    return corrected, np.where(usable & ~excluded, alignment.bins, -1)


def build_model(spec, reference_episodes, frozen, layout, l1_reference):
    columns, parts, tracking_columns, tracking_parts = layout
    _, corrected, raw_bins, eval_bins, _, _ = v2.prepare(reference_episodes, spec, frozen, columns)
    refs = sorted(corrected)
    per_ref = {e: ev.pooled_bins(corrected[e], eval_bins[e]) for e in refs}
    full = ev.build(per_ref, refs, spec["quantiles"], spec["coverage_min"], spec["min_reference"])
    usable = ev.defined_prefix(full)
    stats = dv.reference_stats(per_ref, refs, spec["min_reference"])
    mode = frozen["tracking"]["stream_mode"]
    floor = frozen["tracking"]["mad_floor_rad"]
    values, tbins = {}, {}
    for e in refs:
        ep = reference_episodes[e]
        values[e] = (ep.target - ep.position)[:, tracking_columns]
        tbins[e] = np.where(ep.stream_mode == mode, raw_bins[e], -1)
    pooled = {e: ev.pooled_bins(values[e], tbins[e]) for e in refs}
    track_stats = dv.reference_stats(pooled, refs, spec["min_reference"])
    loo = {p: [] for p in tracking_parts}
    for held in refs:
        held_stats = dv.reference_stats(
            pooled, [e for e in refs if e != held], spec["min_reference"]
        )
        summary = dv.part_summary(
            dv.robust_z(values[held], tbins[held], held_stats, usable, floor), tracking_parts
        )
        for p, s in summary.items():
            loo[p].append(s["p95"])
    pct = frozen["tracking"]["normal_range_percentile"]
    track_normal = {
        p: float(np.nanpercentile(v, pct)) if np.isfinite(v).any() else None
        for p, v in ((p, np.array(v, dtype=float)) for p, v in loo.items())
    }
    return Model(spec, stats, usable, track_stats, track_normal, l1_reference)


def evaluate(episode, alignment, model, frozen, layout, config, first_frame=None):
    columns, parts, tracking_columns, tracking_parts = layout
    fps = frozen["fps"]
    spec = model.spec
    values = episode.position[:, columns]
    corrected, eval_bins = _eval_bins(values, alignment, spec, fps)
    if corrected is None:
        return {"evaluated_frames": 0}
    if first_frame is not None:
        eval_bins = np.where(episode.frame >= first_frame, eval_bins, -1)
    in_reference = np.isin(eval_bins, sorted(model.usable))
    no_reference = int(((eval_bins >= 0) & ~in_reference).sum())
    floor = frozen["tracking"]["mad_floor_rad"]
    z = dv.robust_z(corrected, eval_bins, model.stats, model.usable, floor)
    score = dp.part_rms(z, parts)
    eval_start = v2._eval_start_s(spec)
    unjudgeable = spec.get("unjudgeable_after_start_s")
    evaluated = np.flatnonzero(in_reference)
    first_s = round(float(alignment.rel_frames[evaluated[0]]) / fps, 3) if len(evaluated) else None
    row = {
        "evaluated_frames": int(in_reference.sum()),
        "no_reference_frames": no_reference,
        "nominal_eval_start_s": eval_start,
        "actual_eval_start_s": first_s,
        # The frozen unjudgeable window is measured from the nominal start (v4 rule);
        # when masking delays the actual start, that window may not cover it.
        "late_eval_start": bool(first_s is not None and first_s > eval_start + 1e-9),
    }
    for j, part in enumerate(parts):
        flagged, start, _ = dp.departure(score[:, j], spec["c"][part], spec["k_frames"])
        time = None if start is None else round(float(alignment.rel_frames[start]) / fps, 3)
        window = config["unjudgeable_window"]
        starts = {"actual_start": first_s, "nominal_start": eval_start}
        for basis, suffix in (
            (window["primary"], ""),
            (window["sensitivity"], f"_{window['sensitivity']}"),
        ):
            start_s = starts[basis]
            hidden = bool(
                flagged
                and unjudgeable is not None
                and start_s is not None
                and time - start_s <= unjudgeable
            )
            row[f"{part}_departed{suffix}"] = bool(flagged and not hidden)
            row[f"{part}_unjudgeable{suffix}"] = hidden
            row[f"{part}_departure_s{suffix}"] = time if flagged and not hidden else None
    mode = frozen["tracking"]["stream_mode"]
    tbins = np.where(episode.stream_mode == mode, eval_bins, -1)
    gap = (episode.target - episode.position)[:, tracking_columns]
    summary = dv.part_summary(
        dv.robust_z(gap, tbins, model.track_stats, model.usable, floor), tracking_parts
    )
    for p, s in summary.items():
        row[f"l3_{p}_p95_z"] = s["p95"]
        normal = model.track_normal.get(p)
        row[f"l3_{p}_above_normal"] = bool(
            normal is not None and np.isfinite(s["p95"]) and s["p95"] > normal
        )
    for key, value in lr.l1_metrics(episode, eval_bins >= 0, config["l1"], fps).items():
        ratio, outside = lr.compare(value, model.l1_reference.get(key, {}))
        row[key] = value
        row[f"{key}_ratio_to_normal"] = ratio
        row[f"{key}_outside_normal_range"] = outside
    return row


def transition_row(episode, transition, layout, config, fps):
    columns, parts, *_ = layout
    mask = sg.frames_mask(episode.frame, transition.first_frame, transition.last_frame)
    values = episode.position[:, columns]
    pair = mask[1:] & mask[:-1]
    row = {
        "episode": episode.episode,
        "after": transition.after,
        "before": transition.before,
        "duration_s": round((transition.last_frame - transition.first_frame + 1) / fps, 3),
    }
    for part, cols in parts.items():
        speed = np.abs(np.diff(values[:, cols], axis=0)).mean(axis=1) * fps
        row[f"{part}_mean_speed_rad_s"] = float(speed[pair].mean()) if pair.any() else None
    row.update(lr.l1_metrics(episode, mask, config["l1"], fps))
    return row


def source_datasets(config, episodes_jsonl, episodes):
    """{episode: source dataset} from the config, checked against info.json merged_from."""
    ranges = config["source_datasets"]["ranges"]
    info = ca.raw_root_for(episodes_jsonl) / "meta" / "info.json"
    merged = json.loads(info.read_text(encoding="utf-8")).get("merged_from")
    expected = [{"dataset": r["dataset"], "new_range": [r["first"], r["last"]]} for r in ranges]
    if [{"dataset": m["dataset"], "new_range": m["new_range"]} for m in merged] != expected:
        raise ValueError("source_datasets differ from info.json merged_from")
    out = {}
    for e in episodes:
        names = [r["dataset"] for r in ranges if r["first"] <= e <= r["last"]]
        if len(names) != 1:
            raise ValueError(f"episode {e}: no unique source dataset")
        out[e] = names[0]
    return out


def run(config_path, output_root, command, lockfile):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("failure-application-config", config)
    frozen_path = Path(config["frozen_config"]["path"])
    if gate.sha256(frozen_path) != config["frozen_config"]["sha256"]:
        raise ValueError("frozen envelope config differs from the pinned SHA-256")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    validate("envelope-config", frozen)
    if "l1_normal_reference" not in config:
        raise ValueError("failure application requires the frozen L1 normal reference")
    l1_frozen = lr.load_frozen(config["l1_normal_reference"], config["l1"])
    lr.check_exclusions(l1_frozen, config["channel_exclusions"])
    hand_elements = config["channel_exclusions"]["hand_command_elements"]
    rows, failure_eps, taxonomy = gate.load_judgements(
        config["judgements"]["path"],
        config["taxonomy"]["path"],
        config["taxonomy"]["sha256"],
        config["failure_range"],
        config["require_all_episodes"],
    )
    split = sp.load_split(frozen["split_path"])
    reference = sp.require_allowed(split["reference"], split, ["reference"])
    layout = cf.layout_for(frozen)
    paths = {k: v1.expand(v["path"]) for k, v in frozen["inputs"].items()}
    meta = data.read_meta(paths["episodes_jsonl"])
    fps = frozen["fps"]
    reference_episodes = data.load_episodes(
        paths["a02_parquet"],
        paths["frame_channels"],
        meta,
        reference,
        frozen["joints"],
        fps,
        L1_CHANNELS,
        hand_elements,
    )
    failures = data.load_episodes(
        paths["a02_parquet"],
        paths["frame_channels"],
        meta,
        failure_eps,
        frozen["joints"],
        fps,
        L1_CHANNELS,
        hand_elements,
    )
    source_by_episode = source_datasets(config, paths["episodes_jsonl"], failure_eps)
    spec_a = frozen["criteria"][config["roles"]["first_attempt"]]
    spec_b = frozen["criteria"][config["roles"]["closure"]]
    models = {
        c: build_model(
            spec, reference_episodes, frozen, layout, l1_frozen["criteria"][c]["metrics"]
        )
        for c, spec in (("A", spec_a), ("B", spec_b))
    }
    debounce = config.get("debounce_frames", spec_b.get("debounce_frames", 5))
    parts = list(layout[1])

    segment_rows, transition_rows, episode_rows = [], [], []
    codes_by_episode, state_by_episode = {}, {}
    rep_a, rep_b, regrasp_b = {}, {}, {}
    for e in failure_eps:
        episode = failures[e]
        episode_judgements = [r for r in rows if r["episode_index"] == e]
        segs, transitions = sg.segment_episode(episode, episode_judgements, debounce)
        first = sg.representative(segs)
        codes_by_episode[e] = first.codes
        state_by_episode[e] = sg.state_before_recovery(segs)
        for seg in segs:
            evaluations = []
            if seg.kind == "failure_attempt" and (seg is first or not seg.has_closure):
                alignment = al.align_at(
                    episode, spec_a, episode.pick_start, None, fps, seg.last_frame
                )
                evaluations.append(("A", alignment, seg.first_frame if seg is not first else None))
            if seg.has_closure:
                alignment = al.align_at(episode, spec_b, seg.anchor_frame, seg.release_frame, fps)
                evaluations.append(("B", alignment, None))
            for criterion, alignment, first_frame in evaluations:
                result = evaluate(
                    episode, alignment, models[criterion], frozen, layout, config, first_frame
                )
                segment_rows.append(
                    {
                        "episode": e,
                        "source_dataset": source_by_episode[e],
                        "segment": seg.segment_id,
                        "kind": seg.kind,
                        "attempt": seg.attempt,
                        "criterion": criterion,
                        "first_frame": seg.first_frame,
                        "last_frame": seg.last_frame,
                        "anchor_frame": seg.anchor_frame,
                        **seg.codes,
                        **result,
                    }
                )
                if seg is first and criterion == "A":
                    rep_a[e] = result
                if seg is first and criterion == "B":
                    rep_b[e] = result
                if seg.kind == "regrasp" and seg.segment_id == "regrasp1":
                    regrasp_b[e] = result
        transition_rows += [
            {
                "source_dataset": source_by_episode[e],
                **transition_row(episode, t, layout, config, fps),
            }
            for t in transitions
        ]
        episode_rows.append(
            {
                "episode": e,
                "source_dataset": source_by_episode[e],
                **first.codes,
                "attempts": sum(s.kind == "failure_attempt" for s in segs),
                "regrasps": sum(s.kind == "regrasp" for s in segs),
                "first_attempt_has_closure": first.has_closure,
                **{f"A_{p}_departed": rep_a.get(e, {}).get(f"{p}_departed") for p in parts},
                **{f"A_{p}_departure_s": rep_a.get(e, {}).get(f"{p}_departure_s") for p in parts},
                **{f"B_{p}_departed": rep_b.get(e, {}).get(f"{p}_departed") for p in parts},
                "induced_release": first.codes["manner"] == st.INDUCED,
            }
        )

    min_n = taxonomy["sample_rules"]["min_n_for_inference"]
    boot = config["bootstrap"]
    robot_eps = [e for e in failure_eps if codes_by_episode[e]["manner"] != st.INDUCED]
    window = config["unjudgeable_window"]
    bases = (
        ("primary", window["primary"], ""),
        ("sensitivity", window["sensitivity"], f"_{window['sensitivity']}"),
    )
    design = config["analysis_design"]
    suffix_label = design["sensitivity_suffix"]
    primary_tier, secondary_tier = design["primary"]["label"], design["secondary"]["label"]
    session_note = design["secondary"]["session_note"]
    confound_label = design["session_confound"]["label"]
    groupings = {**st.LEVELS, "failure_state": st.failure_state_key}
    crosstab = []
    for level, fn in groupings.items():
        by = state_by_episode if level == "failure_state" else codes_by_episode
        for r in st.session_crosstab(
            failure_eps,
            by,
            fn,
            source_by_episode,
            design["session_confound"],
        ):
            crosstab.append(
                {
                    "level": level,
                    **r,
                    "label": confound_label if r["session_indistinguishable"] else "",
                }
            )
    indistinguishable = {
        level: {r["group"]: r["session_indistinguishable"] for r in crosstab if r["level"] == level}
        for level in groupings
    }

    def secondary(rows, role, family, level):
        flags = indistinguishable[level]
        return [
            {
                "tier": secondary_tier,
                "table": secondary_tier + (suffix_label if role == "sensitivity" else ""),
                "session_note": session_note,
                "holm_family": family,
                "session_indistinguishable": flags.get(r["group"], False),
                "session_label": confound_label if flags.get(r["group"]) else "",
                "source_dataset": st.composition(
                    [int(e) for e in r["episodes"].split(",") if e], source_by_episode
                ),
                **r,
            }
            for r in rows
        ]

    tables, recovery, comparisons, paired = {}, {}, {}, {}
    loo_b = spec_b.get("loo_reference", {}).get("part_false_alarm", {})
    tc, fr = config["type_comparison"], config["first_vs_regrasp"]
    for role, basis, suffix in bases:
        rng = np.random.default_rng(boot["seed"])
        rows_out, compare_out = [], []
        for criterion, reps in (("A", rep_a), ("B", rep_b)):
            role_key = "first_attempt" if criterion == "A" else "closure"
            loo = frozen["criteria"][config["roles"][role_key]]
            loo = loo.get("loo_reference", {}).get("part_false_alarm", {})
            eligible = [
                e for e in robot_eps if e in reps and reps[e].get("evaluated_frames", 0) > 0
            ]
            flags = {e: {p: reps[e][f"{p}_departed{suffix}"] for p in parts} for e in eligible}
            for level, fn in st.LEVELS.items():
                rates = st.group_rates(
                    eligible,
                    flags,
                    codes_by_episode,
                    parts,
                    loo,
                    fn,
                    min_n,
                    rng,
                    boot["resamples"],
                    boot["level"],
                )
                rows_out += [
                    {
                        "unjudgeable_basis": basis,
                        "role": role,
                        "criterion": criterion,
                        "level": level,
                        "layer": "robot_side",
                        **r,
                    }
                    for r in secondary(rates, role, f"{role}|{criterion}|{level}|vs_normal", level)
                ]
                for stratified in (False, True):
                    scheme = "session_stratified" if stratified else "unstratified"
                    sensitivity = role == "sensitivity" or stratified
                    compare_out += [
                        {
                            "tier": primary_tier,
                            "table": primary_tier + (suffix_label if sensitivity else ""),
                            "holm_family": f"{role}|{criterion}|{level}|type_vs_type|{scheme}",
                            "unjudgeable_basis": basis,
                            "role": role,
                            "criterion": criterion,
                            "level": level,
                            "layer": "robot_side",
                            "session_label": confound_label
                            if r["session_indistinguishable_groups"]
                            else "",
                            **r,
                        }
                        for r in st.type_comparison(
                            eligible,
                            flags,
                            codes_by_episode,
                            parts,
                            fn,
                            min_n,
                            source_by_episode,
                            indistinguishable[level],
                            np.random.default_rng(tc["seed"]),
                            tc["resamples"],
                            stratified,
                            tc["min_groups"],
                        )
                    ]
        tables[role], comparisons[role] = rows_out, compare_out
        eligible = [
            e for e in failure_eps if e in regrasp_b and regrasp_b[e].get("evaluated_frames", 0) > 0
        ]
        flags = {e: {p: regrasp_b[e][f"{p}_departed{suffix}"] for p in parts} for e in eligible}
        rates = st.group_rates(
            eligible,
            flags,
            state_by_episode,
            parts,
            loo_b,
            st.failure_state_key,
            min_n,
            rng,
            boot["resamples"],
            boot["level"],
        )
        recovery[role] = [
            {
                "unjudgeable_basis": basis,
                "role": role,
                "criterion": "B",
                "segment": "regrasp1",
                "grouping": "failure_state",
                **r,
            }
            for r in secondary(
                rates,
                role,
                f"{role}|recovery|B|regrasp1|vs_normal",
                "failure_state",
            )
        ]
        pairs = {
            e: (
                {p: rep_b[e][f"{p}_departed{suffix}"] for p in parts},
                {p: regrasp_b[e][f"{p}_departed{suffix}"] for p in parts},
            )
            for e in robot_eps
            if rep_b.get(e, {}).get("evaluated_frames", 0) > 0
            and regrasp_b.get(e, {}).get("evaluated_frames", 0) > 0
        }
        paired[role] = [
            {
                "tier": primary_tier,
                "table": primary_tier + (suffix_label if role == "sensitivity" else ""),
                "holm_family": f"{role}|B|first_vs_regrasp1",
                "unjudgeable_basis": basis,
                "role": role,
                "criterion": fr["criterion"],
                "layer": "robot_side",
                **r,
            }
            for r in st.first_vs_regrasp(
                pairs,
                parts,
                min_n,
                source_by_episode,
                np.random.default_rng(fr["seed"]),
                fr["resamples"],
            )
        ]
    late_b = [r for r in segment_rows if r["criterion"] == "B" and r.get("late_eval_start")]

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{config['run_label']}-{uuid4().hex[:8]}"
    out = Path(output_root) / config["analysis_id"] / run_id
    out.mkdir(parents=True)
    # Reported first, right after the judgement merge: type x source_dataset.
    pd.DataFrame(crosstab).to_csv(out / "type_by_source_dataset.csv", index=False)
    segments_frame = pd.DataFrame(segment_rows)
    segments_frame.to_csv(out / "segments.csv", index=False)
    pd.DataFrame(transition_rows).to_csv(out / "transitions.csv", index=False)
    pd.DataFrame(episode_rows).to_csv(out / "episodes.csv", index=False)
    sens = window["sensitivity"]
    pd.DataFrame(tables["primary"]).to_csv(out / "type_table_robot_side.csv", index=False)
    pd.DataFrame(tables["sensitivity"]).to_csv(
        out / f"type_table_robot_side_{sens}.csv", index=False
    )
    pd.DataFrame(recovery["primary"]).to_csv(out / "recovery_by_failure_state.csv", index=False)
    pd.DataFrame(recovery["sensitivity"]).to_csv(
        out / f"recovery_by_failure_state_{sens}.csv", index=False
    )
    pd.DataFrame(comparisons["primary"]).to_csv(out / "type_comparison.csv", index=False)
    pd.DataFrame(comparisons["sensitivity"]).to_csv(
        out / f"type_comparison_{sens}.csv", index=False
    )
    pd.DataFrame(paired["primary"]).to_csv(out / "first_vs_regrasp.csv", index=False)
    pd.DataFrame(paired["sensitivity"]).to_csv(out / f"first_vs_regrasp_{sens}.csv", index=False)
    all_tables = {
        "type_vs_normal": tables["primary"] + tables["sensitivity"],
        "recovery_vs_normal": recovery["primary"] + recovery["sensitivity"],
        "type_vs_type": comparisons["primary"] + comparisons["sensitivity"],
        "first_vs_regrasp": paired["primary"] + paired["sensitivity"],
    }
    summary = {
        "failure_episodes": len(failure_eps),
        "segment_evaluations": len(segment_rows),
        "unjudgeable_window": window,
        "holm": config["holm"],
        "analysis_design": design,
        "source_datasets": {
            "episodes": {str(e): source_by_episode[e] for e in failure_eps},
            "session_indistinguishable": sorted(
                f"{r['level']}:{r['group']}" for r in crosstab if r["session_indistinguishable"]
            ),
        },
        "holm_families": {
            name: {f"{r['holm_family']} [{r['table']}]": r["holm_family_tests"] for r in rows}
            for name, rows in all_tables.items()
        },
        "l1_normal_reference": config["l1_normal_reference"],
        "late_eval_start_attempts_criterion_B": len(late_b),
        "late_eval_start_segments": [f"{r['episode']}:{r['segment']}" for r in late_b],
        "induced_release_episodes": [r["episode"] for r in episode_rows if r["induced_release"]],
    }
    (out / "application_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    l1_cols = (
        [c for c in segments_frame.columns if c.startswith("l1_")] if len(segments_frame) else []
    )
    l1 = (
        segments_frame[["episode", "segment", "criterion", "stage", "manner", *l1_cols]].copy()
        if l1_cols
        else pd.DataFrame()
    )
    if len(l1):
        l1.insert(0, "layer", lr.LABEL)
        l1.insert(1, "source_dataset", segments_frame["source_dataset"])
    l1.to_csv(out / "l1_operator_behaviour.csv", index=False)
    induced = [r for r in episode_rows if r["induced_release"]]
    pd.DataFrame(induced).to_csv(out / "induced_release_cases.csv", index=False)
    shutil.copyfile(config_path, out / "config.json")

    tests = [
        ("judgement-gate", True, f"{len(rows)} judged rows, episodes {failure_eps}"),
        ("frozen-config-sha", True, config["frozen_config"]["sha256"]),
        (
            "induced-release-excluded-from-robot-side",
            not any(
                codes_by_episode[int(e)]["manner"] == st.INDUCED
                for role in tables
                for t in tables[role]
                for e in t["episodes"].split(",")
                if e
            ),
            f"{len(induced)} INDUCED_RELEASE episodes listed separately",
        ),
    ]
    inputs = [
        {
            "source": config["judgements"]["path"],
            "version": config["judgements"]["produced_by"],
            "sha256": gate.sha256(config["judgements"]["path"]),
        },
        {
            "source": str(frozen_path),
            "version": frozen.get("config_version", "v4"),
            "sha256": config["frozen_config"]["sha256"],
        },
        {
            "source": config["taxonomy"]["path"],
            "version": taxonomy["version"],
            "sha256": config["taxonomy"]["sha256"],
        },
    ]
    inputs.append(
        {
            "source": config["l1_normal_reference"]["path"],
            "version": config["l1_normal_reference"]["run_id"],
            "sha256": config["l1_normal_reference"]["sha256"],
        }
    )
    inputs += [
        {
            "source": frozen["inputs"][k]["path"],
            "version": frozen["inputs"][k]["version"],
            "sha256": v1.sha256(paths[k]),
        }
        for k in ("a02_parquet", "frame_channels", "episodes_jsonl")
    ]
    limitations = [
        "Departure flags describe differences from normal grasp attempts, not causes"
        " (failures are operator-induced).",
        "INDUCED_RELEASE is excluded from robot-side tables; recovery is grouped by failure state.",
        "L1 operator metrics are operator behaviour differences (descriptive, no threshold c,"
        " no inference) against the frozen L1 normal reference; not robot-side results.",
        "Primary results compare within the failure sessions (type vs type, first attempt vs"
        " regrasp); type-vs-normal and recovery-vs-normal tables are secondary and may mix"
        " session differences (세션 차이 혼재 가능).",
        "Types confined to or dominating one session are marked 세션과 구분 불가"
        " (type_by_source_dataset.csv).",
        "Channels without signal in the normal data (channel_exclusions) are not used:"
        " no VR metric, hand-closed signal without teleop.left_hand_joints[0].",
        "Holm families are per table (criterion x merge level x primary/sensitivity);"
        " sensitivity tables are labelled and corrected separately.",
        f"Groups with fewer than {min_n} episodes are case descriptions only.",
        f"Criterion B unjudgeable window: primary {window['primary']}, sensitivity "
        f"{window['sensitivity']}; late evaluation start in {len(late_b)} criterion-B segments.",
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
            "status": "PASS" if all(ok for _, ok, _ in tests) else "FAIL",
            "summary": (
                f"{len(failure_eps)} failure episodes, {len(segment_rows)} segment evaluations,"
                f" late evaluation start (criterion B) {len(late_b)}"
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
