"""Failure application on synthetic fixtures only (SYNTHETIC_FIXTURE)."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_reference_envelope import v3_config, v4_config, write_fixture

from g1_failure.application import apply as fa
from g1_failure.application import gate
from g1_failure.application import l1_reference as lr
from g1_failure.application import segments as sg
from g1_failure.application import stats as st
from g1_failure.phase import align as al
from g1_failure.reference import data
from g1_failure.taxonomy import review
from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]
TAXONOMY = ROOT / "configs" / "taxonomy" / "failure_mode.json"
TAX_SHA = hashlib.sha256(TAXONOMY.read_bytes()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def add_l1_channels(root):
    table = pq.read_table(root / "channels.parquet")
    n = table.num_rows
    rng = np.random.default_rng(3)
    smpl = np.cumsum(rng.normal(scale=0.01, size=(n, 63)), axis=0)
    vr = np.cumsum(rng.normal(scale=0.005, size=(n, 9)), axis=0)
    frame = table.column("frame_index").to_numpy()
    table = table.append_column("task_index", pa.array(np.where(frame < 360, 1, 2)))
    table = table.append_column(
        "smpl_pose", pa.FixedSizeListArray.from_arrays(pa.array(smpl.ravel()), 63)
    )
    table = table.append_column(
        "vr_3pt_position", pa.FixedSizeListArray.from_arrays(pa.array(vr.ravel()), 9)
    )
    pq.write_table(table, root / "channels.parquet")


def frozen_config(root, c_a=3.0, c_b=3.0):
    frozen = v4_config(root)
    a = dict(v3_config(root)["criteria"]["A-nobase"])
    b = dict(frozen["criteria"]["B-nobase"])
    parts = list(frozen["parts"])
    loo = {"part_false_alarm": {p: 0.1 for p in parts}, "any_part_false_alarm": 0.2}
    a |= {"c": {p: c_a for p in parts}, "loo_reference": loo}
    b |= {"c": {p: c_b for p in parts}, "loo_reference": loo, "unjudgeable_after_start_s": 0.3}
    frozen |= {"stage": "confirmation", "run_label": "fixture-confirmation"}
    frozen["criteria"] = {"A-nobase": a, "B-nobase": b}
    frozen.pop("selection")
    frozen["sensitivity"] = {}
    frozen["frozen_from"] = {
        "calibration_run_id": "fixture",
        "calibration_config_sha256": "0" * 64,
        "selected": {"A": "A-nobase", "B": "B-nobase"},
    }
    validate("envelope-config", frozen)
    return frozen


def judgement_row(episode, attempt, first, last, **codes):
    row = {c: "" for c in review.MERGED_COLUMNS}
    row |= {
        "episode_index": episode,
        "non_blind": "false",
        "log_frame_first": first,
        "log_frame_last": last,
        "time_first_s": first / 50,
        "time_last_s": last / 50,
        "clip_id": f"R-0000{episode:02d}",
        "attempt": attempt,
        "clip_frame_first": first - 50,
        "clip_frame_last": last - 50,
        "stage": "CLOSING",
        "manner": "EMPTY_CLOSE",
        "bag_position": "FLOOR",
        "hand_state": "OPEN",
        "posture": "KNEELING",
        "recovery": "REAPPROACH",
        "unresolved_codes": "",
        "evidence": "fixture",
        "confidence": "M",
        "rater": "fixture",
        "occlusion": "N",
        "reviewed_at": "2026-12-18",
        "taxonomy_sha256": TAX_SHA,
    }
    return row | codes


def write_judgements(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=review.MERGED_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


DEFAULT_ROWS = [
    # episode 13: first attempt closes (rise at frame 130) but the operator opens the hand
    judgement_row(13, 1, 120, 180, manner="INDUCED_RELEASE"),
    # episode 14: first attempt never closes, second attempt closes at 130
    judgement_row(14, 1, 100, 125, stage="APPROACH", manner="NO_REACH"),
    judgement_row(14, 2, 126, 180),
]


@pytest.fixture
def setup(tmp_path):
    write_fixture(tmp_path, multi=(3, 13, 14))
    add_l1_channels(tmp_path)
    (tmp_path / "frozen.json").write_text(json.dumps(frozen_config(tmp_path)))
    write_judgements(tmp_path / "judgements.csv", DEFAULT_ROWS)
    config = {
        "schema_version": "0.1.0",
        "analysis_id": "A03",
        "run_label": "fixture-application",
        "data_category": "SYNTHETIC_FIXTURE",
        "frozen_config": {
            "path": str(tmp_path / "frozen.json"),
            "sha256": sha(tmp_path / "frozen.json"),
        },
        "taxonomy": {"path": str(TAXONOMY), "sha256": TAX_SHA},
        "judgements": {"path": str(tmp_path / "judgements.csv"), "produced_by": "fixture"},
        "failure_range": [13, 14],
        "require_all_episodes": True,
        "roles": {"first_attempt": "A-nobase", "closure": "B-nobase"},
        "debounce_frames": 5,
        "bootstrap": {"resamples": 200, "seed": 1, "level": 0.95},
        "unjudgeable_window": {
            "primary": "actual_start",
            "sensitivity": "nominal_start",
            "rationale": "fixture",
        },
        "l1": {
            "smpl_lower_joints": [0, 1],
            "smpl_upper_joints": [2, 3],
            "vr_left_wrist_columns": [0, 3],
            "label": "조작자 행동 차이",
        },
        "holm": {
            "family": "one_table",
            "table_labels": {"primary": "주 결과", "sensitivity": "민감도"},
            "rationale": "fixture",
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    l1_run = lr.run(tmp_path / "config.json", tmp_path / "l1", ["l1-reference"], ROOT / "uv.lock")
    l1_path = tmp_path / "l1_normal_reference.json"
    l1_path.write_bytes((l1_run / "l1_normal_reference.json").read_bytes())
    config["l1_normal_reference"] = {
        "path": str(l1_path),
        "sha256": sha(l1_path),
        "run_id": l1_run.name,
        "rule": "fixture",
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path


def test_gate_refuses_missing_file(setup):
    with pytest.raises(gate.FailureDataLocked):
        gate.load_judgements(setup / "absent.csv", TAXONOMY, TAX_SHA, [13, 14], True)


def test_gate_refuses_wrong_taxonomy_incomplete_and_out_of_range(setup):
    with pytest.raises(gate.FailureDataLocked):
        gate.load_judgements(setup / "judgements.csv", TAXONOMY, "0" * 64, [13, 14], True)
    write_judgements(setup / "partial.csv", DEFAULT_ROWS[:1])
    with pytest.raises(gate.FailureDataLocked):
        gate.load_judgements(setup / "partial.csv", TAXONOMY, TAX_SHA, [13, 14], True)
    rows, episodes, _ = gate.load_judgements(
        setup / "partial.csv", TAXONOMY, TAX_SHA, [13, 14], False
    )
    assert episodes == [13]
    write_judgements(setup / "outside.csv", [judgement_row(5, 1, 120, 180)])
    with pytest.raises(gate.FailureDataLocked):
        gate.load_judgements(setup / "outside.csv", TAXONOMY, TAX_SHA, [13, 14], False)
    bad = [dict(DEFAULT_ROWS[0], manner="GRASPING")]
    write_judgements(setup / "invalid.csv", bad)
    with pytest.raises(gate.FailureDataLocked):
        gate.load_judgements(setup / "invalid.csv", TAXONOMY, TAX_SHA, [13, 13], False)


def test_run_refuses_without_judgements(setup):
    config = json.loads((setup / "config.json").read_text())
    config["judgements"]["path"] = str(setup / "missing.csv")
    (setup / "locked.json").write_text(json.dumps(config))
    with pytest.raises(gate.FailureDataLocked):
        fa.run(setup / "locked.json", setup / "out", ["failure-apply"], ROOT / "uv.lock")


def load(setup, episodes):
    meta = data.read_meta(setup / "episodes.jsonl")
    joints = json.loads((setup / "frozen.json").read_text())["joints"]
    return data.load_episodes(
        setup / "a02.parquet",
        setup / "channels.parquet",
        meta,
        episodes,
        joints,
        50,
        fa.L1_CHANNELS,
    )


def test_segmentation_attempts_regrasps_and_transitions(setup):
    rows, _, _ = gate.load_judgements(setup / "judgements.csv", TAXONOMY, TAX_SHA, [13, 14], True)
    episodes = load(setup, [13, 14])
    segs13, trans13 = sg.segment_episode(
        episodes[13], [r for r in rows if r["episode_index"] == 13], 5
    )
    assert [(s.segment_id, s.anchor_frame, s.release_frame) for s in segs13] == [
        ("attempt1", 130, 150),
        ("regrasp1", 200, None),
    ]
    assert [(t.first_frame, t.last_frame) for t in trans13] == [(181, 199)]
    segs14, trans14 = sg.segment_episode(
        episodes[14], [r for r in rows if r["episode_index"] == 14], 5
    )
    assert [(s.segment_id, s.has_closure) for s in segs14] == [
        ("attempt1", False),
        ("attempt2", True),
        ("regrasp1", True),
    ]
    assert sg.representative(segs14).segment_id == "attempt1"
    assert sg.state_before_recovery(segs14) == {
        "bag_position": "FLOOR",
        "hand_state": "OPEN",
        "posture": "KNEELING",
    }
    assert [(t.after, t.before) for t in trans14] == [("attempt2", "regrasp1")]


def test_align_at_excludes_post_release_and_respects_last_frame(setup):
    episode = load(setup, [13])[13]
    spec_b = json.loads((setup / "frozen.json").read_text())["criteria"]["B-nobase"]
    alignment = al.align_at(episode, spec_b, 130, 150, 50)
    assert (alignment.bins[150:] == -1).all() and (alignment.bins[100:150] >= 0).all()
    assert alignment.post_release[150:280].all()
    spec_a = json.loads((setup / "frozen.json").read_text())["criteria"]["A-nobase"]
    limited = al.align_at(episode, spec_a, 100, None, 50, last_frame=180)
    assert (limited.bins[181:] == -1).all() and (limited.bins[100:181] >= 0).all()


def test_group_rates_inference_and_case_description():
    rng = np.random.default_rng(0)
    episodes = list(range(8))
    codes = {
        e: {
            "stage": "CLOSING",
            "manner": "EMPTY_CLOSE" if e < 6 else "NO_REACH",
            "recovery": "REAPPROACH",
        }
        for e in episodes
    }
    flags = {e: {"arm": e % 2 == 0} for e in episodes}
    rows = st.group_rates(
        episodes,
        flags,
        codes,
        ["arm"],
        {"arm": 0.1},
        st.LEVELS["L1_stage_manner"],
        5,
        rng,
        500,
        0.95,
    )
    big = next(r for r in rows if r["group"] == "CLOSING|EMPTY_CLOSE")
    small = next(r for r in rows if r["group"] == "CLOSING|NO_REACH")
    assert big["analysis"] == "inference" and big["n_episodes"] == 6 and big["departures"] == 3
    assert (
        0 < big["binomial_p_greater"] < 0.05 and big["binomial_p_holm"] == big["binomial_p_greater"]
    )
    assert big["bootstrap_ci_low"] <= 0.5 <= big["bootstrap_ci_high"]
    assert small["analysis"] == "case_description" and small["binomial_p_greater"] is None
    assert st.holm([0.01, None, 0.04, 0.03]) == [0.03, None, 0.06, 0.06]


def test_coarse_maps_cover_taxonomy():
    taxonomy, _ = review.load_taxonomy(TAXONOMY)
    allowed = review.allowed_codes(taxonomy)
    assert set(st.STAGE_COARSE) == allowed["stage"]
    assert set(st.MANNER_COARSE) | {st.INDUCED} == allowed["manner"]


def test_end_to_end_application(setup):
    out = fa.run(setup / "config.json", setup / "out", ["failure-apply"], ROOT / "uv.lock")
    record = json.loads((out / "run.json").read_text())
    validate("run", record)
    assert all(t["status"] == "PASS" for t in record["tests"])
    segments = list(csv.DictReader((out / "segments.csv").open()))
    kinds = {(r["episode"], r["segment"], r["criterion"]) for r in segments}
    assert ("13", "attempt1", "A") in kinds and ("13", "attempt1", "B") in kinds
    assert ("14", "attempt1", "A") in kinds and ("14", "attempt1", "B") not in kinds
    assert ("14", "regrasp1", "B") in kinds
    table = list(csv.DictReader((out / "type_table_robot_side.csv").open()))
    assert table and all("13" not in r["episodes"].split(",") for r in table)
    induced = list(csv.DictReader((out / "induced_release_cases.csv").open()))
    assert [r["episode"] for r in induced] == ["13"]
    recovery = list(csv.DictReader((out / "recovery_by_failure_state.csv").open()))
    assert {"13", "14"} <= {e for r in recovery for e in r["episodes"].split(",")}
    l1 = list(csv.DictReader((out / "l1_operator_behaviour.csv").open()))
    assert l1 and all(r["layer"] == "조작자 행동 차이" for r in l1)
    assert all(
        r["l1_smpl_lower_activity_per_s_outside_normal_range"] in ("True", "False") for r in l1
    )
    for name, label in (
        ("type_table_robot_side.csv", "주 결과"),
        ("type_table_robot_side_nominal_start.csv", "민감도"),
        ("recovery_by_failure_state.csv", "주 결과"),
        ("recovery_by_failure_state_nominal_start.csv", "민감도"),
    ):
        rows = list(csv.DictReader((out / name).open()))
        assert rows and all(r["table"] == label for r in rows)
        families = {}
        for r in rows:
            families.setdefault(r["holm_family"], []).append(r)
        for members in families.values():
            tests = sum(r["binomial_p_greater"] != "" for r in members)
            assert all(int(r["holm_family_tests"]) == tests for r in members)
    summary = json.loads((out / "application_summary.json").read_text())
    assert summary["holm_families"]["type_table_sensitivity"]["table"] == "민감도"
    assert (out / "transitions.csv").read_text().count("\n") == 3


def test_unjudgeable_window_hides_immediate_departures(setup):
    (setup / "frozen.json").write_text(json.dumps(frozen_config(setup, c_a=0.001, c_b=0.001)))
    config = json.loads((setup / "config.json").read_text())
    config["frozen_config"]["sha256"] = sha(setup / "frozen.json")
    (setup / "config.json").write_text(json.dumps(config))
    out = fa.run(setup / "config.json", setup / "out", ["failure-apply"], ROOT / "uv.lock")
    rows = list(csv.DictReader((out / "segments.csv").open()))
    b_rows = [r for r in rows if r["criterion"] == "B"]
    # regrasp anchors (frame 200) have the full pre-window: hidden under both bases
    full = [r for r in b_rows if r["late_eval_start"] == "False"]
    assert full and all(
        r["legs_unjudgeable"] == "True" and r["legs_unjudgeable_nominal_start"] == "True"
        for r in full
    )
    # attempt anchors (frame 130): evaluation actually starts at -0.6 s. The primary basis
    # (actual start) hides the immediate departure; the nominal basis (-1.0 s) does not.
    late = [r for r in b_rows if r["late_eval_start"] == "True"]
    assert late and all(r["actual_eval_start_s"] == "-0.6" for r in late)
    assert all(r["legs_departed"] == "False" and r["legs_unjudgeable"] == "True" for r in late)
    assert all(r["legs_departed_nominal_start"] == "True" for r in late)
    summary = json.loads((out / "application_summary.json").read_text())
    assert summary["late_eval_start_attempts_criterion_B"] == len(late)
    assert (out / "type_table_robot_side_nominal_start.csv").exists()
    a_rows = [r for r in rows if r["criterion"] == "A"]
    assert all(r["legs_departed"] == "True" for r in a_rows)


def test_frozen_config_sha_is_enforced(setup):
    config = json.loads((setup / "config.json").read_text())
    config["frozen_config"]["sha256"] = "1" * 64
    (setup / "bad.json").write_text(json.dumps(config))
    with pytest.raises(ValueError):
        fa.run(setup / "bad.json", setup / "out", ["failure-apply"], ROOT / "uv.lock")


def test_l1_normal_range_and_compare():
    values = {e: {"m": v} for e, v in zip(range(1, 6), [1.0, 1.0, 2.0, 1.0, 1.0], strict=True)}
    values[9] = {"m": 50.0}  # not a reference episode: ignored
    ranges = lr.normal_range(values, [1, 2, 3, 4, 5], 95)
    m = ranges["m"]
    assert m["reference_median"] == 1.0 and m["reference_episodes"] == 5
    logs = [0.0, 0.0, np.log(2.0), 0.0, 0.0]
    assert m["loo_abs_log_ratio_percentile"] == pytest.approx(np.percentile(logs, 95))
    assert m["ratio_high"] == pytest.approx(1 / m["ratio_low"])
    assert lr.compare(4.0, m) == (4.0, True)
    assert lr.compare(1.1, m) == (pytest.approx(1.1), False)
    assert lr.compare(None, m) == (None, None)


def test_l1_reference_reads_normal_episodes_only(setup):
    config = json.loads((setup / "config.json").read_text())
    frozen = json.loads(Path(config["l1_normal_reference"]["path"]).read_text())
    assert frozen["label"] == "조작자 행동 차이" and set(frozen["criteria"]) == {"A", "B"}
    assert not {13, 14} & set(frozen["reference_episodes"] + frozen["confirm_episodes"])
    run_dir = setup / "l1" / "A03" / config["l1_normal_reference"]["run_id"]
    record = json.loads((run_dir / "run.json").read_text())
    validate("run", record)
    assert all(t["status"] == "PASS" for t in record["tests"])


def test_application_requires_matching_frozen_l1(setup):
    config = json.loads((setup / "config.json").read_text())
    missing = {k: v for k, v in config.items() if k != "l1_normal_reference"}
    bad_sha = config | {"l1_normal_reference": config["l1_normal_reference"] | {"sha256": "1" * 64}}
    bad_def = config | {"l1": config["l1"] | {"smpl_lower_joints": [0]}}
    for name, variant in (("missing", missing), ("sha", bad_sha), ("def", bad_def)):
        (setup / f"{name}.json").write_text(json.dumps(variant))
        with pytest.raises(ValueError):
            fa.run(setup / f"{name}.json", setup / "out", ["failure-apply"], ROOT / "uv.lock")


def test_l1_metric_without_signal_is_recorded_not_dropped():
    values = {e: {"m": 0.0, "n": 1.0 + e / 10} for e in range(1, 6)}
    ranges = lr.normal_range(values, [1, 2, 3, 4, 5], 95)
    assert ranges["m"]["status"] == "undefined_no_signal_in_reference"
    assert ranges["m"]["reference_episodes_with_value"] == 5
    assert ranges["m"]["loo_abs_log_ratio_percentile"] is None
    assert ranges["n"]["status"] == "defined"
    assert lr.compare(0.5, ranges["m"]) == (None, None)
