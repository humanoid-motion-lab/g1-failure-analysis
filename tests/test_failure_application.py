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


FIXTURE_SOURCES = [
    {"dataset": "fixture_normal", "first": 0, "last": 12},
    {"dataset": "fixture_fail_a", "first": 13, "last": 13},
    {"dataset": "fixture_fail_b", "first": 14, "last": 14},
]
FIXTURE_NO_SIGNAL = {"teleop.left_hand_joints": [0], "teleop.vr_3pt_position": list(range(9))}


def write_raw_fixture(root, episodes=range(13), frames=50):
    """Raw per-episode parquet files (normal episodes only) and meta/info.json."""
    rng = np.random.default_rng(5)
    folder = root / "data" / "chunk-000"
    folder.mkdir(parents=True, exist_ok=True)
    for e in episodes:
        hand = rng.normal(size=(frames, 7))
        hand[:, 0] = 0.0
        columns = {
            "episode_index": pa.array([e] * frames),
            "teleop.left_hand_joints": hand.tolist(),
            "teleop.vr_3pt_position": np.zeros((frames, 9)).tolist(),
            "observation.state": rng.normal(size=(frames, 3)).tolist(),
        }
        pq.write_table(pa.table(columns), folder / f"episode_{e:06d}.parquet")
    (root / "meta").mkdir(exist_ok=True)
    info = {
        "features": {"observation.state": {"names": ["a", "b", "c"]}},
        "merged_from": [
            {"dataset": r["dataset"], "new_range": [r["first"], r["last"]]} for r in FIXTURE_SOURCES
        ],
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))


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
    write_raw_fixture(tmp_path)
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
            "label": "조작자 행동 차이",
        },
        "holm": {"family": "one_table", "rationale": "fixture"},
        "channel_exclusions": {
            "no_signal_in_normal": FIXTURE_NO_SIGNAL,
            "hand_command_elements": [1, 2, 3, 4, 5, 6],
            "used_by_analysis": [],
            "rationale": "fixture",
        },
        "source_datasets": {"source": "fixture", "ranges": FIXTURE_SOURCES},
        "analysis_design": {
            "primary": {
                "label": "주 결과",
                "comparisons": ["type_vs_type", "first_attempt_vs_regrasp"],
                "description": "fixture",
            },
            "secondary": {
                "label": "보조 결과",
                "comparisons": ["type_vs_normal", "recovery_vs_normal"],
                "description": "fixture",
                "session_note": "세션 차이 혼재 가능",
            },
            "sensitivity_suffix": " · 민감도",
            "session_confound": {
                "label": "세션과 구분 불가",
                "single_session": True,
                "type_share_of_session_min": 0.8,
                "session_share_of_type_min": 0.8,
                "rationale": "fixture",
            },
        },
        "type_comparison": {
            "statistic": "between_group_dispersion",
            "test": "episode_label_permutation",
            "sensitivity": "session_stratified_permutation",
            "resamples": 200,
            "seed": 1,
            "min_groups": 2,
            "group_min_n": "taxonomy_min_n_for_inference",
        },
        "first_vs_regrasp": {
            "criterion": "B",
            "segment": "regrasp1",
            "test": "paired_sign_flip_two_sided",
            "resamples": 200,
            "seed": 1,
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
    assert not any(k.startswith("l1_vr") for k in l1[0])
    for name, label in (
        ("type_table_robot_side.csv", "보조 결과"),
        ("type_table_robot_side_nominal_start.csv", "보조 결과 · 민감도"),
        ("recovery_by_failure_state.csv", "보조 결과"),
        ("recovery_by_failure_state_nominal_start.csv", "보조 결과 · 민감도"),
        ("first_vs_regrasp.csv", "주 결과"),
        ("first_vs_regrasp_nominal_start.csv", "주 결과 · 민감도"),
    ):
        rows = list(csv.DictReader((out / name).open()))
        assert rows and all(r["table"] == label for r in rows), name
        if label.startswith("보조"):
            assert all(r["session_note"] == "세션 차이 혼재 가능" for r in rows)
        families = {}
        for r in rows:
            families.setdefault(r["holm_family"], []).append(r)
        p_key = (
            "sign_flip_p" if "regrasp" in name and "recovery" not in name else "binomial_p_greater"
        )
        for members in families.values():
            tests = sum(r[p_key] != "" for r in members)
            assert all(int(r["holm_family_tests"]) == tests for r in members)
    compare = list(csv.DictReader((out / "type_comparison.csv").open()))
    assert {r["table"] for r in compare} == {"주 결과", "주 결과 · 민감도"}
    assert {r["permutation"] for r in compare} == {"unstratified", "session_stratified"}
    assert all(
        r["table"] == "주 결과 · 민감도" for r in compare if r["permutation"] != "unstratified"
    )
    for name in (
        "segments.csv",
        "transitions.csv",
        "episodes.csv",
        "induced_release_cases.csv",
        "l1_operator_behaviour.csv",
        "type_comparison.csv",
    ):
        rows = list(csv.DictReader((out / name).open()))
        assert rows and all(r["source_dataset"] for r in rows), name
    crosstab = list(csv.DictReader((out / "type_by_source_dataset.csv").open()))
    # each fixture failure type sits in one session only -> indistinguishable from session
    assert crosstab and all(r["session_indistinguishable"] == "True" for r in crosstab)
    assert all(r["label"] == "세션과 구분 불가" for r in crosstab)
    summary = json.loads((out / "application_summary.json").read_text())
    assert summary["source_datasets"]["episodes"] == {
        "13": "fixture_fail_a",
        "14": "fixture_fail_b",
    }
    assert any("type_vs_type" in k for k in summary["holm_families"]["type_vs_type"])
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


def test_session_crosstab_flags():
    codes = {
        e: {"stage": "CLOSING", "manner": m, "recovery": "REAPPROACH"}
        for e, m in zip(range(10), ["EMPTY_CLOSE"] * 5 + ["SLIP_OR_DROP"] * 5, strict=True)
    }
    source = {e: "s1" if e < 4 else "s2" for e in range(10)}
    rules = {"type_share_of_session_min": 0.8, "session_share_of_type_min": 0.8}
    rows = {
        r["group"]: r
        for r in st.session_crosstab(
            list(range(10)), codes, st.LEVELS["L1_stage_manner"], source, rules
        )
    }
    empty, slip = rows["CLOSING|EMPTY_CLOSE"], rows["CLOSING|SLIP_OR_DROP"]
    # EMPTY_CLOSE: 4 of 4 in s1 (100% of s1) and 4 of 5 from s1 (80%)
    assert (
        empty["session_indistinguishable_reasons"] == "type_share_of_session,session_share_of_type"
    )
    # SLIP_OR_DROP: all in s2 -> single session; 5 of 6 in s2 (83%)
    assert slip["session_indistinguishable_reasons"].startswith("single_session")
    source = {e: "s1" if e % 2 else "s2" for e in range(10)}
    rows = st.session_crosstab(list(range(10)), codes, st.LEVELS["L1_stage_manner"], source, rules)
    assert not any(r["session_indistinguishable"] for r in rows)


def test_type_comparison_permutation():
    eps = list(range(20))
    codes = {
        e: {
            "stage": "CLOSING",
            "manner": "EMPTY_CLOSE" if e < 10 else "SLIP_OR_DROP",
            "recovery": "REAPPROACH",
        }
        for e in eps
    }
    codes[19] = codes[19] | {"manner": "NO_REACH", "stage": "APPROACH"}  # n=1: below min_n
    flags = {e: {"legs": e < 10, "arms": e % 2 == 0} for e in eps}
    source = {e: "s1" if e % 2 else "s2" for e in eps}
    rows = st.type_comparison(
        eps,
        flags,
        codes,
        ["legs", "arms"],
        st.LEVELS["L1_stage_manner"],
        5,
        source,
        {},
        np.random.default_rng(0),
        2000,
        False,
    )
    legs, arms = rows
    assert legs["n_groups"] == 2 and legs["n_episodes"] == 19
    assert legs["groups_below_min_n"] == "APPROACH|NO_REACH:1"
    assert legs["permutation_p"] < 0.01 and arms["permutation_p"] > 0.2
    assert legs["holm_family_tests"] == 2
    assert legs["permutation_p_holm"] == pytest.approx(min(1, 2 * legs["permutation_p"]))
    strat = st.type_comparison(
        eps,
        flags,
        codes,
        ["legs"],
        st.LEVELS["L1_stage_manner"],
        5,
        source,
        {},
        np.random.default_rng(0),
        2000,
        True,
    )[0]
    assert strat["permutation"] == "session_stratified" and strat["permutation_p"] < 0.01
    one = st.type_comparison(
        eps[:10],
        flags,
        codes,
        ["legs"],
        st.LEVELS["L1_stage_manner"],
        5,
        source,
        {},
        np.random.default_rng(0),
        200,
        False,
    )[0]
    assert one["analysis"] == "case_description" and one["permutation_p"] is None


def test_first_vs_regrasp_sign_flip():
    pairs = {e: ({"legs": True, "arms": e < 3}, {"legs": False, "arms": e < 3}) for e in range(8)}
    source = {e: "s1" for e in range(8)}
    legs, arms = st.first_vs_regrasp(
        pairs, ["legs", "arms"], 5, source, np.random.default_rng(0), 4000
    )
    assert legs["first_only"] == 8 and legs["sign_flip_p"] < 0.02
    assert arms["first_only"] == arms["regrasp_only"] == 0 and arms["sign_flip_p"] == 1.0
    few = st.first_vs_regrasp({0: pairs[0]}, ["legs"], 5, source, np.random.default_rng(0), 100)
    assert few[0]["sign_flip_p"] is None


def test_channel_audit_and_source_check(setup):
    from g1_failure.reference import channel_audit as ca

    rows, files = ca.audit_raw(setup, range(13))
    assert ca.no_signal(rows) == FIXTURE_NO_SIGNAL and len(files) == 13
    assert {r["element_name"] for r in rows if r["channel"] == "observation.state"} == {
        "a",
        "b",
        "c",
    }
    config = json.loads((setup / "config.json").read_text())
    assert fa.source_datasets(config, setup / "episodes.jsonl", [13, 14]) == {
        13: "fixture_fail_a",
        14: "fixture_fail_b",
    }
    config["source_datasets"]["ranges"][1]["last"] = 14
    with pytest.raises(ValueError):
        fa.source_datasets(config, setup / "episodes.jsonl", [13, 14])
    config = json.loads((setup / "config.json").read_text())
    config["channel_exclusions"]["no_signal_in_normal"] = {"teleop.vr_3pt_position": [0]}
    (setup / "excl.json").write_text(json.dumps(config))
    with pytest.raises(ValueError):
        fa.run(setup / "excl.json", setup / "out", ["failure-apply"], ROOT / "uv.lock")
