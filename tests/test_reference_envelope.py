"""T1-1/T1-2 tests on synthetic fixtures (SYNTHETIC_FIXTURE only)."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from jsonschema import ValidationError

from g1_failure.phase import align as al
from g1_failure.phase import envelope as ev
from g1_failure.reference import calibrate, data
from g1_failure.reference import split as sp
from g1_failure.tracking import deviation as dv
from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]
JOINTS = ["leg_a", "leg_b", "waist_pitch_joint", "arm_a", "hand_a", "hand_b"]
FPS = 50


def split_record(**changes):
    record = {
        "schema_version": "0.1.0",
        "split_id": "fixture",
        "version": "v1",
        "dataset": {"id": "fixture", "revision": "fixture"},
        "confirm": [0],
        "reference": list(range(1, 13)),
        "forbidden_range": [13, 14],
        "flags": {"3": ["multi_close_edge"]},
        "notes": ["synthetic"],
    }
    return record | changes


def episode_arrays(episode, rng, frames=400, pick=(100, 360), close_at=200, extra_close=None):
    t = np.arange(frames)
    base = np.sin(2 * np.pi * t / 200)[:, None] * np.array([0.3, 0.2, 0.1, 0.4, 0.0, 0.0])
    position = base + rng.normal(scale=0.02, size=(frames, len(JOINTS)))
    target = position + 0.05 + rng.normal(scale=0.01, size=position.shape)
    closed = t >= close_at
    if extra_close is not None:
        closed[extra_close[0] : extra_close[1]] = True
    mode = np.where(t < pick[1], 1, 3)
    return t, position, target, closed, mode


def write_fixture(root, episodes=range(15), multi=(3,)):
    rng = np.random.default_rng(0)
    series, channels, meta = [], [], []
    for episode in episodes:
        extra = (130, 150) if episode in multi else None
        t, position, target, closed, mode = episode_arrays(episode, rng, extra_close=extra)
        for j, joint in enumerate(JOINTS):
            for frame in t:
                series.append(
                    (str(episode), frame / FPS, joint, position[frame, j], target[frame, j])
                )
        hand = np.where(closed[:, None], 1.0, 0.0) * np.ones((1, 7))
        exceeds = np.zeros((len(t), len(JOINTS)), dtype=bool)
        exceeds[:, 2] = t % 7 == 0
        channels.append(
            pa.table(
                {
                    "episode_index": pa.array(np.full(len(t), episode)),
                    "frame_index": pa.array(t),
                    "stream_mode": pa.array(mode, type=pa.int32()),
                    "left_hand_command": pa.FixedSizeListArray.from_arrays(
                        pa.array(hand.ravel()), 7
                    ),
                    "exceeds_urdf": pa.FixedSizeListArray.from_arrays(
                        pa.array(exceeds.ravel()), len(JOINTS)
                    ),
                }
            )
        )
        meta.append(
            {"episode_index": episode, "length": len(t), "phase_boundaries_s": [2.0, 7.2, 7.6, 7.9]}
        )
    columns = list(zip(*series, strict=True))
    pq.write_table(
        pa.table(
            {
                "episode_id": pa.array(columns[0]),
                "timestamp_s": pa.array(columns[1]),
                "joint_id": pa.array(columns[2]),
                "position_rad": pa.array(columns[3]),
                "target_rad": pa.array(columns[4]),
            }
        ),
        root / "a02.parquet",
    )
    pq.write_table(pa.concat_tables(channels), root / "channels.parquet")
    (root / "episodes.jsonl").write_text("\n".join(json.dumps(m) for m in meta) + "\n")
    (root / "split.json").write_text(json.dumps(split_record()))


def fixture_config(root):
    criterion = {
        "bin_frames": 10,
        "coverage_min": 0.8,
        "min_reference": 5,
        "quantiles": [0.05, 0.95],
        "smoothing": "none",
        "k_candidates": [5, 10, 25, 50, 200],
        "k": None,
    }
    return {
        "schema_version": "0.1.0",
        "analysis_id": "A03",
        "run_label": "fixture",
        "stage": "calibration",
        "data_category": "SYNTHETIC_FIXTURE",
        "split_path": str(root / "split.json"),
        "inputs": {
            "a02_parquet": {"path": str(root / "a02.parquet"), "version": "fixture"},
            "frame_channels": {"path": str(root / "channels.parquet"), "version": "fixture"},
            "episodes_jsonl": {"path": str(root / "episodes.jsonl"), "version": "fixture"},
        },
        "fps": FPS,
        "joints": JOINTS,
        "parts": {"legs": ["leg_a", "leg_b"], "waist": ["waist_pitch_joint"], "arm": ["arm_a"]},
        "excluded_joints": ["hand_a", "hand_b"],
        "separated_joints": ["waist_pitch_joint"],
        "criteria": {
            "A": criterion
            | {
                "label": "A",
                "use": "first attempt",
                "anchor": "pick_start",
                "window_s": [0.0, 12.0],
            },
            "B": criterion
            | {
                "label": "B",
                "use": "attempts",
                "anchor": "close_edge",
                "edge_rule": "longest",
                "debounce_frames": 5,
                "signal_role": "alignment_only",
                "signal_role_note": "alignment only",
                "window_s": [1.0, 3.0],
            },
        },
        "calibration": {"alpha": 0.1, "stability_threshold": 0.2, "confirm_stop_count": 3},
        "tracking": {"stream_mode": 1, "mad_floor_rad": 0.001, "normal_range_percentile": 95},
        "sensitivity": {"exclude_flag": {"B": "multi_close_edge"}},
    }


@pytest.fixture
def fixture(tmp_path):
    write_fixture(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(fixture_config(tmp_path)))
    return tmp_path


def test_repository_configs_validate():
    validate("envelope-config", json.loads((ROOT / "configs/t1_1_envelope.json").read_text()))
    split = sp.load_split(ROOT / "configs/reference_split.json")
    assert len(split["reference"]) == 72 and len(split["confirm"]) == 9
    assert sp.flagged(split, "multi_close_edge") == [6, 7, 24, 32, 53, 56, 73, 76]


@pytest.mark.parametrize(
    "changes",
    [{"confirm": [0, 1]}, {"reference": list(range(1, 14))}, {"reference": list(range(1, 12))}],
)
def test_split_rejects_overlap_forbidden_and_gaps(tmp_path, changes):
    path = tmp_path / "split.json"
    path.write_text(json.dumps(split_record(**changes)))
    with pytest.raises(ValidationError):
        sp.load_split(path)


def test_guard_refuses_forbidden_and_confirm(tmp_path):
    split = split_record()
    with pytest.raises(sp.ForbiddenEpisodeError):
        sp.require_allowed([1, 13], split, ["reference"])
    with pytest.raises(sp.ForbiddenEpisodeError):
        sp.require_allowed([0, 1], split, ["reference"])
    assert sp.require_allowed([2, 1], split, ["reference"]) == [1, 2]


def test_loader_reads_only_requested_episodes(fixture):
    meta = data.read_meta(fixture / "episodes.jsonl")
    loaded = data.load_episodes(
        fixture / "a02.parquet", fixture / "channels.parquet", meta, [2, 5], JOINTS, FPS
    )
    assert sorted(loaded) == [2, 5]
    assert loaded[2].position.shape == (400, len(JOINTS))
    assert (loaded[2].pick_start, loaded[2].pick_end) == (100, 360)


def test_envelope_recovers_known_quantiles():
    rng = np.random.default_rng(1)
    per_episode = {e: {0: rng.normal(size=(400, 2))} for e in range(50)}
    env = ev.build(per_episode, list(range(50)), [0.05, 0.95], 0.8, 5)
    np.testing.assert_allclose(env[0]["low"], -1.645, atol=0.05)
    np.testing.assert_allclose(env[0]["high"], 1.645, atol=0.05)
    np.testing.assert_allclose(env[0]["median"], 0.0, atol=0.03)


def test_coverage_truncation():
    per_episode = {e: {b: np.zeros((10, 1)) for b in range(3 if e < 8 else 5)} for e in range(10)}
    env = ev.build(per_episode, list(range(10)), [0.05, 0.95], 0.8, 1)
    assert ev.defined_prefix(env) == {0, 1, 2}


def test_longest_run_respects_unevaluated_breaks():
    flags = np.array([[1], [1], [1], [0], [1], [1]], dtype=bool)
    evaluated = np.array([True, True, True, True, True, True])
    assert ev.longest_run(flags, evaluated).tolist() == [3]
    evaluated[1] = False
    assert ev.longest_run(flags, evaluated).tolist() == [2]


def test_debounce_closures_and_longest_rule():
    closed = np.array([0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1], dtype=bool)
    merged = al.debounce(closed, 3)
    assert al.closures(merged) == [(1, 6), (11, 18)]
    frame = np.arange(len(closed))
    # pick phase ends at 12: the long closure starts inside and lasts beyond the boundary
    assert al.select_closure(al.closures(merged), frame, 0, 12, "longest") == ((11, 18), 2)
    assert al.select_closure(al.closures(merged), frame, 0, 12, "first") == ((1, 6), 2)


def test_alignment_marks_post_release_and_pick_mask():
    episode = data.Episode(
        episode=1,
        frame=np.arange(300),
        position=np.zeros((300, 2)),
        target=np.zeros((300, 2)),
        stream_mode=np.ones(300, dtype=int),
        hand_closed=(np.arange(300) >= 120) & (np.arange(300) < 180),
        exceeds_urdf=np.zeros((300, 2), dtype=bool),
        pick_start=100,
        pick_end=250,
    )
    spec = {
        "anchor": "close_edge",
        "edge_rule": "longest",
        "debounce_frames": 5,
        "window_s": [1.0, 3.0],
        "bin_frames": 10,
    }
    result = al.align(episode, spec, FPS)
    assert result.anchor_frame == 120
    assert result.post_release[180:270].all() and not result.post_release[:180].any()
    assert (result.bins[180:] == -1).all() and (result.bins[:100] == -1).all()
    assert result.bins[100] == 3 and result.bins[70] == -1  # 70..99 is before the pick phase
    spec_a = {"anchor": "pick_start", "window_s": [0.0, 12.0], "bin_frames": 10}
    assert al.align(episode, spec_a, FPS).bins[250:].max() == -1


def test_progress_is_linear_identity():
    frame = np.arange(100, 200)
    np.testing.assert_allclose(al.progress(frame, 100, 200), np.arange(100) / 100)


def test_tracking_offset_and_mad_floor():
    rng = np.random.default_rng(2)
    per_episode = {e: {0: rng.normal(scale=0.01, size=(200, 1))} for e in range(40)}
    stats = dv.reference_stats(per_episode, list(range(40)), 5)
    held = np.full((50, 1), 0.03)
    z = dv.robust_z(held, np.zeros(50, dtype=int), stats, {0}, 1e-6)
    np.testing.assert_allclose(np.median(z), 3.0, rtol=0.1)
    flat = {e: {0: np.zeros((10, 1))} for e in range(5)}
    zf = dv.robust_z(
        np.full((3, 1), 0.002),
        np.zeros(3, dtype=int),
        dv.reference_stats(flat, list(range(5)), 1),
        {0},
        1e-3,
    )
    np.testing.assert_allclose(zf, 2.0)


def test_calibration_run_end_to_end(fixture):
    out = calibrate.run(
        fixture / "config.json", fixture / "outputs", ["envelope-calibrate"], ROOT / "uv.lock"
    )
    record = json.loads((out / "run.json").read_text())
    validate("run", record)
    tests = {t["name"]: t for t in record["tests"]}
    assert tests["loaded-episodes-within-split"]["status"] == "PASS"
    assert json.loads((out / "episodes_read.json").read_text()) == list(range(1, 13))
    assert tests["no-hand-signal-in-comparison-outputs"]["status"] == "PASS"
    summary = json.loads((out / "calibration_summary.json").read_text())
    assert summary["B"]["anchors_missing"] == [] and summary["B"]["post_release_episodes"] == []
    sens = (out / "sensitivity_exclude_flag.csv").read_text()
    assert "multi_close_edge_excluded" in sens


def test_calibration_does_not_depend_on_hash_seed(fixture, tmp_path):
    code = textwrap.dedent(
        f"""
        import hashlib
        from pathlib import Path
        from g1_failure.reference import calibrate
        out = calibrate.run(Path({str(fixture / "config.json")!r}), Path.cwd() / "out",
                            ["envelope-calibrate"], Path({str(ROOT / "uv.lock")!r}))
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name != "run.json":
                print(p.relative_to(out), hashlib.sha256(p.read_bytes()).hexdigest())
        """
    )
    outputs = []
    for seed in ("0", "777"):
        work = tmp_path / f"w{seed}"
        work.mkdir()
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=work,
            env=os.environ | {"PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1] and outputs[0].count("\n") > 10


# --- departure rule v2 -------------------------------------------------------------

from g1_failure.phase import departure as dp  # noqa: E402
from g1_failure.reference import calibrate_v2  # noqa: E402


def v2_config(root):
    config = fixture_config(root)
    config |= {"rule_version": "v2", "config_version": "v2", "run_label": "fixture-v2"}
    config["departure_time"] = "first run of >= k frames above c"
    for name, baseline in (("A", [0.0, 0.5]), ("B", [-1.0, -0.5])):
        spec = config["criteria"][name]
        spec.pop("k_candidates")
        spec.pop("k")
        spec |= {
            "rule": "v2_baseline_part_rms",
            "baseline_s": baseline,
            "k_frames": 10,
            "c_grid": [round(1 + 0.5 * i, 1) for i in range(40)],
            "c": None,
        }
    return config


def test_baseline_correction_removes_offset_and_marks_frames():
    rel = np.arange(-50, 150)
    values = np.column_stack([np.full(200, 0.7), np.linspace(0, 1, 200)])
    usable = np.ones(200, dtype=bool)
    corrected, mask = dp.baseline_correct(values, rel, usable, (-50, -25))
    assert mask.sum() == 25 and mask[:25].all()
    np.testing.assert_allclose(corrected[mask].mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(corrected[:, 0], 0.0, atol=1e-12)
    assert dp.baseline_correct(values, rel, np.zeros(200, dtype=bool), (-50, -25))[0] is None


def test_part_rms_combines_joints_and_ignores_nan():
    z = np.array([[3.0, 4.0, 1.0], [np.nan, np.nan, 2.0]])
    rms = dp.part_rms(z, {"two": [0, 1], "one": [2]})
    np.testing.assert_allclose(rms[0], [np.sqrt(12.5), 1.0])
    assert np.isnan(rms[1, 0]) and rms[1, 1] == 2.0


def test_departure_requires_k_consecutive_frames():
    score = np.array([0, 5, 5, 0, 5, 5, 5, 5, np.nan, 5, 5, 5], dtype=float)
    assert dp.runs_above(score, 4) == [(1, 2), (4, 4), (9, 3)]
    assert dp.departure(score, 4, 4) == (True, 4, 1)
    assert dp.departure(score, 4, 5) == (False, None, 1)


def test_threshold_calibration_picks_smallest_c_per_part():
    scores = {}
    for e in range(10):
        series = np.zeros((60, 2))
        series[20:40, 0] = e + 1  # part 0: 20-frame run at level e+1
        series[20:25, 1] = 100  # part 1: run too short to count
        scores[e] = series
    table, chosen = dp.calibrate_thresholds(scores, ["p0", "p1"], [1, 5, 9, 10], 10, 0.1)
    assert chosen == {"p0": 9, "p1": 1}
    assert next(r for r in table if r["c"] == 5)["p0_false_alarm"] == 0.5
    assert dp.any_part_false_alarm(scores, ["p0", "p1"], chosen, 10) == 0.1
    assert dp.calibrate_thresholds(scores, ["p0"], [1, 5], 10, 0.1)[1] == {"p0": None}


def test_v2_calibration_run_end_to_end(fixture):
    (fixture / "config_v2.json").write_text(json.dumps(v2_config(fixture)))
    validate("envelope-config", json.loads((ROOT / "configs/t1_1_envelope_v2.json").read_text()))
    out = calibrate_v2.run(
        fixture / "config_v2.json", fixture / "out", ["envelope-calibrate"], ROOT / "uv.lock"
    )
    record = json.loads((out / "run.json").read_text())
    validate("run", record)
    tests = {t["name"]: t["status"] for t in record["tests"]}
    assert tests["loaded-episodes-within-split"] == "PASS"
    assert tests["no-hand-signal-in-comparison-outputs"] == "PASS"
    assert tests["criterion-B-anchors-and-baseline"] == "PASS"
    for name in ("A", "B"):
        folder = out / f"criterion_{name}"
        for file in (
            "c_candidates.csv",
            "loo_departures.csv",
            "longest_run_before_after.csv",
            "stability.csv",
        ):
            assert (folder / file).exists(), file
        assert (folder / "preserved" / "tracking_normal_range.csv").exists()
        assert (
            "joint_out_rate:leg_a"
            in (folder / "preserved" / "loo_runs.csv").read_text().splitlines()[0]
        )
    top = (out / "criterion_B" / "multi_edge_top_diff.csv").read_text()
    assert "baseline_corrected" in top and "raw" in top


def test_v2_calibration_does_not_depend_on_hash_seed(fixture, tmp_path):
    (fixture / "config_v2.json").write_text(json.dumps(v2_config(fixture)))
    code = textwrap.dedent(
        f"""
        import hashlib
        from pathlib import Path
        from g1_failure.reference import calibrate_v2
        out = calibrate_v2.run(Path({str(fixture / "config_v2.json")!r}), Path.cwd() / "out",
                               ["envelope-calibrate"], Path({str(ROOT / "uv.lock")!r}))
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name != "run.json":
                print(p.relative_to(out), hashlib.sha256(p.read_bytes()).hexdigest())
        """
    )
    outputs = []
    for seed in ("0", "31337"):
        work = tmp_path / f"v2-{seed}"
        work.mkdir()
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=work,
            env=os.environ | {"PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1] and outputs[0].count("\n") > 20


# --- v3 variants, selection and freezing -------------------------------------------


def v3_config(root):
    config = v2_config(root)
    config |= {"rule_version": "v3", "config_version": "v3", "run_label": "fixture-v3-calibration"}
    a, b = config["criteria"]["A"], config["criteria"]["B"]
    config["criteria"] = {
        "A-base": a | {"family": "A"},
        "A-nobase": a | {"family": "A", "baseline_s": None},
        "B-guard": b | {"family": "B", "guard_s": [-0.5, -0.3]},
        "B-short": b | {"family": "B", "baseline_s": [-1.0, -0.8]},
    }
    config["selection"] = {
        "A": {
            "rule": "prefer_first_with_all_parts",
            "variants": ["A-nobase", "A-base"],
            "fallback": "A-base",
        },
        "B": {
            "rule": "lowest_any_part",
            "variants": ["B-guard", "B-short"],
            "tie_tolerance": 0.02,
            "early_window_s": [-0.5, 0.5],
            "final_tie": "B-guard",
        },
    }
    config["calibration"] |= {"confirm_stop_count": 4, "confirm_stop_scope": "per_part"}
    config["sensitivity"]["exclude_flag"] = {
        "B-guard": "multi_close_edge",
        "B-short": "multi_close_edge",
    }
    return config


def summary_stub(complete, any_part=0.2, early=0.1):
    return {
        "all_parts_have_c": complete,
        "any_part_false_alarm": any_part,
        "pooled_fraction_in_early_window": early,
    }


@pytest.mark.parametrize(
    "summaries, expected",
    [
        ({"A-nobase": summary_stub(True), "A-base": summary_stub(True)}, "A-nobase"),
        ({"A-nobase": summary_stub(False), "A-base": summary_stub(True)}, "A-base"),
        ({"A-nobase": summary_stub(False), "A-base": summary_stub(False)}, None),
    ],
)
def test_selection_family_a(tmp_path, summaries, expected):
    config = v3_config(tmp_path)
    config["selection"] = {"A": config["selection"]["A"]}
    assert calibrate_v2.select_variants(config, summaries)["A"]["chosen"] == expected


@pytest.mark.parametrize(
    "guard, short, expected",
    [
        (summary_stub(True, 0.30), summary_stub(True, 0.20), "B-short"),  # clear any-part winner
        (
            summary_stub(True, 0.21, 0.4),
            summary_stub(True, 0.20, 0.1),
            "B-short",
        ),  # tie -> early share
        (
            summary_stub(True, 0.20, 0.1),
            summary_stub(True, 0.21, 0.1),
            "B-guard",
        ),  # full tie -> final
        (summary_stub(False), summary_stub(True, 0.9), "B-short"),  # only one complete
        (summary_stub(False), summary_stub(False), None),
    ],
)
def test_selection_family_b(tmp_path, guard, short, expected):
    config = v3_config(tmp_path)
    config["selection"] = {"B": config["selection"]["B"]}
    chosen = calibrate_v2.select_variants(config, {"B-guard": guard, "B-short": short})["B"][
        "chosen"
    ]
    assert chosen == expected


def test_no_baseline_and_guard_windows(fixture):
    config = v3_config(fixture)
    meta = data.read_meta(fixture / "episodes.jsonl")
    episodes = data.load_episodes(
        fixture / "a02.parquet", fixture / "channels.parquet", meta, [1, 2], JOINTS, FPS
    )
    columns = [0, 1, 2, 3]
    raw, corrected, _, eval_bins, rel, _ = calibrate_v2.prepare(
        episodes, config["criteria"]["A-nobase"], config, columns
    )
    np.testing.assert_array_equal(raw[1], corrected[1])
    _, _, _, eval_bins_g, rel_g, _ = calibrate_v2.prepare(
        episodes, config["criteria"]["B-guard"], config, columns
    )
    guard = (rel_g[1] >= -25) & (rel_g[1] < -15)
    baseline = (rel_g[1] >= -50) & (rel_g[1] < -25)
    assert (eval_bins_g[1][guard | baseline] == -1).all()
    assert (eval_bins_g[1][(rel_g[1] >= -15) & (rel_g[1] < 100)] >= 0).all()


def test_v3_run_selection_and_freeze(fixture):
    (fixture / "config_v3.json").write_text(json.dumps(v3_config(fixture)))
    validate("envelope-config", json.loads((ROOT / "configs/t1_1_envelope_v3.json").read_text()))
    out = calibrate_v2.run(
        fixture / "config_v3.json", fixture / "out", ["envelope-calibrate"], ROOT / "uv.lock"
    )
    record = json.loads((out / "run.json").read_text())
    validate("run", record)
    selection = json.loads((out / "selection.json").read_text())
    assert set(selection) == {"A", "B"}
    summary = json.loads((out / "calibration_summary.json").read_text())
    assert "pooled_fraction_in_early_window" in summary["B-guard"]
    assert record["results"]["status"] == "PASS", record["tests"]
    frozen_path = fixture / "frozen.json"
    selected = calibrate_v2.freeze(out, fixture / "config_v3.json", frozen_path)
    frozen = json.loads(frozen_path.read_text())
    validate("envelope-config", frozen)
    assert frozen["stage"] == "confirmation" and set(frozen["criteria"]) == set(selected.values())
    assert all(
        isinstance(v, float | int) for s in frozen["criteria"].values() for v in s["c"].values()
    )
    with pytest.raises(ValueError):
        calibrate_v2.freeze(out, fixture / "config.json", fixture / "bad.json")
