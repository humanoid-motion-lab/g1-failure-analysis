"""Self agreement helpers on synthetic judgement rows only (SYNTHETIC_FIXTURE)."""

import json
from pathlib import Path

import pytest

from g1_failure.taxonomy import agreement as ag
from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]
AXES = ["stage", "manner"]


def row(clip, attempt, first, last, **labels):
    base = {"clip_id": clip, "attempt": str(attempt), "clip_frame_first": str(first)}
    base |= {"clip_frame_last": str(last), "stage": "", "manner": "", "evidence": ""}
    base |= {"confidence": "", "occlusion": "", "unresolved_codes": "", "rater": ""}
    base |= {"bag_position": "", "hand_state": "", "posture": "", "recovery": ""}
    return base | labels


def test_frame_iou_on_inclusive_intervals():
    a, b = row("R-000001", 1, 0, 9), row("R-000001", 1, 5, 14)
    assert ag.frame_iou(a, b) == pytest.approx(5 / 15)
    assert ag.frame_iou(a, row("R-000001", 1, 10, 20)) == 0.0
    assert ag.frame_iou(a, a) == 1.0


def test_pairing_is_greedy_by_iou_and_counts_the_rest():
    first = [row("R-000001", 1, 100, 200)]
    second = [row("R-000001", 1, 0, 50), row("R-000001", 2, 110, 210)]
    pairs, only_first, only_second = ag.pair_attempts(first, second, 0.0)
    assert [(i, j) for i, j, _ in pairs] == [(0, 1)] and (only_first, only_second) == (0, 1)
    pairs, only_first, only_second = ag.pair_attempts(first, [row("R-000001", 1, 300, 400)], 0.0)
    assert pairs == [] and (only_first, only_second) == (1, 1)  # no overlap: never paired


def test_cohen_kappa_known_values_and_undefined_case():
    assert ag.cohen_kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"]) == 1.0
    assert ag.cohen_kappa(["A", "A", "B", "B"], ["A", "B", "A", "B"]) == 0.0
    assert ag.cohen_kappa(["A", "A"], ["A", "A"]) is None  # one category only
    assert ag.cohen_kappa([], []) is None


def test_compare_clips_handles_no_failure_on_either_side():
    first = {"R-0000aa": [row("R-0000aa", 1, 10, 40, stage="CLOSING", manner="SLIP")]}
    second = {
        "R-0000bb": [
            row("R-0000bb", 1, 12, 41, stage="CLOSING", manner="SLIP"),
            row("R-0000bb", 2, 60, 90, stage="LIFT", manner="SLIP"),
        ]
    }
    clip_pairs = [
        ("R-0000aa", "R-0000bb", True, True),
        ("R-0000cc", "R-0000dd", False, False),  # both rounds: no failure
        ("R-0000ee", "R-0000ff", True, False),
    ]
    rows, pairs = ag.compare_clips(first, second, clip_pairs, 0.0)
    assert [r["failure_agree"] for r in rows] == [True, True, False]
    assert rows[0]["paired"] == 1 and rows[0]["unpaired_second"] == 1
    table = ag.axis_table([(a, b) for _, a, b, _ in pairs], AXES)
    assert table["stage"]["agree"] == 1 and table["stage"]["label_pairs"] == {
        "CLOSING -> CLOSING": 1
    }
    bounds = ag.boundary_stats([(a, b) for _, a, b, _ in pairs], 50)
    assert bounds["clip_frame_first"]["median_frames"] == 2
    assert bounds["clip_frame_last"]["max_s"] == 0.02


def test_judged_attempts_skip_pending_rows_and_sort_by_attempt():
    rows = [row("R-000001", 2, 5, 9, stage="LIFT"), row("R-000001", 1, 0, 4, stage="CLOSING")]
    rows.append(row("R-000002", 1, 0, 0))  # pending: nothing judged
    out = ag.judged_attempts(rows)
    assert list(out) == ["R-000001"] and [r["attempt"] for r in out["R-000001"]] == ["1", "2"]


def test_config_is_schema_valid_and_pins_the_frozen_taxonomy():
    config = json.loads((ROOT / "configs/taxonomy/rerate_agreement.json").read_text("utf-8"))
    validate("rerate-agreement-config", config)
    assert config["taxonomy"]["sha256"].startswith("52dcf7fc")
    assert config["matching"] == {"method": "greedy_max_frame_iou", "min_iou": 0.0}
    text = json.dumps(config, ensure_ascii=False)
    assert "/home/" not in text and "446e80db" not in text
