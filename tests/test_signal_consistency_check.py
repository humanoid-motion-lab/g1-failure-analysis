"""Signal-consistency check on synthetic fixtures (SYNTHETIC_FIXTURE only)."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from jsonschema import ValidationError
from test_reference_envelope import v4_config, write_fixture

from g1_failure.taxonomy import consistency, review

ROOT = Path(__file__).resolve().parents[1]
TAXONOMY = ROOT / "configs" / "taxonomy" / "failure_mode.json"
TAX_SHA = hashlib.sha256(TAXONOMY.read_bytes()).hexdigest()


def row(episode, attempt, first, last, **codes):
    out = {c: "" for c in review.MERGED_COLUMNS}
    out |= {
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
        "manner": "SLIP_OR_DROP",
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
    return out | codes


ROWS = [
    # closure at frame 130 inside the attempt, so NO_REACH is a mismatch;
    # next closure at 200 is 0.4 s after the attempt, so REAPPROACH (> 2 s) is an advisory mismatch
    row(13, 1, 120, 180, manner="NO_REACH"),
    # consistent first attempt; posture UNDETERMINED is skipped
    row(
        14,
        1,
        100,
        125,
        stage="APPROACH",
        manner="NO_REACH",
        recovery="IN_PLACE_REGRASP",
        posture="UNDETERMINED",
        unresolved_codes="OCCLUDED_CONTACT",
    ),
    # hand opens at 150 inside the attempt: INDUCED_RELEASE consistent, CLOSED at the end is not
    row(14, 2, 126, 180, manner="INDUCED_RELEASE", hand_state="CLOSED"),
]


def write_rows(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=review.MERGED_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def setup(tmp_path):
    write_fixture(tmp_path, multi=(3, 13, 14))
    table = pq.read_table(tmp_path / "channels.parquet")
    frame = table.column("frame_index").to_numpy()
    table = table.append_column("task_index", pa.array(np.where(frame < 360, 1, 2)))
    pq.write_table(table, tmp_path / "channels.parquet")
    (tmp_path / "envelope.json").write_text(json.dumps(v4_config(tmp_path)))
    config = json.loads((ROOT / "configs" / "taxonomy" / "signal_consistency.json").read_text())
    config["taxonomy"]["path"] = str(TAXONOMY)
    config["signals"]["finger_gap_while_closed"]["joints"] = ["hand_a", "hand_b"]
    (tmp_path / "signal.json").write_text(json.dumps(config))
    write_rows(tmp_path / "judgements.csv", ROWS)
    return tmp_path


def run(setup, judgements="judgements.csv"):
    return consistency.run(
        setup / "signal.json",
        setup / judgements,
        setup / "envelope.json",
        setup / "out",
        ["review-consistency"],
        ROOT / "uv.lock",
        data_category="SYNTHETIC_FIXTURE",
    )


def test_refuses_without_judgements(setup):
    with pytest.raises(consistency.JudgementsMissing):
        run(setup, "absent.csv")
    write_rows(setup / "bad.csv", [dict(ROWS[0], manner="GRASPING")])
    with pytest.raises(consistency.JudgementsMissing):
        run(setup, "bad.csv")


def test_config_must_stay_list_only(setup):
    config = json.loads((setup / "signal.json").read_text())
    config["rules"]["modify_judgements"] = True
    (setup / "bad_signal.json").write_text(json.dumps(config))
    with pytest.raises(ValidationError):
        consistency.load_config(setup / "bad_signal.json")


def test_lists_only_mismatches_and_keeps_judgements(setup):
    before = hashlib.sha256((setup / "judgements.csv").read_bytes()).hexdigest()
    out = run(setup)
    after = hashlib.sha256((setup / "judgements.csv").read_bytes()).hexdigest()
    assert before == after
    listed = list(csv.DictReader((out / "consistency_list.csv").open()))
    got = {(r["episode_index"], r["attempt"], r["field"], r["status"]) for r in listed}
    assert got == {
        ("13", "1", "manner", "mismatch_expected"),
        ("13", "1", "recovery", "mismatch_advisory"),
        ("14", "2", "hand_state", "mismatch_expected"),
        ("14", "2", "recovery", "mismatch_advisory"),
    }
    counts = {
        (r["field"], r["code"], r["status"]): int(r["rows"])
        for r in csv.DictReader((out / "consistency_counts.csv").open())
    }
    assert counts[("posture", "UNDETERMINED", "skipped_undetermined")] == 1
    assert counts[("bag_position", "FLOOR", "no_signal")] == 3
    assert counts[("manner", "INDUCED_RELEASE", "consistent")] == 1
    thresholds = json.loads((out / "reference_thresholds.json").read_text())
    assert thresholds["finger_gap_while_closed_q25"] is not None
    record = json.loads((out / "run.json").read_text())
    assert all(t["status"] == "PASS" for t in record["tests"])


def test_attempt_signals_definitions():
    signals = {
        "frame": np.arange(10),
        "task_index": np.array([1] * 8 + [2] * 2),
        "hand_closed": np.array([0, 0, 1, 1, 1, 0, 0, 0, 1, 1], dtype=bool),
        "finger_gap": np.linspace(0.0, 0.9, 10),
    }
    attempt = {"log_frame_first": 1, "log_frame_last": 6}
    values = consistency.attempt_signals(attempt, signals, 0, 50)
    assert values["close_edges_in_attempt"] == 1 and values["open_edges_in_attempt"] == 1
    assert values["hand_closed_at_attempt_end"] is False
    assert values["finger_gap_while_closed"] == pytest.approx(0.3)
    assert values["max_task_index_in_attempt"] == 1
    assert values["next_close_edge_after_attempt_s"] == pytest.approx(2 / 50)


def test_hand_element0_diagnostic_lists_differences_only():
    closed7 = np.array([0, 0, 1, 1, 1, 0, 0, 0, 1, 1], dtype=bool)
    element0 = np.zeros(10)
    element0[6] = 1.0  # element 0 alone closes frame 6 in the 7-element signal
    signals = {
        5: {
            "frame": np.arange(10),
            "task_index": np.ones(10, dtype=int),
            "hand_closed": closed7 | (element0 != 0),
            "hand_closed_6": closed7,
            "hand_element0": element0,
            "finger_gap": np.zeros(10),
        }
    }
    rows = [
        {"episode_index": 5, "attempt": 1, "log_frame_first": 0, "log_frame_last": 4},
        {"episode_index": 5, "attempt": 2, "log_frame_first": 5, "log_frame_last": 7},
    ]
    first, second = consistency.hand_element_diagnostic(rows, signals, 0, 50)
    assert first["element0_nonzero_frames"] == 0 and not first["closure_detection_differs"]
    assert second["element0_nonzero_frames"] == 1 and second["closure_detection_differs"]
    assert "close_edges_in_attempt" in second["differing_signals"]


def test_run_writes_hand_element0_diagnostic(setup):
    out = run(setup)
    rows = list(csv.DictReader((out / "hand_element0_diagnostic.csv").open()))
    assert rows and {"element0_nonzero_frames", "closure_detection_differs"} <= set(rows[0])
    record = json.loads((out / "run.json").read_text())
    assert any("hand_element0_diagnostic.csv" in x for x in record["limitations"])
