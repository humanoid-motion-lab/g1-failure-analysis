"""Failure-mode taxonomy, review sheet validation and blind clip extraction (synthetic only)."""

import copy
import csv
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from jsonschema import ValidationError

from g1_failure.__main__ import main
from g1_failure.taxonomy import clips, review
from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]
TAXONOMY = ROOT / "configs" / "taxonomy" / "failure_mode.json"
FFMPEG = shutil.which("ffmpeg") and shutil.which("ffprobe")


@pytest.fixture
def taxonomy():
    return review.load_taxonomy(TAXONOMY)


def judged_row(sha, **changes):
    row = {
        "clip_id": "R-00000a",
        "attempt": "1",
        "clip_frame_first": "10",
        "clip_frame_last": "40",
        "stage": "CLOSING",
        "manner": "EMPTY_CLOSE",
        "bag_position": "FLOOR",
        "hand_state": "CLOSED",
        "posture": "KNEELING",
        "recovery": "REAPPROACH",
        "unresolved_codes": "",
        "evidence": "synthetic fixture statement",
        "confidence": "M",
        "rater": "fixture",
        "occlusion": "N",
        "reviewed_at": "2026-12-18",
        "taxonomy_sha256": sha,
    }
    return row | changes


def check(rows, taxonomy, **kwargs):
    tax, sha = taxonomy
    return review.validate_sheet(review.SHEET_COLUMNS, rows, tax, sha, **kwargs)


def test_repository_configs_validate(taxonomy):
    tax, _ = taxonomy
    assert [a["id"] for a in tax["axes"]] == ["stage", "manner", "failure_state", "recovery"]
    validate(
        "review-clips-config", json.loads((ROOT / "configs/taxonomy/review_clips.json").read_text())
    )
    induced = [c for c in tax["axes"][1]["categories"] if "INDUCED_SPECIFIC" in c.get("flags", [])]
    assert [c["code"] for c in induced] == ["INDUCED_RELEASE"]


def test_taxonomy_rejects_duplicate_codes(tmp_path):
    record = json.loads(TAXONOMY.read_text())
    record["axes"][0]["categories"].append(copy.deepcopy(record["axes"][0]["categories"][0]))
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(record))
    with pytest.raises(ValidationError):
        review.load_taxonomy(path)


def test_valid_and_pending_rows(taxonomy):
    _, sha = taxonomy
    pending = {c: "" for c in review.SHEET_COLUMNS} | {"clip_id": "R-00000b", "attempt": "1"}
    errors, summary = check([judged_row(sha), pending], taxonomy)
    assert errors == [] and summary["judged"] == 1 and summary["pending"] == 1
    errors, _ = check([pending], taxonomy, require_complete=True)
    assert errors and "not judged" in errors[0]


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"stage": "GRASPING"}, "not in taxonomy"),
        ({"manner": "UNDETERMINED"}, "requires unresolved_codes"),
        ({"unresolved_codes": "OCCLUDED_CONTACT"}, "no axis is UNDETERMINED"),
        ({"manner": "UNDETERMINED", "unresolved_codes": "BLURRY"}, "unknown unresolved codes"),
        ({"clip_frame_first": "50"}, "clip_frame_first > clip_frame_last"),
        ({"taxonomy_sha256": "0" * 64}, "does not match"),
        ({"confidence": "high"}, "confidence"),
        ({"hand_state": "UNDETERMINED"}, "requires unresolved_codes"),
    ],
)
def test_invalid_rows(taxonomy, changes, message):
    _, sha = taxonomy
    errors, _ = check([judged_row(sha, **changes)], taxonomy)
    assert any(message in e for e in errors), errors


def test_every_field_has_undetermined(taxonomy, tmp_path):
    tax, sha = taxonomy
    assert all("UNDETERMINED" in codes for codes in review.allowed_codes(tax).values())
    row = judged_row(sha, hand_state="UNDETERMINED", unresolved_codes="OCCLUDED_CONTACT")
    assert check([row], taxonomy)[0] == []
    record = json.loads(TAXONOMY.read_text())
    hand = record["axes"][2]["fields"][1]
    hand["categories"] = [c for c in hand["categories"] if c["code"] != "UNDETERMINED"]
    path = tmp_path / "no_undetermined.json"
    path.write_text(json.dumps(record))
    with pytest.raises(ValidationError):
        review.load_taxonomy(path)


def test_not_representable_warning(taxonomy):
    _, sha = taxonomy
    rows = [
        judged_row(
            sha,
            clip_id=f"R-00000{i}",
            recovery="UNDETERMINED",
            unresolved_codes="NOT_REPRESENTABLE",
        )
        for i in range(3)
    ]
    errors, summary = check(rows[:2], taxonomy)
    assert errors == [] and summary["not_representable"] == 2 and "warning" not in summary
    errors, summary = check(rows, taxonomy)
    assert errors == [] and "stop judging" in summary["warning"]


def test_duplicates_unknown_clip_and_columns(taxonomy):
    tax, sha = taxonomy
    errors, _ = check([judged_row(sha), judged_row(sha)], taxonomy, clip_ids={"R-ffffff"})
    assert any("duplicate" in e for e in errors) and any("unknown clip_id" in e for e in errors)
    errors, _ = review.validate_sheet(review.SHEET_COLUMNS[:-1], [], tax, sha)
    assert errors and "missing" in errors[0]


def test_merge_maps_clip_frames_to_log_frames(taxonomy):
    _, sha = taxonomy
    clip_map = {
        "R-00000a": {
            "episode_index": 94,
            "start_frame": 400,
            "end_frame": 500,
            "fps": 50,
            "non_blind": True,
        }
    }
    (merged,) = review.merge_with_clip_map([judged_row(sha)], clip_map)
    assert (merged["log_frame_first"], merged["log_frame_last"]) == (410, 440)
    assert merged["time_first_s"] == 8.2 and merged["non_blind"] == "true"
    with pytest.raises(ValidationError):
        review.merge_with_clip_map([judged_row(sha, clip_frame_last="100")], clip_map)


def test_clip_ids_and_rerate_are_seeded():
    episodes = list(range(81, 118))
    ids = clips.assign_clip_ids(episodes, 7)
    assert ids == clips.assign_clip_ids(list(reversed(episodes)), 7)
    assert len(set(ids.values())) == 37 and all(v.startswith("R-") for v in ids.values())
    assert ids != clips.assign_clip_ids(episodes, 8)
    selected = clips.select_rerate(episodes, 3, 8)
    assert selected == clips.select_rerate(episodes, 3, 8) and len(set(selected)) == 8


def test_pick_window_padding_and_bounds():
    meta = {"episode_index": 0, "length": 1000, "phase_boundaries_s": [5.0, 12.0, 15.0, 18.0]}
    assert clips.pick_window(meta, 50, 1.0) == (200, 650)
    assert clips.pick_window(meta | {"length": 620}, 50, 1.0) == (200, 620)


def make_release(root, episodes, frames=150):
    meta = root / "meta"
    videos = root / "videos" / "chunk-000" / "observation.images.ego_view"
    meta.mkdir(parents=True)
    videos.mkdir(parents=True)
    lines = []
    for episode in episodes:
        lines.append(
            json.dumps(
                {
                    "episode_index": episode,
                    "length": frames,
                    "phase_boundaries_s": [0.6, 2.0, 2.5, 2.9],
                }
            )
        )
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
                "-i", f"testsrc=size=64x48:rate=50:duration={frames / 50}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(videos / f"episode_{episode:06d}.mp4"),
            ],
            check=True,
        )  # fmt: skip
    (meta / "episodes.jsonl").write_text("\n".join(lines) + "\n")


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")
def test_blind_clip_run(tmp_path, monkeypatch):
    episodes = [81, 82, 83]
    make_release(tmp_path / "raw", episodes)
    tax = json.loads(TAXONOMY.read_text())
    tax["rerating"]["min_episodes"] = 2
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "taxonomy.json").write_text(json.dumps(tax))
    config = json.loads((ROOT / "configs/taxonomy/review_clips.json").read_text())
    config |= {
        "data_category": "SYNTHETIC_FIXTURE",
        "taxonomy_path": "configs/taxonomy.json",
        "episodes": episodes,
        "padding_s": 0.2,
        "rerate": {"seed": 1, "count": 2},
    }
    (tmp_path / "configs" / "clips.json").write_text(json.dumps(config))
    shutil.copyfile(ROOT / "uv.lock", tmp_path / "uv.lock")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("G1_DATA_ROOT", str(tmp_path / "raw"))

    def run_once(label):
        monkeypatch.setenv("G1_REVIEW_ROOT", str(tmp_path / f"review-{label}"))
        monkeypatch.setenv("G1_REVIEW_ADMIN_ROOT", str(tmp_path / f"review-admin-{label}"))
        main(["review-clips", "--config", "configs/clips.json", "--output-root", f"out-{label}"])
        (admin,) = (tmp_path / f"out-{label}" / "A01").iterdir()
        (judge,) = (tmp_path / f"review-{label}").iterdir()
        (rerate_run,) = (tmp_path / f"review-admin-{label}").iterdir()
        return admin, judge, rerate_run / "rerate"

    admin, judge, rerate = run_once("a")
    record = json.loads((admin / "run.json").read_text())
    validate("run", record)
    assert all(t["status"] == "PASS" for t in record["tests"]), record["tests"]
    assert {p.name for p in judge.iterdir()} == {"clips", "judge_sheet.csv", "README_JUDGE.md"}
    assert (rerate / "rerate_sheet.csv").exists()
    judge_files = sorted(p.relative_to(judge).as_posix() for p in judge.rglob("*") if p.is_file())
    assert all("0000" not in name and "81" not in name for name in judge_files)
    assert not any("clip_map" in name or "rerate_selection" in name for name in judge_files)
    with (admin / "admin" / "clip_map.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert {int(r["episode_index"]) for r in rows} == set(episodes)
    assert all(int(r["frames"]) == int(r["end_frame"]) - int(r["start_frame"]) == 90 for r in rows)
    assert {r["non_blind"] for r in rows if r["episode_index"] == "82"} == {"true"}
    readme = (judge / "README_JUDGE.md").read_text()
    assert "INDUCED_RELEASE" in readme and "82" not in readme.split("sha256")[0]
    assert "NOT_REPRESENTABLE" in readme and "무작위 ID 순서" in readme

    _, judge_b, _ = run_once("b")
    first = {p.name: review.sha256(p) for p in (judge / "clips").iterdir()}
    second = {p.name: review.sha256(p) for p in (judge_b / "clips").iterdir()}
    assert first == second
