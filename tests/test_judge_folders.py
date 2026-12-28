"""Extra judge-folder helpers and configs on synthetic inputs only (SYNTHETIC_FIXTURE)."""

import hashlib
import json
from pathlib import Path

import pytest

from g1_failure.taxonomy import folders
from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]
RERATE = ROOT / "configs" / "taxonomy" / "rerate_folder.json"
NATURAL = ROOT / "configs" / "taxonomy" / "natural_folder.json"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_configs_validate_and_pin_repository_files():
    rerate, natural = load(RERATE), load(NATURAL)
    validate("rerate-folder-config", rerate)
    validate("natural-folder-config", natural)
    for config in (rerate, natural):
        assert config["taxonomy"]["sha256"] == sha(ROOT / config["taxonomy"]["path"])
        assert config["gui_config"]["sha256"] == sha(ROOT / config["gui_config"]["path"])
    for key in ("replay_config", "reference_split"):
        assert natural[key]["sha256"] == sha(ROOT / natural[key]["path"])
    assert natural["readme_rules"]["sha256"] == sha(ROOT / natural["readme_rules"]["path"])


def test_natural_config_pool_is_reference_only_and_videos_pinned():
    natural = load(NATURAL)
    split = load(ROOT / natural["reference_split"]["path"])
    pool = natural["normal_pool"]["episodes"]
    assert set(pool) <= set(split["reference"]) and not set(pool) & set(split["confirm"])
    assert not set(pool) & set(natural["candidates"]["episodes"])
    every = set(pool) | set(natural["candidates"]["episodes"])
    assert {int(k) for k in natural["videos"]["sha256"]} == every
    assert {int(k) for k in natural["videos"]["size"]} == every
    assert natural["reference_example"]["episode"] in natural["exclude_episodes"]
    candidates = natural["candidates"]
    assert set(candidates["consistency_only"]) <= set(candidates["episodes"])


def test_roles():
    assert folders.role(6, [6, 9], [6]) == "natural_failure_candidate_consistency_recheck"
    assert folders.role(9, [6, 9], [6]) == "natural_failure_candidate"
    assert folders.role(3, [6, 9], [6]) == "c3_success_normal"


def test_folder_texts_name_no_episode():
    for config in (load(RERATE), load(NATURAL)):
        text = "\n".join([config["readme_title"], *config["readme_notes"]])
        episodes = range(0, 118)
        assert folders.episode_refs(text, episodes) == []


def test_new_clip_ids_avoid_taken_and_are_seeded():
    taken = {"R-000001", "R-abcdef"}
    first = folders.new_clip_ids(8, 7, taken)
    assert first == folders.new_clip_ids(8, 7, taken)
    assert len(set(first)) == 8 and not set(first) & taken
    assert all(folders.CLIP_ID.fullmatch(c) for c in first)
    assert first != folders.new_clip_ids(8, 8, taken)


def test_select_normals_excludes_and_checks_size():
    chosen = folders.select_normals([3, 5, 9, 11], 1, 2, exclude=[5])
    assert len(chosen) == 2 and 5 not in chosen and chosen == sorted(chosen)
    assert chosen == folders.select_normals([3, 5, 9, 11], 1, 2, exclude=[5])
    with pytest.raises(ValueError):
        folders.select_normals([3, 5], 1, 2, exclude=[5])


def test_episode_refs_flags_episode_words_not_plain_numbers():
    assert folders.episode_refs("tile 640, 50 fps, 7 views", [7, 50]) == []
    assert folders.episode_refs("episode_000007_ego.mp4", [7]) == [7]
    assert folders.episode_refs("에피소드 36 클립", [36]) == [36]
    assert folders.episode_refs("Episode 3", [36]) == []


def test_ids_in_names_and_mentions(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "R-0a0b0c.mp4").write_bytes(b"SYNTHETIC_FIXTURE R-111111")
    (tmp_path / "R-222222_replay_layout.json").write_text("{}", encoding="utf-8")
    assert folders.ids_in_names([tmp_path, tmp_path / "missing"]) == {"R-0a0b0c", "R-222222"}
    data = (tmp_path / "a" / "R-0a0b0c.mp4").read_bytes()
    assert folders.mentions(data, {"R-111111", "R-333333"}) == ["R-111111"]


def test_never_write_folder_is_refused(tmp_path):
    gui = {"never_write": ["SYNTH-final"]}
    with pytest.raises(ValueError):
        folders.refuse_never_write(tmp_path / "SYNTH-final", gui)
    folders.refuse_never_write(tmp_path / "SYNTH-final-copy", gui)


def test_pinned_file_checks_sha(tmp_path):
    path = tmp_path / "f.csv"
    path.write_text("SYNTHETIC_FIXTURE\n", encoding="utf-8")
    assert folders.pinned_file({"path": str(path), "sha256": sha(path)}, "f") == path
    with pytest.raises(ValueError):
        folders.pinned_file({"path": str(path), "sha256": "0" * 64}, "f")
