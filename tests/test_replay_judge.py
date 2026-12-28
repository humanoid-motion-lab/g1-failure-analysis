"""Judge-replay helpers on synthetic inputs only (SYNTHETIC_FIXTURE)."""

import hashlib
import json
from pathlib import Path

import pytest

from g1_failure.replay import judge as rj
from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]
JUDGE_CONFIG = ROOT / "configs" / "taxonomy" / "replay_judge.json"
EPISODES = list(range(81, 118))


def test_judge_config_pins_the_trial_replay_settings():
    config = json.loads(JUDGE_CONFIG.read_text(encoding="utf-8"))
    validate("replay-judge-config", config)
    replay = ROOT / config["replay_config"]["path"]
    assert hashlib.sha256(replay.read_bytes()).hexdigest() == config["replay_config"]["sha256"]
    layout = json.loads(replay.read_text(encoding="utf-8"))["layouts"]
    assert layout["judge"] == layout["trial"]  # 2x2 front/side/top/head, same as the trial
    assert (
        config["parallel"]["initial_workers"] == 4 and config["parallel"]["fallback_workers"] == 2
    )
    assert "446e80db" in config["source_clips_run"]["judge_folder"]


def test_readme_section_is_copied_verbatim():
    text = "# t\n## 판정 보조 자료: 재생 (확정)\n본문 1\n\n- 규칙\n## 다음\n다른 절\n"
    body = rj.section(text, "## 판정 보조 자료")
    assert body == "본문 1\n\n- 규칙\n"
    readme = rj.judge_readme("# 안내\n", body, "NOTES.md")
    assert readme.endswith("본문 1\n\n- 규칙\n") and "## 재생(판정 보조) 사용 규칙" in readme
    with pytest.raises(ValueError):
        rj.section(text, "## 없음")


def test_episode_mentions_and_filename_leaks():
    assert rj.episode_mentions("골반 높이 · 0.793 m · 5프레임 · 640x480", EPISODES) == []
    assert rj.episode_mentions("clip from 94", EPISODES) == ["94"]
    assert rj.episode_mentions("episode_000101", EPISODES) == ["episode", "101"]
    assert rj.episode_mentions("v0.94", EPISODES) == []  # decimals are not episode numbers
    names = ["R-0000aa_replay.mp4", "R-0000aa_replay_layout.json", "x_94.mp4", "episode_000082.mp4"]
    assert set(rj.filename_leaks(names, EPISODES)) == {"x_94.mp4", "episode_000082.mp4"}


def test_bytes_check_and_hard_link(tmp_path):
    clean, dirty = tmp_path / "a.mp4", tmp_path / "b.mp4"
    clean.write_bytes(b"\x00\x01moov")
    dirty.write_bytes(b"title=Episode 81")
    assert not rj.bytes_mention_episode(clean) and rj.bytes_mention_episode(dirty)
    rj.hard_link(clean, tmp_path / "c.mp4")
    assert (tmp_path / "c.mp4").stat().st_ino == clean.stat().st_ino
    with pytest.raises(FileExistsError):
        rj.hard_link(clean, tmp_path / "c.mp4")


def test_recheck_pick_is_seeded_and_sorted():
    ids = [f"R-{i:06x}" for i in range(37)]
    first = rj.pick_recheck(ids, 3, 20261219)
    assert first == rj.pick_recheck(list(reversed(ids)), 3, 20261219)
    assert first == sorted(first) and len(set(first)) == 3 and set(first) <= set(ids)


def test_worker_count_rule():
    # 4 clips x 600 frames in 400 s vs 0.377 s/frame serial -> 2.26x: keep 4 workers
    assert rj.keep_workers(2400, 400, 0.377, 2.0)[1]
    # same frames in 600 s -> 1.51x: fall back to 2 workers
    speedup, keep = rj.keep_workers(2400, 600, 0.377, 2.0)
    assert not keep and speedup == pytest.approx(1.508, abs=1e-3)


def test_notice_names_new_folder_only():
    text = rj.notice_text(Path("/review/new-folder"))
    assert "새 판정 폴더 사용: /review/new-folder" in text
    assert rj.episode_mentions(text, EPISODES) == []
