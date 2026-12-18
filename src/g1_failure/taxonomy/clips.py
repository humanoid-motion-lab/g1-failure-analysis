"""Blind review clips for the failure-mode taxonomy.

Judge-facing files (clips, blank sheet, criteria) go to the review root outside the
repository. The clip-to-episode map and the re-rating selection go to the repository
run folder (git-ignored), separate from anything the rater opens.
"""

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.taxonomy import review
from g1_failure.validation import validate

DEFAULT_REVIEW_ROOT = "~/.local/share/humanoid-motion-lab/review/taxonomy-v1"
DEFAULT_REVIEW_ADMIN_ROOT = "~/.local/share/humanoid-motion-lab/review-admin/taxonomy-v1"
JUDGE_FILES = {"judge_sheet.csv", "README_JUDGE.md"}


def expand(path):
    return Path(os.path.expanduser(path))


def write_json(path, record):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def git(*args):
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def assign_clip_ids(episodes, seed):
    """Seeded random IDs R-xxxxxx, unrelated to episode numbers or order."""
    # Keep IDs in a list: iterating a set of strings follows the per-process string
    # hash order, which would make the mapping depend on PYTHONHASHSEED.
    rng = np.random.default_rng(seed)
    ids = []
    while len(ids) < len(episodes):
        candidate = f"R-{int(rng.integers(0, 16**6)):06x}"
        if candidate not in ids:
            ids.append(candidate)
    rng.shuffle(ids)
    return dict(zip(sorted(episodes), ids, strict=True))


def select_rerate(episodes, seed, count):
    rng = np.random.default_rng(seed)
    return sorted(int(e) for e in rng.choice(sorted(episodes), size=count, replace=False))


def pick_window(meta, fps, padding_s):
    """[start, end) log frames covering the publisher pick phase plus padding."""
    walk_end, pick_end = meta["phase_boundaries_s"][:2]
    pad = round(padding_s * fps)
    start = max(0, round(walk_end * fps) - pad)
    end = min(meta["length"], round(pick_end * fps) + pad)
    if end <= start:
        raise ValueError(f"Episode {meta['episode_index']}: empty pick window")
    return start, end


def ffmpeg_command(source, target, start, end, fps, overlay, encoder):
    filters = [f"select='between(n\\,{start}\\,{end - 1})'", f"setpts=N/({fps}*TB)"]
    if overlay["frame_number"]:
        filters.append(
            f"drawtext=fontfile={overlay['font']}:text='%{{eif\\:n\\:d}}':"
            "x=8:y=8:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6"
        )
    return [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(source),
        "-vf", ",".join(filters), "-r", str(fps), "-an",
        "-c:v", encoder["codec"], "-crf", str(encoder["crf"]), "-threads", str(encoder["threads"]),
        "-pix_fmt", "yuv420p", "-map_metadata", "-1", "-fflags", "+bitexact",
        "-flags:v", "+bitexact", str(target),
    ]  # fmt: skip


def frame_count(path):
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path),
        ],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return int(result.stdout.strip())


def judge_readme(taxonomy, sha):
    lines = [
        f"# 실패 발생 방식 판정 안내 (taxonomy {taxonomy['version']}, sha256 {sha})",
        "",
        "- 클립은 공개자 pick 단계(앞뒤 여유 포함) 전체다. 판정 구간은 직접 찾는다.",
        "- 왼쪽 위 숫자는 클립 프레임 번호(0부터, 50 fps)다.",
        "- 원본 카메라는 30 fps라 같은 장면이 1–2프레임 반복된다.",
        "- 한 클립에 실패 시도가 여러 번이면 attempt 1, 2 …로 행을 추가한다.",
        "- `unresolved_codes`는 `|`로 구분하고, 판정 불가(UNDETERMINED) 축이 있을 때만 쓴다.",
        "- `taxonomy_sha256` 열에는 위 sha256을 그대로 쓴다.",
        "",
        "## 운영 규칙",
        *[f"- {rule}" for rule in taxonomy["review_operations"]],
        "",
    ]
    for axis in taxonomy["axes"]:
        lines.append(f"## {axis['label_ko']} (`{axis['id']}`)")
        if "observed_at" in axis:
            lines.append(f"관찰 시점: {axis['observed_at']}")
        for field in axis.get("fields", [axis]):
            if field is not axis:
                lines.append(f"### {field['label_ko']} (`{field['id']}`)")
            for category in field["categories"]:
                lines.append(
                    f"- `{category['code']}` {category['label_ko']}: {category['video_criterion']}"
                )
        lines.append("")
    lines.append("## 판정 불가 사유 코드")
    lines += [f"- `{c['code']}` {c['label_ko']}" for c in taxonomy["unresolved_codes"]]
    return "\n".join(lines) + "\n"


def blank_sheet_rows(clip_ids, sha):
    return [
        {column: "" for column in review.SHEET_COLUMNS}
        | {"clip_id": clip, "attempt": "1", "taxonomy_sha256": sha}
        for clip in sorted(clip_ids)
    ]


def run(config_path, data_root, review_root, admin_root, output_root, command, lockfile):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("review-clips-config", config)
    taxonomy_path = Path(config["taxonomy_path"])
    taxonomy, taxonomy_sha = review.load_taxonomy(taxonomy_path)
    data_root = Path(data_root)
    episodes_file = data_root / "meta" / "episodes.jsonl"
    meta = {
        m["episode_index"]: m
        for m in map(json.loads, episodes_file.read_text(encoding="utf-8").splitlines())
    }
    episodes = config["episodes"]
    if config["rerate"]["count"] > len(episodes):
        raise ValueError("rerate count exceeds the number of episodes")
    clip_ids = assign_clip_ids(episodes, config["clip_seed"])
    rerate = select_rerate(episodes, config["rerate"]["seed"], config["rerate"]["count"])
    non_blind = set(taxonomy["blinding"]["non_blind_episodes"])

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{config['run_label']}-{uuid4().hex[:8]}"
    judge_dir = expand(review_root) / run_id
    rerate_dir = expand(admin_root) / run_id / "rerate"
    if judge_dir.resolve().is_relative_to(
        expand(admin_root).resolve()
    ) or rerate_dir.resolve().is_relative_to(expand(review_root).resolve()):
        raise ValueError("review root and review admin root must not contain each other")
    admin_dir = Path(output_root) / config["analysis_id"] / run_id
    for directory in (judge_dir / "clips", rerate_dir, admin_dir / "admin"):
        directory.mkdir(parents=True)

    clip_rows, inputs, generated, problems = [], [], [], []
    for episode in sorted(episodes):
        source = (
            data_root / "videos" / "chunk-000" / config["video_key"] / f"episode_{episode:06d}.mp4"
        )
        start, end = pick_window(meta[episode], config["fps"], config["padding_s"])
        target = judge_dir / "clips" / f"{clip_ids[episode]}.mp4"
        subprocess.run(
            ffmpeg_command(
                source, target, start, end, config["fps"], config["overlay"], config["encoder"]
            ),
            check=True,
        )
        frames = frame_count(target)
        if frames != end - start:
            problems.append(f"{clip_ids[episode]}: {frames} frames, expected {end - start}")
        digest = review.sha256(target)
        inputs.append(
            {
                "source": str(source.relative_to(data_root)),
                "version": config["dataset"]["revision"],
                "sha256": review.sha256(source),
            }
        )
        generated.append({"path": str(target), "sha256": digest})
        clip_rows.append(
            {
                "clip_id": clip_ids[episode],
                "episode_index": episode,
                "start_frame": start,
                "end_frame": end,
                "fps": config["fps"],
                "non_blind": "true" if episode in non_blind else "false",
                "frames": frames,
                "sha256": digest,
            }
        )

    sheet_path = judge_dir / "judge_sheet.csv"
    review.write_csv(
        sheet_path, review.SHEET_COLUMNS, blank_sheet_rows(clip_ids.values(), taxonomy_sha)
    )
    readme = judge_dir / "README_JUDGE.md"
    readme.write_text(judge_readme(taxonomy, taxonomy_sha), encoding="utf-8")
    rerate_sheet = rerate_dir / "rerate_sheet.csv"
    review.write_csv(
        rerate_sheet,
        review.SHEET_COLUMNS,
        blank_sheet_rows([clip_ids[e] for e in rerate], taxonomy_sha),
    )
    shutil.copyfile(readme, rerate_dir / "README_JUDGE.md")

    clip_map = admin_dir / "admin" / "clip_map.csv"
    review.write_csv(clip_map, list(clip_rows[0]), clip_rows)
    selection = admin_dir / "admin" / "rerate_selection.csv"
    review.write_csv(
        selection,
        ["episode_index", "clip_id", "non_blind"],
        [
            {"episode_index": e, "clip_id": clip_ids[e], "non_blind": str(e in non_blind).lower()}
            for e in rerate
        ],
    )
    for path in (sheet_path, readme, rerate_sheet, rerate_dir / "README_JUDGE.md"):
        generated.append({"path": str(path), "sha256": review.sha256(path)})
    for path in (clip_map, selection):
        generated.append({"path": str(path.relative_to(admin_dir)), "sha256": review.sha256(path)})

    judge_files = [p.name for p in judge_dir.rglob("*") if p.is_file()]
    top_level = {p.name for p in judge_dir.iterdir()}
    clip_files = {p.name for p in (judge_dir / "clips").iterdir()}
    expected_clips = {f"{c}.mp4" for c in clip_ids.values()}
    leaks = [
        name for name in judge_files for e in episodes if f"{e:06d}" in name or f"_{e}." in name
    ]
    columns, sheet_rows = review.read_csv(sheet_path)
    sheet_errors, _ = review.validate_sheet(
        columns, sheet_rows, taxonomy, taxonomy_sha, set(clip_ids.values())
    )
    tests = [
        ("clip-frame-counts", not problems, "; ".join(problems) or f"{len(clip_rows)} clips match"),
        ("unique-clip-ids", len(set(clip_ids.values())) == len(episodes), f"{len(episodes)} ids"),
        ("no-episode-in-judge-filenames", not leaks, f"checked {len(judge_files)} judge files"),
        (
            "judge-folder-contents",
            top_level == JUDGE_FILES | {"clips"} and clip_files == expected_clips,
            f"top level {sorted(top_level)}; {len(clip_files)} clip files",
        ),
        ("blank-sheet-validates", not sheet_errors, "; ".join(sheet_errors) or "all rows pending"),
        (
            "rerate-size",
            len(rerate) >= taxonomy["rerating"]["min_episodes"],
            f"{len(rerate)} episodes selected with seed {config['rerate']['seed']}",
        ),
    ]
    status = "PASS" if all(ok for _, ok, _ in tests) else "FAIL"
    dirty = git("status", "--porcelain")
    limitations = [
        "Clips only; no clip was judged by this tool.",
        "Camera sensor is 30 fps stored in a 50 fps container; temporal resolution about 33 ms.",
        "Clip window is the publisher pick phase plus padding;"
        " prior failure windows were not used.",
        "Clips, blank sheets and README live outside the repository under the review root.",
    ]
    if dirty:
        limitations.append(
            "Working tree had uncommitted changes; git_commit_sha is the base commit."
        )
    inputs += [
        {
            "source": "meta/episodes.jsonl",
            "version": config["dataset"]["revision"],
            "sha256": review.sha256(episodes_file),
        },
        {"source": str(taxonomy_path), "version": taxonomy["version"], "sha256": taxonomy_sha},
    ]
    record = {
        "schema_version": "0.1.0",
        "analysis_id": config["analysis_id"],
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": git("rev-parse", "--verify", "HEAD"),
        "data_category": config["data_category"],
        "inputs": inputs,
        "config": {"path": str(config_path), "sha256": review.sha256(config_path)},
        "command": [sys.executable, "-m", "g1_failure", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": review.sha256(lockfile)},
        },
        "results": {
            "status": status,
            "summary": f"{len(clip_rows)} blind review clips; judge folder {judge_dir}",
        },
        "generated_files": generated,
        "tests": [
            {"name": n, "status": "PASS" if ok else "FAIL", "evidence": ev} for n, ok, ev in tests
        ],
        "limitations": limitations,
        "next_stage_ready": False,
    }
    validate("run", record)
    write_json(admin_dir / "run.json", record)
    return admin_dir, judge_dir, rerate_dir
