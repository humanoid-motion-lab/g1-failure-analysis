"""review-replay --mode judge: replays for every judge clip and a new judge folder.

The new judge folder holds hard links to the clips of the final clip run (never modified),
a byte copy of its blank sheet, the replays (same random IDs) with their tile-layout
sidecars, a README with the replay rules (same text as docs/taxonomy/BLINDING_NOTES.md) and
the normal reference example of the trial. The clip-to-episode map is read from the clip
run's admin folder in memory only; nothing in the judge folder, on screen or in the console
names an episode. Clips are processed in clip-ID order so file order and timing carry no
episode order.
"""

import csv
import json
import multiprocessing
import os
import platform
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.reference import calibrate as v1
from g1_failure.reference import data
from g1_failure.replay import run as rr
from g1_failure.taxonomy import clips, review
from g1_failure.validation import validate

REPLAY_SUFFIX = "_replay.mp4"
LAYOUT_SUFFIX = "_replay_layout.json"
JUDGE_TOP_LEVEL = {"clips", "replays", "reference_examples", "judge_sheet.csv", "README_JUDGE.md"}


# ---- pure helpers (synthetic tests) -------------------------------------------------------
def section(text, heading_prefix):
    """Body of the markdown section whose heading starts with heading_prefix."""
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith(heading_prefix)]
    if len(starts) != 1:
        raise ValueError(f"expected one heading starting with {heading_prefix!r}")
    body = []
    for line in lines[starts[0] + 1 :]:
        if line.startswith("## "):
            break
        body.append(line)
    return "\n".join(body).strip() + "\n"


def judge_readme(base, rules_body, source_name):
    return (
        base.rstrip("\n")
        + "\n\n## 재생(판정 보조) 사용 규칙\n"
        + f"({source_name}의 '판정 보조 자료' 절과 같은 내용)\n\n"
        + rules_body
    )


def episode_mentions(text, episodes):
    """Failure episode numbers (as standalone numbers or zero-padded) and the word episode."""
    found = []
    lowered = text.lower()
    if "episode" in lowered or "에피소드 번호" in text:
        found.append("episode")
    for e in episodes:
        if f"{e:06d}" in text or re.search(rf"(?<![\d.]){e}(?![\d])", text):
            found.append(str(e))
    return found


def filename_leaks(names, episodes):
    return [n for n in names for e in episodes if f"{e:06d}" in n or f"_{e}." in n] + [
        n for n in names if "episode" in n.lower()
    ]


def bytes_mention_episode(path):
    return b"episode" in Path(path).read_bytes().lower()


def pick_recheck(clip_ids, count, seed):
    rng = np.random.default_rng(seed)
    return sorted(str(c) for c in rng.choice(sorted(clip_ids), size=count, replace=False))


def keep_workers(frames, seconds, serial_seconds_per_frame, min_speedup):
    """Speed-up of the probe batch over the serial trial reference, and whether to keep it."""
    speedup = frames * serial_seconds_per_frame / seconds
    return speedup, speedup >= min_speedup


def hard_link(source, target):
    os.link(source, target)
    if not os.path.samefile(source, target):
        raise RuntimeError(f"{target} is not a hard link of {source}")


def notice_text(new_folder):
    return (
        "# 새 판정 폴더 사용\n\n"
        f"새 판정 폴더 사용: {new_folder}\n\n"
        "이 폴더는 이전 판정 자료다. 판정은 위 새 폴더(재생 영상 포함)에서 판정 GUI로 한다.\n"
        "이 폴더의 기존 파일은 기록된 SHA-256을 지키기 위해 고치지 않았다.\n"
    )


# ---- worker ---------------------------------------------------------------------------------
def render_task(task):
    """Runs in a spawned process: one replay video (single-thread x264) and its sidecar."""
    config = json.loads(Path(task["config_path"]).read_text(encoding="utf-8"))
    clip_config = json.loads(Path(config["clips_config"]["path"]).read_text(encoding="utf-8"))
    began = time.perf_counter()
    rendered = rr.render_replay(
        config,
        clip_config,
        "judge",
        task["joints"],
        task["positions"],
        task["quats"],
        task["fps"],
        task["target"],
        task["layout_path"],
    )
    return {
        "clip_id": task["clip_id"],
        "written": rendered["written"],
        "renderer": rendered["renderer"],
        "seconds": time.perf_counter() - began,
        "height_min": float(rendered["heights"].min()),
        "height_max": float(rendered["heights"].max()),
        "height_finite": bool(np.isfinite(rendered["heights"]).all()),
        "gap_min": float(rendered["contact_gap"].min()),
        "gap_max": float(rendered["contact_gap"].max()),
    }


def render_all(tasks, workers):
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        return list(pool.map(render_task, tasks))


# ---- run ------------------------------------------------------------------------------------
def read_map(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return sorted(csv.DictReader(handle), key=lambda row: row["clip_id"])


def judge(config_path, output_root, command, lockfile):
    if v1.git("status", "--porcelain"):
        raise RuntimeError("working tree has uncommitted changes; commit before rendering")
    base_commit = v1.git("rev-parse", "--verify", "HEAD")
    jc = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("replay-judge-config", jc)
    config = rr.pinned(jc["replay_config"], "replay config")
    validate("replay-config", config)
    model_files = rr.check_model(config["model"])
    envelope = rr.pinned(config["envelope_config"], "envelope config")
    clip_config = rr.pinned(config["clips_config"], "review clips config")
    taxonomy, taxonomy_sha = review.load_taxonomy(jc["taxonomy"]["path"])
    if taxonomy_sha != jc["taxonomy"]["sha256"]:
        raise ValueError("taxonomy differs from the pinned SHA-256")
    notes_path = Path(jc["readme_rules"]["path"])
    if rr.sha256(notes_path) != jc["readme_rules"]["sha256"]:
        raise ValueError("BLINDING_NOTES differs from the pinned SHA-256")
    rules_body = section(notes_path.read_text(encoding="utf-8"), jc["readme_rules"]["heading"])

    source = jc["source_clips_run"]
    source_run = rr.pinned(source["run_json"], "clip run record")
    if rr.sha256(source["clip_map"]["path"]) != source["clip_map"]["sha256"]:
        raise ValueError("clip map differs from the pinned SHA-256")
    source_dir = Path(source["judge_folder"]).expanduser()
    if source_dir.name != source_run["run_id"]:
        raise ValueError("source judge folder is not the folder of the pinned clip run")
    recorded = {Path(g["path"]).name: g["sha256"] for g in source_run["generated_files"]}
    rows = read_map(source["clip_map"]["path"])  # in memory only; never printed or copied
    episodes = [int(r["episode_index"]) for r in rows]
    clip_ids = [r["clip_id"] for r in rows]

    fps = envelope["fps"]
    paths = {k: v1.expand(v["path"]) for k, v in envelope["inputs"].items()}
    meta = data.read_meta(paths["episodes_jsonl"])
    window_problems = []
    for row in rows:
        start, end = clips.pick_window(
            meta[int(row["episode_index"])], fps, clip_config["padding_s"]
        )
        if (start, end) != (int(row["start_frame"]), int(row["end_frame"])):
            window_problems.append(row["clip_id"])
    loaded = data.load_episodes(
        paths["a02_parquet"],
        paths["frame_channels"],
        meta,
        episodes,
        envelope["joints"],
        fps,
        rr.ROOT_CHANNELS,
    )

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{jc['run_label']}-{uuid4().hex[:8]}"
    judge_dir = Path(jc["review_root"]).expanduser() / run_id
    out = Path(output_root) / "A01" / run_id
    (out / "admin").mkdir(parents=True)
    for sub in ("clips", "replays", "reference_examples"):
        (judge_dir / sub).mkdir(parents=True)

    # clips: hard links, checked against the clip map and the clip run record
    clip_problems = []
    for row in rows:
        src = source_dir / "clips" / f"{row['clip_id']}.mp4"
        dst = judge_dir / "clips" / src.name
        hard_link(src, dst)
        digest = rr.sha256(dst)
        if digest != row["sha256"] or digest != recorded.get(src.name):
            clip_problems.append(row["clip_id"])
    # blank sheet: byte copy, same SHA as the source and as recorded at creation
    sheet_src = source_dir / "judge_sheet.csv"
    sheet = judge_dir / "judge_sheet.csv"
    shutil.copyfile(sheet_src, sheet)
    sheet_sha = rr.sha256(sheet)
    columns, sheet_rows = review.read_csv(sheet)
    sheet_errors, sheet_summary = review.validate_sheet(
        columns, sheet_rows, taxonomy, taxonomy_sha, set(clip_ids)
    )
    sheet_ok = (
        sheet_sha == rr.sha256(sheet_src) == recorded.get("judge_sheet.csv")
        and not sheet_errors
        and sheet_summary["judged"] == 0
    )
    readme = judge_dir / "README_JUDGE.md"
    readme.write_text(
        judge_readme(clips.judge_readme(taxonomy, taxonomy_sha), rules_body, notes_path.name),
        encoding="utf-8",
    )
    # normal reference example from the trial run (hard links, checked against its record)
    example = jc["reference_example"]
    trial_run = rr.pinned(example["trial_run_json"], "trial run record")
    trial_summary_path = Path(example["trial_run_json"]["path"]).parent / "trial_summary.json"
    trial_generated = {g["path"]: g["sha256"] for g in trial_run["generated_files"]}
    if rr.sha256(trial_summary_path) != trial_generated.get("trial_summary.json"):
        raise ValueError("trial summary differs from its run record")
    trial_summary = json.loads(trial_summary_path.read_text(encoding="utf-8"))
    trial_dir = Path(example["trial_folder"]).expanduser()
    if trial_dir.name != trial_run["run_id"]:
        raise ValueError("trial folder is not the folder of the pinned trial run")
    stem = f"episode_{int(example['episode']):06d}"
    expected = {
        f"{stem}_ego.mp4": trial_summary["video_sha256"]["ego"],
        f"{stem}{REPLAY_SUFFIX}": trial_summary["video_sha256"]["replay"],
        f"{stem}{LAYOUT_SUFFIX}": trial_summary["replay_layout"]["sha256"],
    }
    example_ok = True
    for name, digest in expected.items():
        hard_link(trial_dir / name, judge_dir / "reference_examples" / name)
        example_ok &= rr.sha256(judge_dir / "reference_examples" / name) == digest

    # replays
    tasks, gravity, filled = [], 0.0, 0
    for row in rows:
        episode = loaded[int(row["episode_index"])]
        positions, quats, gaps, error = rr.prepare(
            episode, int(row["start_frame"]), int(row["end_frame"])
        )
        gravity, filled = max(gravity, error), filled + gaps
        tasks.append(
            {
                "clip_id": row["clip_id"],
                "config_path": str(Path(jc["replay_config"]["path"]).resolve()),
                "joints": envelope["joints"],
                "positions": positions,
                "quats": quats,
                "fps": fps,
                "target": str(judge_dir / "replays" / f"{row['clip_id']}{REPLAY_SUFFIX}"),
                "layout_path": str(judge_dir / "replays" / f"{row['clip_id']}{LAYOUT_SUFFIX}"),
            }
        )
    par = jc["parallel"]
    probe = tasks[: par["probe_clips"]]
    began = time.perf_counter()
    results = render_all(probe, par["initial_workers"])
    probe_seconds = time.perf_counter() - began
    probe_frames = sum(r["written"] for r in results)
    speedup, keep = keep_workers(
        probe_frames,
        probe_seconds,
        par["serial_reference_seconds_per_frame"],
        par["min_speedup_to_keep"],
    )
    workers = par["initial_workers"] if keep else par["fallback_workers"]
    print(
        f"probe: {len(probe)} clips, {probe_seconds:.0f} s, speed-up {speedup:.2f}"
        f" -> {workers} workers",
        flush=True,
    )
    began = time.perf_counter()
    results += render_all(tasks[len(probe) :], workers)
    rest_seconds = time.perf_counter() - began
    print(f"rendered {len(results)} replays", flush=True)

    # determinism: re-render a seeded random subset and compare SHA-256
    recheck_ids = pick_recheck(clip_ids, jc["recheck"]["count"], jc["recheck"]["seed"])
    recheck = []
    with tempfile.TemporaryDirectory() as folder:
        again = [
            t
            | {
                "target": str(Path(folder) / Path(t["target"]).name),
                "layout_path": str(Path(folder) / Path(t["layout_path"]).name),
            }
            for t in tasks
            if t["clip_id"] in recheck_ids
        ]
        render_all(again, min(workers, len(again)))
        for t in again:
            first = rr.sha256(judge_dir / "replays" / Path(t["target"]).name)
            recheck.append((t["clip_id"], first, rr.sha256(t["target"])))
    print("re-render check done", flush=True)

    # frame counts: replay == clip == window
    by_id = {r["clip_id"]: r for r in results}
    frame_problems = []
    replay_rows = []
    for row in rows:
        cid = row["clip_id"]
        replay_path = judge_dir / "replays" / f"{cid}{REPLAY_SUFFIX}"
        replay_frames = clips.frame_count(replay_path)
        clip_frames = clips.frame_count(judge_dir / "clips" / f"{cid}.mp4")
        window = int(row["end_frame"]) - int(row["start_frame"])
        if not replay_frames == clip_frames == window == by_id[cid]["written"]:
            frame_problems.append(cid)
        replay_rows.append(
            {
                "clip_id": cid,
                "episode_index": row["episode_index"],
                "frames": replay_frames,
                "clip_frames": clip_frames,
                "seconds": round(by_id[cid]["seconds"], 1),
                "pelvis_height_min_m": round(by_id[cid]["height_min"], 4),
                "pelvis_height_max_m": round(by_id[cid]["height_max"], 4),
                "replay_sha256": rr.sha256(replay_path),
                "layout_sha256": rr.sha256(replay_path.with_name(f"{cid}{LAYOUT_SUFFIX}")),
            }
        )
    replay_map = out / "admin" / "replay_map.csv"
    review.write_csv(replay_map, list(replay_rows[0]), replay_rows)

    # leak checks: file names, video metadata/bytes, sidecars, README, on-screen texts
    judge_files = sorted(p for p in judge_dir.rglob("*") if p.is_file())
    outside_examples = [
        p.name for p in judge_files if "reference_examples" not in p.relative_to(judge_dir).parts
    ]
    example_names = sorted(p.name for p in (judge_dir / "reference_examples").iterdir())
    name_leaks = filename_leaks(outside_examples, episodes) + [
        n for n in example_names for e in episodes if f"{e:06d}" in n
    ]
    byte_leaks = [
        p.name for p in sorted((judge_dir / "replays").iterdir()) if bytes_mention_episode(p)
    ]
    sidecar_leaks = [
        p.name
        for p in sorted((judge_dir / "replays").glob(f"*{LAYOUT_SUFFIX}"))
        if episode_mentions(p.read_text(encoding="utf-8"), episodes)
    ]
    # In-video texts plus the limitation text (drawn in the video or shown as the GUI label).
    screen_texts = list(
        dict.fromkeys([config["banner"]["text"], *rr.screen_texts(config, "judge")])
    )
    screen_leaks = [t for t in screen_texts if episode_mentions(t, episodes)]
    readme_leaks = episode_mentions(readme.read_text(encoding="utf-8"), episodes)
    metadata_leaks = []
    for p in sorted((judge_dir / "replays").glob(f"*{REPLAY_SUFFIX}")):
        tags = rr.video_tags(p)
        if episode_mentions(json.dumps(tags, ensure_ascii=False), episodes):
            metadata_leaks.append(p.name)

    top_level = {p.name for p in judge_dir.iterdir()}
    replay_names = {p.name for p in (judge_dir / "replays").iterdir()}
    expected_replays = {f"{c}{s}" for c in clip_ids for s in (REPLAY_SUFFIX, LAYOUT_SUFFIX)}
    clip_names = {p.name for p in (judge_dir / "clips").iterdir()}

    # notices beside the README of every earlier judge/rerate folder (existing files untouched)
    notices = []
    for root in jc["notice"]["search_roots"]:
        for old_readme in sorted(Path(root).expanduser().rglob("README_JUDGE.md")):
            folder = old_readme.parent
            if folder.resolve().is_relative_to(judge_dir.resolve()):
                continue
            target = folder / jc["notice"]["file_name"]
            if target.exists():
                target.unlink()  # earlier notice pointing to an older new folder
            target.write_text(notice_text(judge_dir), encoding="utf-8")
            notices.append(target)

    dirty = v1.git("status", "--porcelain")
    gravity_ok = gravity < config["checks"]["gravity_max_error"]
    heights_ok = all(r["height_finite"] for r in results)
    low, high = min(r["height_min"] for r in results), max(r["height_max"] for r in results)
    gap_low, gap_high = min(r["gap_min"] for r in results), max(r["gap_max"] for r in results)
    renderers = sorted({r["renderer"] for r in results})
    tests = [
        ("model-files-match-sha256sums", True, f"{model_files} files"),
        (
            "clips-hard-linked-and-match-clip-run",
            not clip_problems and clip_names == {f"{c}.mp4" for c in clip_ids},
            f"{len(clip_names)} clips; mismatches {len(clip_problems)}",
        ),
        (
            "blank-sheet-byte-copy",
            sheet_ok,
            f"sha256 {sheet_sha}; judged rows {sheet_summary.get('judged')}",
        ),
        (
            "clip-windows-match-pick-phase",
            not window_problems,
            f"{len(rows) - len(window_problems)} of {len(rows)} windows",
        ),
        (
            "replay-frames-match-clip-frames",
            not frame_problems,
            f"{len(rows) - len(frame_problems)} of {len(rows)} clips equal",
        ),
        (
            "root-orientation-convention",
            gravity_ok,
            f"max |R^T g - projected_gravity| = {gravity:.2e} over all clips",
        ),
        (
            "pelvis-height-finite",
            heights_ok,
            f"display-only height {low:.3f}..{high:.3f} m; lowest contact point after"
            f" smoothing {gap_low:+.4f}..{gap_high:+.4f} m",
        ),
        (
            "rerender-same-sha256",
            all(a == b for _, a, b in recheck),
            "; ".join(f"{c} {'same' if a == b else 'DIFFERENT'} {a[:12]}" for c, a, b in recheck),
        ),
        (
            "no-episode-in-judge-filenames",
            not name_leaks,
            f"checked {len(judge_files)} files",
        ),
        (
            "no-episode-in-video-metadata-or-bytes",
            not metadata_leaks and not byte_leaks,
            f"checked {len(clip_ids)} replay videos (tags and raw bytes)",
        ),
        (
            "no-episode-in-sidecars-readme-screen-text",
            not sidecar_leaks and not readme_leaks and not screen_leaks,
            f"{len(clip_ids)} sidecars, README, {len(screen_texts)} on-screen texts",
        ),
        (
            "reference-example-matches-trial",
            example_ok and example_names == sorted(expected),
            f"{trial_run['run_id']}: {', '.join(sorted(expected))}",
        ),
        (
            "judge-folder-contents",
            top_level == JUDGE_TOP_LEVEL and replay_names == expected_replays,
            f"top level {sorted(top_level)}; {len(replay_names)} replay files",
        ),
        (
            "clean-working-tree",
            not dirty and v1.git("rev-parse", "--verify", "HEAD") == base_commit,
            f"commit {base_commit}" + ("; uncommitted changes" if dirty else ""),
        ),
    ]
    generated = [
        {"path": str(p), "sha256": rr.sha256(p)}
        for p in sorted(judge_dir.rglob("*"))
        if p.is_file() and p.parent.name != "clips"
    ]
    generated += [{"path": str(p), "sha256": rr.sha256(p)} for p in notices]
    generated.append({"path": "admin/replay_map.csv", "sha256": rr.sha256(replay_map)})
    record = {
        "schema_version": "0.1.0",
        "analysis_id": "A01",
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": base_commit,
        "data_category": envelope["data_category"],
        "inputs": [
            {
                "source": envelope["inputs"][k]["path"],
                "version": envelope["inputs"][k]["version"],
                "sha256": v1.sha256(paths[k]),
            }
            for k in ("a02_parquet", "frame_channels", "episodes_jsonl")
        ]
        + [
            {
                "source": f"{config['model']['source']['repository']} {config['model']['path']}",
                "version": config["model"]["source"]["commit"],
                "sha256": config["model"]["sha256sums_sha256"],
            },
            {
                "source": source["clip_map"]["path"],
                "version": source_run["run_id"],
                "sha256": source["clip_map"]["sha256"],
            },
            {
                "source": source["run_json"]["path"],
                "version": source_run["run_id"],
                "sha256": source["run_json"]["sha256"],
            },
            {
                "source": jc["replay_config"]["path"],
                "version": "replay config",
                "sha256": jc["replay_config"]["sha256"],
            },
            {"source": str(notes_path), "version": "replay rules", "sha256": rr.sha256(notes_path)},
            {
                "source": jc["taxonomy"]["path"],
                "version": taxonomy["version"],
                "sha256": taxonomy_sha,
            },
            {
                "source": example["trial_run_json"]["path"],
                "version": trial_run["run_id"],
                "sha256": example["trial_run_json"]["sha256"],
            },
        ],
        "config": {"path": str(config_path), "sha256": rr.sha256(config_path)},
        "command": [sys.executable, "-m", "g1_failure", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": v1.sha256(lockfile)},
        },
        "results": {
            "status": "PASS" if all(ok for _, ok, _ in tests) else "FAIL",
            "summary": (
                f"{len(results)} judge replays and new judge folder {judge_dir.name};"
                f" probe {len(probe)} clips {probe_seconds:.0f} s (speed-up {speedup:.2f}),"
                f" then {workers} workers {rest_seconds:.0f} s; renderer {', '.join(renderers)}"
            ),
        },
        "generated_files": generated,
        "tests": [
            {"name": n, "status": "PASS" if ok else "FAIL", "evidence": e} for n, ok, e in tests
        ],
        "limitations": [
            "Kinematic replay only: no object, horizontal pelvis position fixed, no physics or"
            " contact; pelvis height is a display-only estimate, not an analysis metric.",
            "Replays are support only; the video is the primary evidence (BLINDING_NOTES).",
            f"{filled} frames with missing joint values held from the previous frame (all clips).",
            "The clip-to-episode map stays in the clip run admin folder and admin/replay_map.csv"
            " here; the judge folder carries no episode information.",
            f"Judge folder outside the repository: {judge_dir}",
            "Earlier judge and rerate folders got a separate notice file; their existing files"
            " (recorded by SHA-256) were not changed.",
        ],
        "next_stage_ready": False,
    }
    validate("run", record)
    clips.write_json(out / "run.json", record)
    return out, judge_dir
