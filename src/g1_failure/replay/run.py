"""review-replay: kinematic replay videos for judging support.

Trial mode renders one normal reference episode (front, side, top and an approximate head
camera) together with the ego-view clip of the same window, cut exactly like the judge clips,
so the replay can be checked against the video before any failure episode is rendered.
"""

import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.reference import calibrate as v1
from g1_failure.reference import channel_audit as ca
from g1_failure.reference import data
from g1_failure.reference import split as sp
from g1_failure.replay import kinematic as km
from g1_failure.taxonomy import clips
from g1_failure.validation import validate

ROOT_CHANNELS = ("root_orientation_wxyz", "projected_gravity")


def sha256(path):
    return hashlib.sha256(Path(path).expanduser().read_bytes()).hexdigest()


def check_model(model):
    """Pinned SHA256SUMS and every listed model file (URDF and meshes) must match."""
    root = Path(model["mesh_root"]).expanduser()
    sums = root / "SHA256SUMS"
    if sha256(sums) != model["sha256sums_sha256"]:
        raise ValueError("model SHA256SUMS differs from the pinned SHA-256")
    bad = []
    count = 0
    for line in sums.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        count += 1
        if sha256(root / name) != digest:
            bad.append(name)
    if bad:
        raise ValueError(f"model files differ from SHA256SUMS: {bad[:5]}")
    return count


def find_video(raw_root, extra_roots, video_key, episode):
    """Source video from the raw archive or an approved extra folder, checked against the
    LFS sha256 of the published tree snapshot (raw archive _provenance/video-tree.json)."""
    relative = f"videos/chunk-000/{video_key}/episode_{int(episode):06d}.mp4"
    tree = json.loads((Path(raw_root) / "_provenance" / "video-tree.json").read_text())
    expected = {item["path"]: item.get("lfs", {}).get("oid") for item in tree}.get(relative)
    if expected is None:
        raise ValueError(f"{relative} is not in the published video tree snapshot")
    for root in [Path(raw_root), *(Path(r).expanduser() for r in extra_roots)]:
        path = root / relative
        if path.exists():
            if sha256(path) != expected:
                raise ValueError(f"{path} differs from the LFS sha256 in video-tree.json")
            return path, expected
    raise FileNotFoundError(f"{relative} not found in the raw archive or extra video roots")


def video_tags(path):
    """Container and stream tags (ffprobe) for the metadata leak check."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format_tags:stream_tags", "-of", "json",
         str(path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return json.loads(result.stdout)


def pinned(entry, label):
    if sha256(entry["path"]) != entry["sha256"]:
        raise ValueError(f"{label} differs from the pinned SHA-256")
    return json.loads(Path(entry["path"]).read_text(encoding="utf-8"))


def labels(config, names, columns, folder):
    """Text files for drawtext: one label per tile and the limitation banner."""
    width, height = config["render"]["tile_width"], config["render"]["tile_height"]
    items = []
    for i, name in enumerate(names):
        path = folder / f"label_{name}.txt"
        path.write_text(config["cameras"][name]["label"], encoding="utf-8")
        col, row = i % columns, i // columns
        items.append(
            {
                "path": path,
                "x": f"{col * width + width}-tw-8",
                "y": str(row * height + 8),
                "size": 20,
            }
        )
    if config["banner"]["placement"] == "video":
        banner = folder / "banner.txt"
        banner.write_text(config["banner"]["text"], encoding="utf-8")
        items.append({"path": banner, "x": "(w-tw)/2", "y": "h-th-10", "size": 22})
    return items


def screen_texts(config, layout):
    """Every text drawn into a replay video of this layout (for the leak check)."""
    texts = [config["cameras"][n]["label"] for n in config["layouts"][layout]["cameras"]]
    if config["banner"]["placement"] == "video":
        texts.insert(0, config["banner"]["text"])
    return texts


def prepare(episode, start, end):
    rows = km.window_rows(episode.frame, start, end)
    positions, filled = km.hold_missing(episode.position[rows])
    quats = episode.extra["root_orientation_wxyz"][rows]
    gravity = km.gravity_error(quats, episode.extra["projected_gravity"][rows])
    return positions, km.heading_relative(quats), filled, gravity


def render_replay(
    config, clip_config, layout, joints, positions, quats, fps, target, layout_path, coverage=False
):
    """Render one replay video and its tile-layout sidecar (shared by trial and judge modes).

    Pelvis height: lowest foot/knee mesh point on the floor, then the configured moving
    median (display only). Cameras with track = pelvis_height follow that height. With
    coverage, also measures the robot's vertical share of the tracked tiles (display check).
    Returns the frame count, renderer and height arrays."""
    names = config["layouts"][layout]["cameras"]
    columns = config["layouts"][layout]["columns"]
    scene = km.Scene(config["model"], config["render"], config["cameras"], names, config["scene"])
    renderer = scene.gl_renderer()
    height_config = config["pelvis_height"]
    at_zero = km.qpos_frames(scene.qposadr, scene.model.nq, joints, positions, quats, 0.0)
    lowest = scene.lowest_points(at_zero, height_config["contact_bodies"])
    heights, raw_heights = km.ground_heights(lowest, height_config["smoothing"]["frames"])
    qpos = km.qpos_frames(scene.qposadr, scene.model.nq, joints, positions, quats, heights)
    overlay = {"frame_font": clip_config["overlay"]["font"], "text_font": config["banner"]["font"]}
    covered = {}
    if coverage:
        tracked = [n for n in names if config["cameras"][n].get("track") == "pelvis_height"]
        step = config["checks"]["coverage_every_frames"]
        covered = scene.vertical_coverage(qpos, heights, tracked, step)
    with tempfile.TemporaryDirectory() as folder:
        written = km.render_video(
            scene,
            qpos,
            heights,
            target,
            columns,
            fps,
            overlay,
            clip_config["encoder"],
            labels(config, names, columns, Path(folder)),
        )
    scene.close()
    sidecar = km.layout_sidecar(
        names,
        {name: config["cameras"][name]["label"] for name in names},
        columns,
        config["render"]["tile_width"],
        config["render"]["tile_height"],
    )
    Path(layout_path).write_text(
        json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {
        "written": written,
        "renderer": renderer,
        "heights": heights,
        "raw_heights": raw_heights,
        # After smoothing the lowest contact point sits at lowest + height (0 before smoothing).
        "contact_gap": lowest + heights,
        "coverage": covered,
    }


def trial(config_path, output_root, command, lockfile):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("replay-config", config)
    model_files = check_model(config["model"])
    envelope = pinned(config["envelope_config"], "envelope config")
    clip_config = pinned(config["clips_config"], "review clips config")
    split = sp.load_split(envelope["split_path"])
    episode_id = config["trial"]["episode"]
    sp.require_allowed([episode_id], split, ["reference"])
    fps = envelope["fps"]
    paths = {k: v1.expand(v["path"]) for k, v in envelope["inputs"].items()}
    meta = data.read_meta(paths["episodes_jsonl"])
    start, end = clips.pick_window(meta[episode_id], fps, clip_config["padding_s"])
    episode = data.load_episodes(
        paths["a02_parquet"],
        paths["frame_channels"],
        meta,
        [episode_id],
        envelope["joints"],
        fps,
        ROOT_CHANNELS,
    )[episode_id]
    positions, quats, filled, gravity = prepare(episode, start, end)
    raw_root = ca.raw_root_for(paths["episodes_jsonl"])
    source, source_sha = find_video(
        raw_root, config["trial"].get("extra_video_roots", []), clip_config["video_key"], episode_id
    )

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{config['run_label']}-trial-{uuid4().hex[:8]}"
    out = Path(output_root) / "A01" / run_id
    out.mkdir(parents=True)
    video_dir = Path(config["trial"]["output_root"]).expanduser() / run_id
    video_dir.mkdir(parents=True)
    replay = video_dir / f"episode_{episode_id:06d}_replay.mp4"
    ego = video_dir / f"episode_{episode_id:06d}_ego.mp4"
    layout_path = video_dir / f"episode_{episode_id:06d}_replay_layout.json"
    rendered = render_replay(
        config,
        clip_config,
        "trial",
        envelope["joints"],
        positions,
        quats,
        fps,
        replay,
        layout_path,
        coverage=True,
    )
    coverage, cut_off = rendered["coverage"]
    min_cover = config["checks"]["min_vertical_coverage"]
    written, renderer = rendered["written"], rendered["renderer"]
    heights, raw_heights = rendered["heights"], rendered["raw_heights"]
    contact_gap = rendered["contact_gap"]
    height_config = config["pelvis_height"]
    subprocess.run(
        clips.ffmpeg_command(
            source, ego, start, end, fps, clip_config["overlay"], clip_config["encoder"]
        ),
        check=True,
    )
    replay_frames, ego_frames = clips.frame_count(replay), clips.frame_count(ego)
    shutil.copyfile(config_path, out / "replay_config.json")
    summary = {
        "episode": episode_id,
        "log_window": [start, end],
        "clip_frames": end - start,
        "replay_frames": replay_frames,
        "ego_frames": ego_frames,
        "filled_frames": filled,
        "gravity_max_error": gravity,
        "gl_renderer": renderer,
        "pelvis_height_display_only": {
            "method": height_config["method"],
            "contact_bodies": height_config["contact_bodies"],
            "smoothing_frames": height_config["smoothing"]["frames"],
            "smoothed_min_m": round(float(heights.min()), 4),
            "smoothed_max_m": round(float(heights.max()), 4),
            "raw_min_m": round(float(raw_heights.min()), 4),
            "raw_max_m": round(float(raw_heights.max()), 4),
            "contact_gap_after_smoothing_m": [
                round(float(contact_gap.min()), 4),
                round(float(contact_gap.max()), 4),
            ],
        },
        "tracked_view_vertical_coverage": {
            name: {
                "sampled_every_frames": config["checks"]["coverage_every_frames"],
                "samples": int(len(values)),
                "min": round(float(values.min()), 3),
                "p10": round(float(np.percentile(values, 10)), 3),
                "median": round(float(np.median(values)), 3),
                "max": round(float(values.max()), 3),
                "below_target": int((values < min_cover).sum()),
                "cut_off": int(cut_off[name].sum()),
            }
            for name, values in coverage.items()
        },
        "videos": {"replay": str(replay), "ego": str(ego)},
        "video_sha256": {"replay": sha256(replay), "ego": sha256(ego)},
        "replay_layout": {"path": str(layout_path), "sha256": sha256(layout_path)},
    }
    (out / "trial_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tests = [
        ("model-files-match-sha256sums", True, f"{model_files} files"),
        ("trial-episode-is-reference", True, f"episode {episode_id}"),
        (
            "frame-counts-match-clip-window",
            replay_frames == ego_frames == written == end - start,
            f"replay {replay_frames}, ego {ego_frames}, window {end - start}",
        ),
        (
            "pelvis-height-finite",
            bool(np.isfinite(heights).all()),
            f"display-only height {heights.min():.3f}..{heights.max():.3f} m; lowest contact"
            f" point after smoothing {contact_gap.min():+.4f}..{contact_gap.max():+.4f} m",
        ),
        (
            "tracked-views-robot-not-cut-off",
            not any(v.any() for v in cut_off.values()),
            "; ".join(
                f"{n} {int(v.sum())}/{len(v)} sampled frames touch the edge"
                for n, v in cut_off.items()
            ),
        ),
        (
            f"tracked-views-vertical-coverage-at-least-{min_cover}",
            all((v >= min_cover).all() for v in coverage.values()),
            "; ".join(
                f"{n} min {v.min():.2f} median {np.median(v):.2f},"
                f" {int((v < min_cover).sum())}/{len(v)} sampled frames below {min_cover}"
                for n, v in coverage.items()
            ),
        ),
        (
            "root-orientation-convention",
            gravity < config["checks"]["gravity_max_error"],
            f"max |R^T g - projected_gravity| = {gravity:.2e}",
        ),
    ]
    record = {
        "schema_version": "0.1.0",
        "analysis_id": "A01",
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": v1.git("rev-parse", "--verify", "HEAD"),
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
                "source": f"raw videos/{clip_config['video_key']}/episode_{episode_id:06d}.mp4",
                "version": envelope["inputs"]["episodes_jsonl"]["version"],
                "sha256": source_sha,
            },
        ],
        "config": {"path": str(config_path), "sha256": sha256(config_path)},
        "command": [sys.executable, "-m", "g1_failure", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": v1.sha256(lockfile)},
        },
        "results": {
            "status": "PASS" if all(ok for _, ok, _ in tests) else "FAIL",
            "summary": f"trial replay of normal reference episode {episode_id}; {renderer}",
        },
        "generated_files": [
            {"path": p.name, "sha256": sha256(p)} for p in sorted(out.iterdir()) if p.is_file()
        ],
        "tests": [
            {"name": n, "status": "PASS" if ok else "FAIL", "evidence": e} for n, ok, e in tests
        ],
        "limitations": [
            "Kinematic replay only: no object, horizontal pelvis position fixed, no physics or"
            " contact.",
            "Pelvis height is a display-only estimate (lowest foot/knee mesh point on the floor,"
            f" {height_config['smoothing']['frames']}-frame moving median); it is not an analysis"
            " metric.",
            "Heading is relative to the first clip frame. The head camera uses the data card mount"
            " (torso frame (0.06, 0.00, 0.45) m, 47.6 deg down) and a nominal D435i vertical field"
            " of view; it is not a calibrated ego camera (no intrinsics in the card).",
            "Front and side cameras follow the display-only pelvis height; the limitation text is"
            " a GUI label, not drawn into the video.",
            f"Videos are stored outside the repository: {video_dir}",
            f"Ego source video: {source.parent.parent.parent.parent.name}/... (LFS sha256 match).",
            f"{filled} frames with missing joint values held from the previous frame.",
        ],
        "next_stage_ready": False,
    }
    if v1.git("status", "--porcelain"):
        record["limitations"].append(
            "Working tree had uncommitted changes; git_commit_sha is the base commit."
        )
    validate("run", record)
    (out / "run.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out, video_dir
