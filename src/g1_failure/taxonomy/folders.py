"""Extra taxonomy-v1 judge folders: a blind self re-rating folder and a natural-failure folder.

review-rerate-folder
    The rerate selection of the final clip run (8 clips) gets new seeded random clip IDs.
    Clips, replays and their tile-layout sidecars are hard links to the replay judge folder
    (702c2aa6); nothing there is modified. The folder holds a blank sheet only: no first
    judgement, no earlier clip ID and no new-to-old map (that map stays in the run's admin
    folder under outputs/).

review-natural-folder
    Natural-failure candidates (normal-split episodes judged C3 failures by team member 2)
    mixed with seeded randomly chosen normal episodes that team member 2 judged clean (C3
    success, reference split only). Two-stage judging: a blank clip_outcomes.csv (stage 1,
    is there a failure?) sits next to the unchanged blank taxonomy sheet (stage 2, YES clips
    only). Clips are cut with the review-clips settings; replays use the judge replay
    settings. Source videos must already sit in the extra video folder with the pinned
    SHA-256 (downloaded only after approval). The clip-to-episode map stays in admin/.

Both folders open in review-gui with the same taxonomy v1 file. Folders named in the GUI
config's never_write list are refused as output.
"""

import json
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.reference import calibrate as v1
from g1_failure.reference import data
from g1_failure.replay import judge as rj
from g1_failure.replay import run as rr
from g1_failure.taxonomy import clips, outcomes, review
from g1_failure.taxonomy.gui import Session
from g1_failure.validation import validate

CLIP_ID = re.compile(r"R-[0-9a-f]{6}")
FOLDER_TOP_LEVEL = {"clips", "replays", "reference_examples", "judge_sheet.csv", "README_JUDGE.md"}


# ---- pure helpers (synthetic tests) -------------------------------------------------------
def expand(path):
    return Path(path).expanduser()


def pinned_file(entry, label):
    path = expand(entry["path"])
    if review.sha256(path) != entry["sha256"]:
        raise ValueError(f"{label} differs from the pinned SHA-256")
    return path


def new_clip_ids(count, seed, taken):
    """count seeded random IDs R-xxxxxx, none of them in taken, in random order."""
    rng = np.random.default_rng(seed)
    taken = set(taken)
    ids = []
    while len(ids) < count:
        candidate = f"R-{int(rng.integers(0, 16**6)):06x}"
        if candidate not in taken and candidate not in ids:
            ids.append(candidate)
    rng.shuffle(ids)
    return ids


def select_normals(pool, seed, count, exclude=()):
    candidates = sorted(set(pool) - set(exclude))
    if count > len(candidates):
        raise ValueError("normal count exceeds the eligible pool")
    rng = np.random.default_rng(seed)
    return sorted(int(e) for e in rng.choice(candidates, size=count, replace=False))


def ids_in_names(roots):
    """Every R-xxxxxx found in file names under the given roots."""
    found = set()
    for root in roots:
        root = expand(root)
        if root.is_dir():
            for path in root.rglob("*"):
                found.update(CLIP_ID.findall(path.name))
    return found


def mentions(data_bytes, needles):
    return sorted(n for n in needles if n.encode() in data_bytes)


def episode_refs(text, episodes):
    """Episode numbers written as episode numbers (zero-padded or after an episode word).

    Plain small numbers are not flagged: the README and sidecars hold many unrelated small
    numbers (fps, tile sizes), so a bare-number rule would only produce false alarms here.
    """
    found = []
    for e in episodes:
        word = rf"(?i)(episode|에피소드|ep)[\s_#:-]*0*{e}(?!\d)"
        if f"{e:06d}" in text or re.search(word, text):
            found.append(e)
    return found


def notes_section(title, lines):
    return f"\n## {title}\n\n" + "".join(f"- {line}\n" for line in lines)


def refuse_never_write(folder, gui_config):
    for name in gui_config["never_write"]:
        if name in Path(folder).parts:
            raise ValueError(f"output folder {folder} is the never_write folder {name}")


# ---- shared steps -------------------------------------------------------------------------
def start(config_path, schema):
    if v1.git("status", "--porcelain"):
        raise RuntimeError("working tree has uncommitted changes; commit before building")
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate(schema, config)
    taxonomy, taxonomy_sha = review.load_taxonomy(config["taxonomy"]["path"])
    if taxonomy_sha != config["taxonomy"]["sha256"]:
        raise ValueError("taxonomy differs from the pinned SHA-256")
    gui_path = pinned_file(config["gui_config"], "GUI config")
    gui_config = json.loads(gui_path.read_text(encoding="utf-8"))
    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{config['run_label']}-{uuid4().hex[:8]}"
    judge_dir = expand(config["review_root"]) / run_id
    refuse_never_write(judge_dir, gui_config)
    return config, taxonomy, taxonomy_sha, gui_path, executed_at, run_id, judge_dir


def link_examples(config, judge_dir):
    """Hard links of the normal reference example, checked against the trial record."""
    example = config["reference_example"]
    trial_run = rr.pinned(
        {
            "path": str(expand(example["trial_run_json"]["path"])),
            "sha256": example["trial_run_json"]["sha256"],
        },
        "trial run record",
    )
    summary_path = expand(example["trial_run_json"]["path"]).parent / "trial_summary.json"
    recorded = {g["path"]: g["sha256"] for g in trial_run["generated_files"]}
    if review.sha256(summary_path) != recorded.get("trial_summary.json"):
        raise ValueError("trial summary differs from its run record")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    trial_dir = expand(example["trial_folder"])
    stem = f"episode_{int(example['episode']):06d}"
    expected = {
        f"{stem}_ego.mp4": summary["video_sha256"]["ego"],
        f"{stem}{rj.REPLAY_SUFFIX}": summary["video_sha256"]["replay"],
        f"{stem}{rj.LAYOUT_SUFFIX}": summary["replay_layout"]["sha256"],
    }
    ok = True
    for name, digest in expected.items():
        rj.hard_link(trial_dir / name, judge_dir / "reference_examples" / name)
        ok &= review.sha256(judge_dir / "reference_examples" / name) == digest
    return ok, trial_run, sorted(expected)


def gui_opens(judge_dir, gui_path, clip_ids, two_stage=False):
    try:
        session = Session(judge_dir, gui_path)
    except Exception as error:  # noqa: BLE001 - reported as a failed check
        return False, f"{type(error).__name__}: {error}"
    ok = session.mode == "judge" and sorted(c["clip_id"] for c in session.clips) == sorted(clip_ids)
    ok &= (session.outcomes is not None) == two_stage
    replays = sum(1 for c in session.clips if c["replay"])
    stage = "two-stage" if session.outcomes is not None else "one-stage"
    return ok, f"mode {session.mode} {stage}; {len(session.clips)} clips, {replays} with replay"


def role(episode, candidates, consistency_only):
    if episode in consistency_only:
        return "natural_failure_candidate_consistency_recheck"
    return "natural_failure_candidate" if episode in candidates else "c3_success_normal"


def record(
    config,
    config_path,
    run_id,
    executed_at,
    inputs,
    tests,
    generated,
    summary,
    limits,
    command,
    lockfile,
    data_category,
):
    rec = {
        "schema_version": "0.1.0",
        "analysis_id": config["analysis_id"],
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": v1.git("rev-parse", "--verify", "HEAD"),
        "data_category": data_category,
        "inputs": inputs,
        "config": {"path": str(config_path), "sha256": review.sha256(config_path)},
        "command": [sys.executable, "-m", "g1_failure", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": review.sha256(lockfile)},
        },
        "results": {
            "status": "PASS" if all(ok for _, ok, _ in tests) else "FAIL",
            "summary": summary,
        },
        "generated_files": generated,
        "tests": [
            {"name": n, "status": "PASS" if ok else "FAIL", "evidence": e} for n, ok, e in tests
        ],
        "limitations": limits,
        "next_stage_ready": False,
    }
    validate("run", rec)
    return rec


# ---- review-rerate-folder -----------------------------------------------------------------
def rerate_folder(config_path, output_root, command, lockfile):
    config, taxonomy, taxonomy_sha, gui_path, executed_at, run_id, judge_dir = start(
        config_path, "rerate-folder-config"
    )
    base_commit = v1.git("rev-parse", "--verify", "HEAD")
    source = config["source_judge"]
    source_run_path = pinned_file(source["run_json"], "source judge run record")
    source_run = json.loads(source_run_path.read_text(encoding="utf-8"))
    source_dir = expand(source["folder"])
    if source_dir.name != source_run["run_id"]:
        raise ValueError("source judge folder is not the folder of the pinned run")
    clip_run = json.loads(pinned_file(config["clip_run_json"], "clip run record").read_text())
    selection_path = pinned_file(config["rerate_selection"], "rerate selection")
    # in memory only: old clip IDs are never written to the judge folder or printed
    _, selection = review.read_csv(selection_path)
    old_ids = sorted(row["clip_id"] for row in selection)
    non_blind = sum(row["non_blind"] == "true" for row in selection)
    recorded = {Path(g["path"]).name: g["sha256"] for g in source_run["generated_files"]}
    recorded_clips = {Path(g["path"]).name: g["sha256"] for g in clip_run["generated_files"]}

    taken = ids_in_names(config["id_search_roots"]) | set(old_ids)
    new_ids = new_clip_ids(len(old_ids), config["id_seed"], taken)
    pairs = list(zip(old_ids, new_ids, strict=True))
    out = Path(output_root) / config["analysis_id"] / run_id
    (out / "admin").mkdir(parents=True)
    for sub in ("clips", "replays", "reference_examples"):
        (judge_dir / sub).mkdir(parents=True)

    link_problems = []
    for old, new in pairs:
        links = [
            (
                source_dir / "clips" / f"{old}.mp4",
                judge_dir / "clips" / f"{new}.mp4",
                recorded_clips.get(f"{old}.mp4"),
            ),
            (
                source_dir / "replays" / f"{old}{rj.REPLAY_SUFFIX}",
                judge_dir / "replays" / f"{new}{rj.REPLAY_SUFFIX}",
                recorded.get(f"{old}{rj.REPLAY_SUFFIX}"),
            ),
            (
                source_dir / "replays" / f"{old}{rj.LAYOUT_SUFFIX}",
                judge_dir / "replays" / f"{new}{rj.LAYOUT_SUFFIX}",
                recorded.get(f"{old}{rj.LAYOUT_SUFFIX}"),
            ),
        ]
        for src, dst, digest in links:
            rj.hard_link(src, dst)
            if digest is None or review.sha256(dst) != digest:
                link_problems.append(new)
    example_ok, trial_run, example_names = link_examples(config, judge_dir)

    sheet = judge_dir / "judge_sheet.csv"
    review.write_csv(sheet, review.SHEET_COLUMNS, clips.blank_sheet_rows(new_ids, taxonomy_sha))
    base_readme = (source_dir / "README_JUDGE.md").read_text(encoding="utf-8")
    readme = judge_dir / "README_JUDGE.md"
    readme.write_text(
        base_readme.rstrip("\n")
        + "\n"
        + notes_section(config["readme_title"], config["readme_notes"]),
        encoding="utf-8",
    )
    rerate_map = out / "admin" / "rerate_map.csv"
    review.write_csv(
        rerate_map,
        ["new_clip_id", "source_clip_id"],
        [{"new_clip_id": n, "source_clip_id": o} for o, n in sorted(pairs, key=lambda p: p[1])],
    )

    # leak checks: earlier clip IDs anywhere in the folder (names, text, video bytes)
    every_old = ids_in_names([source_dir / "clips"])
    files = sorted(p for p in judge_dir.rglob("*") if p.is_file())
    leaks = [
        p.name
        for p in files
        if CLIP_ID.findall(p.name)
        and set(CLIP_ID.findall(p.name)) & every_old
        or mentions(p.read_bytes(), every_old)
    ]
    first_judgement = [
        p.name
        for p in files
        if p.name.startswith(("gui_drafts", "judge_sheet_")) or "backup" in p.name
    ]
    columns, rows = review.read_csv(sheet)
    sheet_errors, sheet_summary = review.validate_sheet(
        columns, rows, taxonomy, taxonomy_sha, set(new_ids)
    )
    opens, opens_evidence = gui_opens(judge_dir, gui_path, new_ids)
    top_level = {p.name for p in judge_dir.iterdir()}
    dirty = v1.git("status", "--porcelain")
    tests = [
        ("rerate-size", len(pairs) >= taxonomy["rerating"]["min_episodes"], f"{len(pairs)} clips"),
        ("new-ids-unused", not set(new_ids) & taken, f"{len(taken)} existing IDs avoided"),
        (
            "hard-links-match-records",
            not link_problems,
            f"{3 * len(pairs)} links; problems {len(link_problems)}",
        ),
        (
            "reference-example-matches-trial",
            example_ok,
            f"{trial_run['run_id']}: {', '.join(example_names)}",
        ),
        (
            "blank-sheet",
            not sheet_errors and sheet_summary["judged"] == 0,
            f"{len(rows)} rows, judged {sheet_summary['judged']}",
        ),
        (
            "no-earlier-clip-id-in-folder",
            not leaks,
            f"{len(files)} files checked for {len(every_old)} earlier IDs",
        ),
        ("no-first-judgement-in-folder", not first_judgement, "no drafts, backups or filled sheet"),
        ("judge-folder-contents", top_level == FOLDER_TOP_LEVEL, f"top level {sorted(top_level)}"),
        ("gui-opens-folder", opens, opens_evidence),
        (
            "clean-working-tree",
            not dirty and v1.git("rev-parse", "--verify", "HEAD") == base_commit,
            f"commit {base_commit}",
        ),
    ]
    generated = [
        {"path": str(p), "sha256": review.sha256(p)} for p in files if p.parent.name != "clips"
    ] + [{"path": "admin/rerate_map.csv", "sha256": review.sha256(rerate_map)}]
    inputs = [
        {
            "source": source["run_json"]["path"],
            "version": source_run["run_id"],
            "sha256": source["run_json"]["sha256"],
        },
        {
            "source": config["clip_run_json"]["path"],
            "version": clip_run["run_id"],
            "sha256": config["clip_run_json"]["sha256"],
        },
        {
            "source": config["rerate_selection"]["path"],
            "version": clip_run["run_id"],
            "sha256": config["rerate_selection"]["sha256"],
        },
        {
            "source": config["taxonomy"]["path"],
            "version": taxonomy["version"],
            "sha256": taxonomy_sha,
        },
        {
            "source": config["gui_config"]["path"],
            "version": "review-gui config",
            "sha256": config["gui_config"]["sha256"],
        },
    ]
    limits = [
        f"Self re-rating by the same rater; not a second rater. {non_blind} of {len(pairs)} clips"
        " are flagged non-blind in the clip run.",
        "Clips and replays are byte-identical hard links of the first judging; a rater who"
        " remembers a clip can still recognise it. Only clip IDs and order are new.",
        "The new-to-earlier clip ID map is in admin/rerate_map.csv of this run, not in the"
        " judge folder; it is needed only for the agreement check after judging.",
        f"Judge folder outside the repository: {judge_dir}",
    ]
    rec = record(
        config,
        config_path,
        run_id,
        executed_at,
        inputs,
        tests,
        generated,
        f"self re-rating folder {judge_dir.name}: {len(pairs)} clips with new IDs (seed"
        f" {config['id_seed']})",
        limits,
        command,
        lockfile,
        "REAL_G1_FAILURE",
    )
    clips.write_json(out / "run.json", rec)
    return out, judge_dir


# ---- review-natural-folder ----------------------------------------------------------------
def natural_folder(config_path, output_root, command, lockfile, workers=None):
    config, taxonomy, taxonomy_sha, gui_path, executed_at, run_id, judge_dir = start(
        config_path, "natural-folder-config"
    )
    base_commit = v1.git("rev-parse", "--verify", "HEAD")
    split = json.loads(pinned_file(config["reference_split"], "reference split").read_text())
    pool = config["normal_pool"]
    bad_pool = [e for e in pool["episodes"] if e not in split["reference"]]
    if bad_pool:
        raise ValueError(f"normal pool outside the reference split: {bad_pool}")
    normals = select_normals(
        pool["episodes"], pool["seed"], pool["count"], config["exclude_episodes"]
    )
    candidates = config["candidates"]["episodes"]
    episodes = sorted(candidates + normals)
    videos = config["videos"]
    missing, sources = [], {}
    for e in episodes:
        path = expand(videos["root"]) / videos["relative_path"].format(episode=e)
        want = videos["sha256"][str(e)]
        if not path.exists() or review.sha256(path) != want:
            missing.append(e)
        sources[e] = path
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} source videos missing or not matching the pinned SHA-256;"
            " download them after approval (see the config's videos block)"
        )

    replay_config = rr.pinned(config["replay_config"], "replay config")
    validate("replay-config", replay_config)
    rr.check_model(replay_config["model"])
    envelope = rr.pinned(replay_config["envelope_config"], "envelope config")
    clip_config = rr.pinned(replay_config["clips_config"], "review clips config")
    notes_path = Path(config["readme_rules"]["path"])
    if review.sha256(notes_path) != config["readme_rules"]["sha256"]:
        raise ValueError("BLINDING_NOTES differs from the pinned SHA-256")
    rules_body = rj.section(
        notes_path.read_text(encoding="utf-8"), config["readme_rules"]["heading"]
    )
    fps = envelope["fps"]
    paths = {k: v1.expand(v["path"]) for k, v in envelope["inputs"].items()}
    meta = data.read_meta(paths["episodes_jsonl"])

    taken = ids_in_names(config["id_search_roots"])
    ids = dict(zip(episodes, new_clip_ids(len(episodes), config["clip_seed"], taken), strict=True))
    out = Path(output_root) / config["analysis_id"] / run_id
    (out / "admin").mkdir(parents=True)
    for sub in ("clips", "replays", "reference_examples"):
        (judge_dir / sub).mkdir(parents=True)

    clip_rows, frame_problems, tasks, gravity, filled = [], [], [], 0.0, 0
    loaded = data.load_episodes(
        paths["a02_parquet"],
        paths["frame_channels"],
        meta,
        episodes,
        envelope["joints"],
        fps,
        rr.ROOT_CHANNELS,
    )
    for e in sorted(episodes, key=lambda x: ids[x]):  # clip-ID order: no episode order
        start_frame, end_frame = clips.pick_window(meta[e], fps, clip_config["padding_s"])
        target = judge_dir / "clips" / f"{ids[e]}.mp4"
        subprocess.run(
            clips.ffmpeg_command(
                sources[e],
                target,
                start_frame,
                end_frame,
                fps,
                clip_config["overlay"],
                clip_config["encoder"],
            ),
            check=True,
        )
        frames = clips.frame_count(target)
        if frames != end_frame - start_frame:
            frame_problems.append(ids[e])
        positions, quats, gaps, error = rr.prepare(loaded[e], start_frame, end_frame)
        gravity, filled = max(gravity, error), filled + gaps
        tasks.append(
            {
                "clip_id": ids[e],
                "config_path": str(Path(config["replay_config"]["path"]).resolve()),
                "joints": envelope["joints"],
                "positions": positions,
                "quats": quats,
                "fps": fps,
                "target": str(judge_dir / "replays" / f"{ids[e]}{rj.REPLAY_SUFFIX}"),
                "layout_path": str(judge_dir / "replays" / f"{ids[e]}{rj.LAYOUT_SUFFIX}"),
            }
        )
        clip_rows.append(
            {
                "clip_id": ids[e],
                "episode_index": e,
                "role": role(e, candidates, config["candidates"]["consistency_only"]),
                "start_frame": start_frame,
                "end_frame": end_frame,
                "frames": frames,
                "sha256": review.sha256(target),
            }
        )
    results = rj.render_all(tasks, workers or config["workers"])
    for r in results:
        replay_frames = clips.frame_count(
            judge_dir / "replays" / f"{r['clip_id']}{rj.REPLAY_SUFFIX}"
        )
        if replay_frames != r["written"] or r["written"] != next(
            c["frames"] for c in clip_rows if c["clip_id"] == r["clip_id"]
        ):
            frame_problems.append(r["clip_id"])
    example_ok, trial_run, example_names = link_examples(config, judge_dir)

    sheet = judge_dir / "judge_sheet.csv"
    review.write_csv(
        sheet, review.SHEET_COLUMNS, clips.blank_sheet_rows(ids.values(), taxonomy_sha)
    )
    outcome_file = judge_dir / outcomes.FILE_NAME
    outcomes.write(outcome_file, outcomes.blank_rows(ids.values(), taxonomy_sha))
    readme = judge_dir / "README_JUDGE.md"
    readme.write_text(
        rj.judge_readme(clips.judge_readme(taxonomy, taxonomy_sha), rules_body, notes_path.name)
        + notes_section(config["readme_title"], config["readme_notes"]),
        encoding="utf-8",
    )
    clip_map = out / "admin" / "clip_map.csv"
    review.write_csv(clip_map, list(clip_rows[0]), sorted(clip_rows, key=lambda r: r["clip_id"]))

    files = sorted(p for p in judge_dir.rglob("*") if p.is_file())
    outside = [p.name for p in files if "reference_examples" not in p.relative_to(judge_dir).parts]
    name_leaks = rj.filename_leaks(outside, episodes)
    text_leaks = [
        p.name
        for p in files
        if p.suffix in (".json", ".md", ".csv")
        and "reference_examples" not in p.relative_to(judge_dir).parts
        and episode_refs(p.read_text(encoding="utf-8"), episodes)
    ]
    byte_leaks = [
        p.name
        for p in (judge_dir / "replays").glob(f"*{rj.REPLAY_SUFFIX}")
        if rj.bytes_mention_episode(p)
    ]
    columns, rows = review.read_csv(sheet)
    sheet_errors, sheet_summary = review.validate_sheet(
        columns, rows, taxonomy, taxonomy_sha, set(ids.values())
    )
    opens, opens_evidence = gui_opens(judge_dir, gui_path, list(ids.values()), two_stage=True)
    outcome_errors, outcome_summary = outcomes.validate_file(
        *outcomes.read(outcome_file),
        {c["code"] for c in taxonomy["unresolved_codes"]},
        taxonomy_sha,
        list(ids.values()),
    )
    top_level = {p.name for p in judge_dir.iterdir()}
    dirty = v1.git("status", "--porcelain")
    tests = [
        (
            "blank-clip-outcomes",
            not outcome_errors and outcome_summary["pending"] == len(ids),
            f"{len(ids)} stage-1 rows pending",
        ),
        (
            "normal-pool-in-reference-split",
            not bad_pool and not set(normals) & set(split["confirm"]),
            f"pool {len(pool['episodes'])}, chosen {len(normals)} (seed {pool['seed']})",
        ),
        ("source-videos-match-pinned-sha256", not missing, f"{len(episodes)} videos"),
        ("new-ids-unused", not set(ids.values()) & taken, f"{len(taken)} existing IDs avoided"),
        (
            "clip-and-replay-frames",
            not frame_problems,
            f"{len(clip_rows)} clips; problems {len(frame_problems)}",
        ),
        (
            "root-orientation-convention",
            gravity < replay_config["checks"]["gravity_max_error"],
            f"max error {gravity:.2e}",
        ),
        (
            "reference-example-matches-trial",
            example_ok,
            f"{trial_run['run_id']}: {', '.join(example_names)}",
        ),
        ("blank-sheet", not sheet_errors and sheet_summary["judged"] == 0, f"{len(rows)} rows"),
        (
            "no-episode-in-names-text-bytes",
            not name_leaks and not text_leaks and not byte_leaks,
            f"{len(files)} files",
        ),
        (
            "judge-folder-contents",
            top_level == FOLDER_TOP_LEVEL | {outcomes.FILE_NAME},
            f"top level {sorted(top_level)}",
        ),
        ("gui-opens-folder", opens, opens_evidence),
        (
            "clean-working-tree",
            not dirty and v1.git("rev-parse", "--verify", "HEAD") == base_commit,
            f"commit {base_commit}",
        ),
    ]
    generated = [{"path": str(p), "sha256": review.sha256(p)} for p in files] + [
        {"path": "admin/clip_map.csv", "sha256": review.sha256(clip_map)}
    ]
    inputs = [
        {
            "source": f"{videos['dataset']} {videos['relative_path'].format(episode=e)}",
            "version": videos["revision"],
            "sha256": videos["sha256"][str(e)],
        }
        for e in episodes
    ] + [
        {
            "source": config["reference_split"]["path"],
            "version": split["version"],
            "sha256": config["reference_split"]["sha256"],
        },
        {
            "source": config["replay_config"]["path"],
            "version": "replay config",
            "sha256": config["replay_config"]["sha256"],
        },
        {
            "source": config["taxonomy"]["path"],
            "version": taxonomy["version"],
            "sha256": taxonomy_sha,
        },
        {
            "source": config["gui_config"]["path"],
            "version": "review-gui config",
            "sha256": config["gui_config"]["sha256"],
        },
        {
            "source": str(notes_path),
            "version": "replay rules",
            "sha256": config["readme_rules"]["sha256"],
        },
    ]
    limits = list(config["limitations"]) + [
        f"{filled} frames with missing joint values held from the previous frame (all clips).",
        "The clip-to-episode map and roles are in admin/clip_map.csv of this run only.",
        f"Judge folder outside the repository: {judge_dir}",
    ]
    rec = record(
        config,
        config_path,
        run_id,
        executed_at,
        inputs,
        tests,
        generated,
        f"natural-failure candidate folder {judge_dir.name}: {len(candidates)} candidates and"
        f" {len(normals)} C3-success normals mixed, {len(results)} replays",
        limits,
        command,
        lockfile,
        "UNKNOWN",
    )
    clips.write_json(out / "run.json", rec)
    return out, judge_dir
