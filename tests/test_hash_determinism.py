"""Outputs must not depend on Python's per-process string hash order (PYTHONHASHSEED).

Each check runs the same code in two subprocesses with different PYTHONHASHSEED values
and compares their stdout. Running both in one process would share the hash order and
miss this class of bug (as happened with the first clip-ID implementation).
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("0", "4242")


def run_with_seeds(code, tmp_path):
    outputs = []
    for seed in SEEDS:
        workdir = tmp_path / f"seed-{seed}"
        workdir.mkdir()
        env = os.environ | {"PYTHONHASHSEED": seed, "PYTHONPATH": str(ROOT / "tests")}
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(result.stdout)
    assert outputs[0], "subprocess produced no output"
    return outputs


def test_clip_ids_and_rerate_do_not_depend_on_hash_seed(tmp_path):
    code = """
        import json
        from g1_failure.taxonomy import clips
        episodes = list(range(81, 118))
        print(json.dumps(clips.assign_clip_ids(episodes, 20261218), sort_keys=True))
        print(json.dumps(clips.select_rerate(episodes, 4021, 8)))
    """
    first, second = run_with_seeds(code, tmp_path)
    assert first == second


def test_t1_0_outputs_do_not_depend_on_hash_seed(tmp_path):
    code = f"""
        import hashlib, json
        from pathlib import Path
        import pyarrow.parquet as pq
        from g1_failure.preprocessing import t1_0
        from test_frame_channels import config, make_release, write_urdf
        here = Path.cwd()
        make_release(here / "raw")
        write_urdf(here / "fixture.urdf")
        cfg = config(urdf={{"path": str(here / "fixture.urdf"), "version": "fixture"}})
        (here / "config.json").write_text(json.dumps(cfg))
        out = t1_0.run(
            here / "config.json", here / "raw", here / "outputs", here / "derived",
            ["frame-channels"], Path({str(ROOT / "uv.lock")!r}),
        )
        record = json.loads((out / "run.json").read_text())
        table = pq.read_table(record["generated_files"][0]["path"])
        print(hashlib.sha256(str(table.to_pydict()).encode()).hexdigest())
        for name in sorted(p.name for p in out.iterdir()):
            if name.endswith(".csv") or name == "facts_summary.json":
                print(name, hashlib.sha256((out / name).read_bytes()).hexdigest())
    """
    first, second = run_with_seeds(code, tmp_path)
    assert first == second
    assert first.count("\n") >= 9


def test_review_merge_does_not_depend_on_hash_seed(tmp_path):
    taxonomy_path = str(ROOT / "configs/taxonomy/failure_mode.json")
    code = f"""
        import csv, io
        from pathlib import Path
        from g1_failure.taxonomy import review
        taxonomy, sha = review.load_taxonomy(Path({taxonomy_path!r}))
        rows = []
        for i, clip in enumerate(["R-00000c", "R-00000a", "R-00000b"]):
            rows.append({{
                "clip_id": clip, "attempt": str(1 + i % 2), "clip_frame_first": str(5 + i),
                "clip_frame_last": str(30 + i), "stage": "CLOSING", "manner": "UNDETERMINED",
                "bag_position": "FLOOR", "hand_state": "OPEN", "posture": "KNEELING",
                "recovery": "REAPPROACH", "unresolved_codes": "OUT_OF_FRAME|OCCLUDED_CONTACT",
                "evidence": "synthetic", "confidence": "L", "rater": "fixture", "occlusion": "Y",
                "reviewed_at": "2026-12-18", "taxonomy_sha256": sha,
            }})
        clip_map = {{
            c: {{"episode_index": 90 + i, "start_frame": 100 * i, "end_frame": 100 * i + 80,
                 "fps": 50, "non_blind": i == 1}}
            for i, c in enumerate(["R-00000a", "R-00000b", "R-00000c"])
        }}
        errors, summary = review.validate_sheet(
            review.SHEET_COLUMNS, rows, taxonomy, sha, set(clip_map)
        )
        print(errors, sorted(summary.items()))
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=review.MERGED_COLUMNS)
        writer.writeheader()
        writer.writerows(review.merge_with_clip_map(rows, clip_map))
        print(buffer.getvalue())
    """
    first, second = run_with_seeds(code, tmp_path)
    assert first == second
    assert "R-00000a" in first
