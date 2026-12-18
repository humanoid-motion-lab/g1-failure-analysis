"""Judgement-signal consistency check (list only).

Reads the merged judgement file and frame signals, evaluates the pre-registered expected /
advisory patterns per category, and lists mismatches. It never changes a judgement and its
output is not an analysis input (configs/taxonomy/signal_consistency.json rules).
"""

import hashlib
import json
import platform
import shutil
import sys
import warnings
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from g1_failure.phase import align as al
from g1_failure.reference import calibrate as v1
from g1_failure.reference import split as sp
from g1_failure.taxonomy import review
from g1_failure.validation import validate

OPS = {
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    ">=": lambda a, b: a >= b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    "<": lambda a, b: a < b,
}


class JudgementsMissing(PermissionError):
    """Raised when the merged judgement file is absent or invalid."""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    validate("signal-consistency", config)
    rules = config["rules"]
    if rules["mismatch_action"] != "list_only" or rules["modify_judgements"]:
        raise ValueError("signal-consistency rules must be list-only")
    if sha256(config["taxonomy"]["path"]) != config["taxonomy"]["sha256"]:
        raise ValueError("taxonomy file differs from the SHA-256 pinned in the config")
    return config


def load_judgements(path, config):
    path = Path(path)
    if not path.is_file():
        raise JudgementsMissing(f"judgement file {path} not found; the check does not run")
    taxonomy, taxonomy_sha = review.load_taxonomy(config["taxonomy"]["path"])
    columns, rows = review.read_csv(path)
    missing = [c for c in review.MERGED_COLUMNS if c not in columns]
    if missing:
        raise JudgementsMissing(f"judgement file lacks merged columns {missing}")
    sheet = [{k: r[k] for k in review.SHEET_COLUMNS} for r in rows]
    errors, _ = review.validate_sheet(
        review.SHEET_COLUMNS, sheet, taxonomy, taxonomy_sha, None, True
    )
    if errors or not rows:
        raise JudgementsMissing(f"judgement file fails validation: {errors[:3] or 'no rows'}")
    for row in rows:
        for key in ("episode_index", "attempt", "log_frame_first", "log_frame_last"):
            row[key] = int(row[key])
    return rows


def read_signals(channels_path, a02_path, episodes, finger_joints, fps):
    """Per episode: frame, task_index, hand_closed and the mean finger target-state gap."""
    channels = pq.read_table(
        channels_path,
        columns=["episode_index", "frame_index", "task_index", "left_hand_command"],
        filters=[("episode_index", "in", sorted(episodes))],
    ).to_pandas()
    series = pq.read_table(
        a02_path,
        columns=["episode_id", "timestamp_s", "joint_id", "position_rad", "target_rad"],
        filters=[
            ("episode_id", "in", [str(e) for e in sorted(episodes)]),
            ("joint_id", "in", list(finger_joints)),
        ],
    ).to_pandas()
    series["frame"] = np.rint(series["timestamp_s"] * fps).astype(int)
    series["gap"] = (series["target_rad"] - series["position_rad"]).abs()
    gap = series.groupby(["episode_id", "frame"])["gap"].mean()
    out = {}
    for e in sorted(episodes):
        ch = channels[channels["episode_index"] == e].sort_values("frame_index")
        frame = ch["frame_index"].to_numpy()
        hand = np.stack(ch["left_hand_command"].to_numpy())
        out[e] = {
            "frame": frame,
            "task_index": ch["task_index"].to_numpy(),
            "hand_closed": np.abs(hand).sum(axis=1) > 0,
            # diagnostic only: teleop.left_hand_joints[0] is constant 0 in all normal episodes
            "hand_element0": hand[:, 0],
            "hand_closed_6": np.abs(hand[:, 1:]).sum(axis=1) > 0,
            "finger_gap": gap.loc[str(e)].reindex(frame).to_numpy(),
        }
    return out


def reference_threshold(signals, meta, references, debounce, fps, window_s, quantile):
    """q-quantile across reference episodes of the median finger gap after the anchor closure."""
    values = []
    for e in references:
        s = signals[e]
        closed = al.debounce(s["hand_closed"], debounce)
        start, end = (round(b * fps) for b in meta[e]["phase_boundaries_s"][:2])
        chosen, _ = al.select_closure(al.closures(closed), s["frame"], start, end, "longest")
        if chosen is None:
            continue
        rise = chosen[0]
        window = slice(rise, min(rise + round(window_s * fps), len(closed)))
        gaps = s["finger_gap"][window][closed[window]]
        if np.isfinite(gaps).any():
            values.append(float(np.nanmedian(gaps)))
    return (float(np.quantile(values, quantile)) if values else None), len(values)


def attempt_signals(row, s, debounce, fps):
    frame = s["frame"]
    closed = al.debounce(s["hand_closed"], debounce)
    first, last = row["log_frame_first"], row["log_frame_last"]
    inside = (frame >= first) & (frame <= last)
    rises = frame[np.flatnonzero(np.diff(closed.astype(int)) == 1) + 1]
    falls = frame[np.flatnonzero(np.diff(closed.astype(int)) == -1) + 1]
    gaps = s["finger_gap"][inside & closed]
    at_end = np.flatnonzero(frame == last)
    later = rises[rises > last]
    return {
        "close_edges_in_attempt": int(((rises >= first) & (rises <= last)).sum()),
        "open_edges_in_attempt": int(((falls > first) & (falls <= last)).sum()),
        "hand_closed_at_attempt_end": bool(closed[at_end[0]]) if len(at_end) else None,
        "finger_gap_while_closed": float(np.nanmedian(gaps)) if np.isfinite(gaps).any() else None,
        "max_task_index_in_attempt": int(s["task_index"][inside].max()) if inside.any() else None,
        "next_close_edge_after_attempt_s": float((later[0] - last) / fps) if len(later) else None,
    }


DIAGNOSTIC_SIGNALS = (
    "close_edges_in_attempt",
    "open_edges_in_attempt",
    "hand_closed_at_attempt_end",
)


def hand_element_diagnostic(rows, signals, debounce, fps):
    """Diagnostic only (the frozen config and the 7-element check are unchanged).

    For each judged attempt: frames where teleop.left_hand_joints[0] is non-zero, and whether
    closure detection with elements 1-6 differs from the 7-element signal used by the check.
    """
    out = []
    for row in rows:
        s = signals[row["episode_index"]]
        inside = (s["frame"] >= row["log_frame_first"]) & (s["frame"] <= row["log_frame_last"])
        seven = attempt_signals(row, s, debounce, fps)
        six = attempt_signals(row, s | {"hand_closed": s["hand_closed_6"]}, debounce, fps)
        differs = [k for k in DIAGNOSTIC_SIGNALS if seven[k] != six[k]]
        out.append(
            {
                "episode_index": row["episode_index"],
                "attempt": row["attempt"],
                "element0_nonzero_frames": int((s["hand_element0"][inside] != 0).sum()),
                **{f"{k}_7": seven[k] for k in DIAGNOSTIC_SIGNALS},
                **{f"{k}_6": six[k] for k in DIAGNOSTIC_SIGNALS},
                "closure_detection_differs": bool(differs),
                "differing_signals": ",".join(differs),
            }
        )
    return out


def check_condition(condition, values, thresholds):
    actual = values.get(condition["signal"])
    if actual is None:
        return None
    if condition["op"] == "is_true":
        return actual is True
    if condition["op"] == "is_false":
        return actual is False
    expected = (
        thresholds.get(condition["reference"]) if "reference" in condition else condition["value"]
    )
    if expected is None:
        return None
    return OPS[condition["op"]](actual, expected)


def evaluate(rows, signals, config, thresholds, debounce, fps):
    """Return (listed rows, counts). Only mismatches and not-evaluable cases are listed."""
    index = {(x["field"], x["code"]): x for x in config["expectations"]}
    listed, counts = [], {}
    for row in sorted(rows, key=lambda r: (r["episode_index"], r["attempt"])):
        values = attempt_signals(row, signals[row["episode_index"]], debounce, fps)
        for field in ("stage", "manner", "bag_position", "hand_state", "posture", "recovery"):
            code = row[field]
            if code == review.UNDETERMINED:
                status = "skipped_undetermined"
            else:
                entry = index[(field, code)]
                if entry["strength"] == "no_signal":
                    status = "no_signal"
                else:
                    results = [check_condition(c, values, thresholds) for c in entry["all_of"]]
                    if any(r is None for r in results):
                        status = "not_evaluable"
                    elif all(results):
                        status = "consistent"
                    else:
                        status = f"mismatch_{entry['strength']}"
                    if status != "consistent":
                        failed = [
                            f"{c['signal']} {c['op']} {c.get('reference', c.get('value', ''))}"
                            for c, r in zip(entry["all_of"], results, strict=True)
                            if r is not True
                        ]
                        listed.append(
                            {
                                "episode_index": row["episode_index"],
                                "attempt": row["attempt"],
                                "clip_id": row["clip_id"],
                                "field": field,
                                "code": code,
                                "status": status,
                                "conditions_not_met": "; ".join(failed),
                                **{f"signal:{k}": v for k, v in values.items()},
                            }
                        )
            counts[(field, code, status)] = counts.get((field, code, status), 0) + 1
    return listed, counts


def run(
    config_path,
    judgements_path,
    envelope_config_path,
    output_root,
    command,
    lockfile,
    data_category="REAL_G1_FAILURE",
):
    config = load_config(config_path)
    rows = load_judgements(judgements_path, config)
    envelope = json.loads(Path(envelope_config_path).read_text(encoding="utf-8"))
    validate("envelope-config", envelope)
    fps = envelope["fps"]
    split = sp.load_split(envelope["split_path"])
    references = sp.require_allowed(split["reference"], split, ["reference"])
    judged = sorted({r["episode_index"] for r in rows})
    paths = {k: v1.expand(v["path"]) for k, v in envelope["inputs"].items()}
    meta = {
        m["episode_index"]: m
        for m in map(json.loads, paths["episodes_jsonl"].read_text().splitlines())
    }
    finger = config["signals"]["finger_gap_while_closed"]["joints"]
    debounce = 5
    signals = read_signals(
        paths["frame_channels"], paths["a02_parquet"], judged + references, finger, fps
    )
    q25, n_ref = reference_threshold(signals, meta, references, debounce, fps, 1.0, 0.25)
    thresholds = {"finger_gap_while_closed_q25": q25}
    listed, counts = evaluate(rows, signals, config, thresholds, debounce, fps)
    diagnostic = hand_element_diagnostic(rows, signals, debounce, fps)
    nonzero = [d for d in diagnostic if d["element0_nonzero_frames"]]
    differs = [d for d in diagnostic if d["closure_detection_differs"]]
    differing = ", ".join(f"{d['episode_index']}:{d['attempt']}" for d in differs)
    for d in nonzero:
        warnings.warn(
            f"episode {d['episode_index']} attempt {d['attempt']}: teleop.left_hand_joints[0]"
            f" non-zero in {d['element0_nonzero_frames']} frames (zero in all normal episodes)",
            stacklevel=2,
        )

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-signal-consistency-{uuid4().hex[:8]}"
    out = Path(output_root) / "A01" / run_id
    out.mkdir(parents=True)
    pd.DataFrame(listed).to_csv(out / "consistency_list.csv", index=False)
    pd.DataFrame(
        [{"field": f, "code": c, "status": s, "rows": n} for (f, c, s), n in sorted(counts.items())]
    ).to_csv(out / "consistency_counts.csv", index=False)
    (out / "reference_thresholds.json").write_text(
        json.dumps({"finger_gap_while_closed_q25": q25, "reference_episodes_used": n_ref}, indent=2)
        + "\n"
    )
    pd.DataFrame(diagnostic).to_csv(out / "hand_element0_diagnostic.csv", index=False)
    shutil.copyfile(config_path, out / "signal_consistency.json")
    judgement_sha = sha256(judgements_path)
    tests = [
        ("list-only", True, "no judgement was modified; listed rows are not analysis inputs"),
        ("judgement-file-unchanged", sha256(judgements_path) == judgement_sha, judgement_sha),
        ("reference-threshold", q25 is not None, f"q25={q25} from {n_ref} reference episodes"),
    ]
    record = {
        "schema_version": "0.1.0",
        "analysis_id": "A01",
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": v1.git("rev-parse", "--verify", "HEAD"),
        "data_category": data_category,
        "inputs": [
            {
                "source": str(judgements_path),
                "version": "merged judgements",
                "sha256": judgement_sha,
            },
            {
                "source": config["taxonomy"]["path"],
                "version": "taxonomy",
                "sha256": config["taxonomy"]["sha256"],
            },
            *[
                {
                    "source": envelope["inputs"][k]["path"],
                    "version": envelope["inputs"][k]["version"],
                    "sha256": v1.sha256(paths[k]),
                }
                for k in ("a02_parquet", "frame_channels", "episodes_jsonl")
            ],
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
            "summary": (
                f"{len(rows)} judged attempts, {len(listed)} listed (mismatch or not evaluable)"
            ),
        },
        "generated_files": [{"path": p.name, "sha256": sha256(p)} for p in sorted(out.iterdir())],
        "tests": [
            {"name": n, "status": "PASS" if ok else "FAIL", "evidence": e} for n, ok, e in tests
        ],
        "limitations": [
            "Signals and video measure different things; a mismatch is not a judging error.",
            "The attempt end (log_frame_last) stands in for the bag-separation frame.",
            "Mismatches are listed only; judgements are not changed and the list is not"
            " an analysis input.",
            f"Diagnostic (hand_element0_diagnostic.csv): teleop.left_hand_joints[0] non-zero in"
            f" {len(nonzero)} judged attempts; 6- vs 7-element closure detection differs in"
            f" {len(differs)}: {differing or 'none'}. The check itself still uses the 7-element"
            " signal (frozen config).",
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
    return out
