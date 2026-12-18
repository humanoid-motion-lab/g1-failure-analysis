"""L1 (operator input) normal reference, fixed from normal episodes only.

Same split (reference 72 / confirm 9) and the same alignment as the joint criteria
(criterion A: pick start; criterion B: longest-closure rising edge, window from the frozen
spec). For each operator metric the normal value is the reference median; the normal range is
the 95th percentile of the leave-one-out |log(value / median of the other reference episodes)|.
No threshold (c) is calibrated: L1 is reported descriptively as "조작자 행동 차이"
(operator behaviour difference), never as a robot-side result.

The same run audits every teleop / observation / action channel over the normal episodes
(channel_audit); elements without signal there are excluded from analysis metrics, and the
config's channel_exclusions must list exactly those elements.
"""

import hashlib
import json
import platform
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from g1_failure.application import gate
from g1_failure.phase import align as al
from g1_failure.reference import calibrate as v1
from g1_failure.reference import channel_audit as ca
from g1_failure.reference import data
from g1_failure.reference import split as sp
from g1_failure.validation import validate

L1_CHANNELS = ("smpl_pose",)
ROLES = {"A": "first_attempt", "B": "closure"}
LABEL = "조작자 행동 차이"
DEFINITION_KEYS = ("smpl_lower_joints", "smpl_upper_joints")


def l1_metrics(episode, mask, l1, fps):
    """Operator-input activity over the masked frames (per second)."""
    smpl = episode.extra["smpl_pose"]
    pair = mask[1:] & mask[:-1] & (np.diff(episode.frame) == 1)
    seconds = mask.sum() / fps
    out = {}
    for name, joints in (
        ("smpl_lower", l1["smpl_lower_joints"]),
        ("smpl_upper", l1["smpl_upper_joints"]),
    ):
        cols = np.concatenate([np.arange(3 * j, 3 * j + 3) for j in joints])
        step = np.linalg.norm(np.diff(smpl[:, cols], axis=0), axis=1)
        out[f"l1_{name}_activity_per_s"] = float(step[pair].sum() / seconds) if seconds else None
    return out


def episode_metrics(episodes, spec, l1, fps):
    """Per-episode L1 metrics over the aligned window (bins >= 0), as in the joint criteria."""
    out = {}
    for number, episode in episodes.items():
        alignment = al.align(episode, spec, fps)
        if alignment is not None:
            out[number] = l1_metrics(episode, alignment.bins >= 0, l1, fps)
    return out


def normal_range(values_by_episode, references, percentile):
    """Reference median and LOO |log ratio| percentile for each metric.

    A metric whose value is zero (or missing) in every reference episode has no normal range;
    it is kept with status "undefined_no_signal_in_reference" instead of being dropped.
    """
    metrics = sorted({m for v in values_by_episode.values() for m in v})
    result = {}
    for metric in metrics:
        present = [
            values_by_episode[e][metric]
            for e in references
            if e in values_by_episode and values_by_episode[e][metric] is not None
        ]
        values = {
            e: values_by_episode[e][metric]
            for e in references
            if e in values_by_episode and (values_by_episode[e][metric] or 0) > 0
        }
        logs = [
            abs(np.log(value / np.median([v for e, v in values.items() if e != held])))
            for held, value in values.items()
            if len(values) > 1
        ]
        bound = float(np.percentile(logs, percentile)) if logs else None
        if bound is not None:
            status = "defined"
        elif present and not values:
            status = "undefined_no_signal_in_reference"
        else:
            status = "undefined_insufficient_reference"
        result[metric] = {
            "status": status,
            "reference_episodes_with_value": len(present),
            "reference_median": float(np.median(list(values.values()))) if values else None,
            "loo_abs_log_ratio_percentile": bound,
            "ratio_low": float(np.exp(-bound)) if bound is not None else None,
            "ratio_high": float(np.exp(bound)) if bound is not None else None,
            "reference_episodes": len(values),
        }
    return result


def compare(value, reference):
    """Ratio to the normal median and whether |log ratio| exceeds the normal range."""
    median = reference.get("reference_median")
    bound = reference.get("loo_abs_log_ratio_percentile")
    if value is None or not median:
        return None, None
    ratio = value / median
    if bound is None or ratio <= 0:
        return ratio, None
    return ratio, bool(abs(np.log(ratio)) > bound)


def load_frozen(entry, l1):
    """Frozen L1 reference with SHA, run ID and metric-definition checks."""
    path = Path(entry["path"])
    if gate.sha256(path) != entry["sha256"]:
        raise ValueError("L1 normal reference differs from the pinned SHA-256")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if frozen["run_id"] != entry["run_id"]:
        raise ValueError("L1 normal reference run_id differs from the config")
    if frozen["l1_definition"] != {k: l1[k] for k in DEFINITION_KEYS}:
        raise ValueError("L1 metric definition differs from the frozen L1 normal reference")
    return frozen


def check_exclusions(frozen, exclusions):
    """The config's channel exclusions must equal the frozen normal channel audit."""
    if frozen["channel_audit"]["no_signal_in_normal"] != exclusions["no_signal_in_normal"]:
        raise ValueError("channel_exclusions differ from the frozen normal channel audit")
    hand = set(exclusions["hand_command_elements"])
    if hand & set(exclusions["no_signal_in_normal"].get("teleop.left_hand_joints", [])):
        raise ValueError("hand_command_elements include an element without normal signal")


def run(config_path, output_root, command, lockfile, percentile=95):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("failure-application-config", config)
    frozen_path = Path(config["frozen_config"]["path"])
    if gate.sha256(frozen_path) != config["frozen_config"]["sha256"]:
        raise ValueError("frozen envelope config differs from the pinned SHA-256")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    validate("envelope-config", frozen)
    split = sp.load_split(frozen["split_path"])
    reference = sp.require_allowed(split["reference"], split, ["reference"])
    confirm = sp.require_allowed(split["confirm"], split, ["confirm"])
    fps = frozen["fps"]
    paths = {k: v1.expand(v["path"]) for k, v in frozen["inputs"].items()}
    meta = data.read_meta(paths["episodes_jsonl"])
    episodes = data.load_episodes(
        paths["a02_parquet"],
        paths["frame_channels"],
        meta,
        reference + confirm,
        frozen["joints"],
        fps,
        L1_CHANNELS,
        config["channel_exclusions"]["hand_command_elements"],
    )
    raw_root = ca.raw_root_for(paths["episodes_jsonl"])
    audit_rows, audit_files = ca.audit_raw(raw_root, reference + confirm)
    no_signal = ca.no_signal(audit_rows)
    files_digest = hashlib.sha256(
        "".join(f"{f['path']} {f['sha256']}\n" for f in audit_files).encode()
    ).hexdigest()
    l1 = config["l1"]
    criteria, confirm_rows = {}, []
    for letter, role in ROLES.items():
        variant = config["roles"][role]
        values = episode_metrics(episodes, frozen["criteria"][variant], l1, fps)
        ranges = normal_range(values, reference, percentile)
        criteria[letter] = {"variant": variant, "metrics": ranges}
        for e in confirm:
            for metric, value in values.get(e, {}).items():
                ratio, outside = compare(value, ranges[metric])
                confirm_rows.append(
                    {
                        "criterion": letter,
                        "episode": e,
                        "metric": metric,
                        "value": value,
                        "ratio_to_normal": ratio,
                        "outside_normal_range": outside,
                    }
                )

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-l1-normal-reference-{uuid4().hex[:8]}"
    out = Path(output_root) / "A03" / run_id
    out.mkdir(parents=True)
    reference_record = {
        "run_id": run_id,
        "label": LABEL,
        "description": (
            "Normal reference median per L1 metric; normal range = reference leave-one-out"
            f" {percentile}th percentile of |log(value / median of the others)|."
            " Descriptive only: no threshold (c) calibration, no inference."
        ),
        "percentile": percentile,
        "split": {"path": frozen["split_path"], "sha256": v1.sha256(frozen["split_path"])},
        "frozen_config": config["frozen_config"],
        "l1_definition": {k: l1[k] for k in DEFINITION_KEYS},
        "reference_episodes": reference,
        "confirm_episodes": confirm,
        "criteria": criteria,
        "channel_audit": {
            "episodes": sorted(f["episode"] for f in audit_files),
            "raw_files_digest_sha256": files_digest,
            "rule": "element constant (zero included) or missing in every frame of every audited"
            " normal episode = no signal; excluded from analysis metrics",
            "no_signal_in_normal": no_signal,
        },
    }
    (out / "l1_normal_reference.json").write_text(
        json.dumps(reference_record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    pd.DataFrame(confirm_rows).to_csv(out / "confirm_l1.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(out / "normal_channel_audit.csv", index=False)
    pd.DataFrame(audit_files).to_csv(out / "normal_channel_audit_inputs.csv", index=False)
    shutil.copyfile(config_path, out / "config.json")
    low, high = split["forbidden_range"]
    outside = [r for r in confirm_rows if r["outside_normal_range"]]
    undefined = sorted(
        f"{letter}:{metric}:{m['status']}"
        for letter, c in criteria.items()
        for metric, m in c["metrics"].items()
        if m["status"] != "defined"
    )
    tests = [
        (
            "loaded-episodes-within-split",
            sorted(episodes) == sorted(reference + confirm)
            and not any(low <= e <= high for e in episodes),
            f"read {len(episodes)} normal episodes, none in {low}-{high}",
        ),
        (
            "every-metric-has-range-or-recorded-reason",
            all(
                (m["status"] == "defined") == (m["loo_abs_log_ratio_percentile"] is not None)
                for c in criteria.values()
                for m in c["metrics"].values()
            ),
            f"{sum(len(c['metrics']) for c in criteria.values())} metric x criterion entries;"
            f" undefined: {', '.join(undefined) or 'none'}",
        ),
        (
            "channel-audit-normal-only",
            sorted(f["episode"] for f in audit_files) == sorted(reference + confirm),
            f"{len(audit_files)} raw normal episode files, digest {files_digest[:12]}",
        ),
        (
            "channel-exclusions-match-audit",
            config["channel_exclusions"]["no_signal_in_normal"] == no_signal,
            "no signal: " + "; ".join(f"{c}{v}" for c, v in no_signal.items()),
        ),
    ]
    limitations = [
        "L1 is operator input; it is reported as operator behaviour difference, not robot-side.",
        f"Normal range is the reference LOO {percentile}th percentile of |log ratio|; no c.",
        f"Confirm-set values outside the normal range: {len(outside)} of {len(confirm_rows)}"
        " (descriptive check only, not used to tune).",
    ]
    if undefined:
        limitations.append(
            "No normal range (value zero or missing in every reference episode): "
            + ", ".join(undefined)
            + ". Their failure-episode values are reported without a ratio or range flag."
        )
    if v1.git("status", "--porcelain"):
        limitations.append(
            "Working tree had uncommitted changes; git_commit_sha is the base commit."
        )
    record = {
        "schema_version": "0.1.0",
        "analysis_id": "A03",
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": v1.git("rev-parse", "--verify", "HEAD"),
        # Normal episodes only: the category follows the frozen normal criteria config.
        "data_category": frozen["data_category"],
        "inputs": [
            {
                "source": frozen["inputs"][k]["path"],
                "version": frozen["inputs"][k]["version"],
                "sha256": v1.sha256(paths[k]),
            }
            for k in ("a02_parquet", "frame_channels", "episodes_jsonl")
        ]
        + [
            {
                "source": "raw data/ (normal episodes, see normal_channel_audit_inputs.csv)",
                "version": frozen["inputs"]["episodes_jsonl"]["version"],
                "sha256": files_digest,
            }
        ],
        "config": {"path": str(config_path), "sha256": v1.sha256(config_path)},
        "command": [sys.executable, "-m", "g1_failure", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": v1.sha256(lockfile)},
        },
        "results": {
            "status": "PASS" if all(ok for _, ok, _ in tests) else "FAIL",
            "summary": (
                f"L1 normal reference from {len(reference)} reference episodes"
                f" (confirm {len(confirm)}), descriptive only"
            ),
        },
        "generated_files": [
            {"path": p.name, "sha256": v1.sha256(p)} for p in sorted(out.iterdir()) if p.is_file()
        ],
        "tests": [
            {"name": n, "status": "PASS" if ok else "FAIL", "evidence": e} for n, ok, e in tests
        ],
        "limitations": limitations,
        "next_stage_ready": False,
    }
    validate("run", record)
    (out / "run.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out
