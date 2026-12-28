"""review-agreement: self agreement of taxonomy v1 judgements (same rater, two rounds).

Primary: first judgement (702c2aa6) vs the blind self re-rating (34c61fb7), joined by the
admin new-to-old clip ID map. Secondary: episodes judged in 702c2aa6 and again in the
natural-failure folder (consistency recheck). Every input is pinned by SHA-256 in the config,
which is fixed before the run. Outputs keep clip IDs only; no episode number is written.
"""

import csv
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from g1_failure.reference import calibrate as v1
from g1_failure.taxonomy import review
from g1_failure.taxonomy.folders import pinned_file, record
from g1_failure.validation import validate

EXTRA_SOURCE = re.compile(r"^Trash episode_(\d+) ")


# ---- pure helpers (unit tested on synthetic rows) -------------------------------------------
def judged_attempts(rows):
    """clip_id -> judged attempts (rows with any judged field), in attempt order."""
    out = {}
    for row in rows:
        if review.is_pending(row):
            continue
        out.setdefault(row["clip_id"], []).append(row)
    for attempts in out.values():
        attempts.sort(key=lambda r: int(r["attempt"]))
    return out


def frame_iou(a, b):
    """IoU of two inclusive frame intervals given as rows with clip_frame_first/last."""
    a0, a1 = int(a["clip_frame_first"]), int(a["clip_frame_last"])
    b0, b1 = int(b["clip_frame_first"]), int(b["clip_frame_last"])
    inter = max(0, min(a1, b1) - max(a0, b0) + 1)
    union = (a1 - a0 + 1) + (b1 - b0 + 1) - inter
    return inter / union if union > 0 else 0.0


def pair_attempts(first, second, min_iou):
    """Greedy pairing by largest IoU (> min_iou); ties broken by attempt order."""
    scored = sorted(
        (
            (-frame_iou(a, b), i, j)
            for i, a in enumerate(first)
            for j, b in enumerate(second)
            if frame_iou(a, b) > min_iou
        )
    )
    used_i, used_j, pairs = set(), set(), []
    for neg, i, j in scored:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        pairs.append((i, j, -neg))
    pairs.sort()
    return pairs, len(first) - len(used_i), len(second) - len(used_j)


def cohen_kappa(x, y):
    """Cohen's kappa of two equal-length label lists; None when it is undefined."""
    n = len(x)
    if n == 0:
        return None
    po = sum(a == b for a, b in zip(x, y, strict=True)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[k] * cy[k] for k in set(cx) | set(cy)) / (n * n)
    if pe >= 1.0:
        return None
    return (po - pe) / (1 - pe)


def axis_table(pairs, fields):
    out = {}
    for field in fields:
        x = [a.get(field, "") for a, _ in pairs]
        y = [b.get(field, "") for _, b in pairs]
        agree = sum(a == b for a, b in zip(x, y, strict=True))
        kappa = cohen_kappa(x, y)
        out[field] = {
            "pairs": len(pairs),
            "agree": agree,
            "proportion": round(agree / len(pairs), 4) if pairs else None,
            "kappa": round(kappa, 4) if kappa is not None else None,
            "label_pairs": dict(
                sorted(Counter(f"{a} -> {b}" for a, b in zip(x, y, strict=True)).items())
            ),
        }
    return out


def boundary_stats(pairs, fps):
    def stats(key):
        diffs = sorted(abs(int(a[key]) - int(b[key])) for a, b in pairs)
        if not diffs:
            return None
        mid = len(diffs) // 2
        median = diffs[mid] if len(diffs) % 2 else (diffs[mid - 1] + diffs[mid]) / 2
        return {
            "median_frames": median,
            "max_frames": diffs[-1],
            "median_s": round(median / fps, 3),
            "max_s": round(diffs[-1] / fps, 3),
            "within_10_frames": sum(d <= 10 for d in diffs),
            "n": len(diffs),
        }

    return {
        "clip_frame_first": stats("clip_frame_first"),
        "clip_frame_last": stats("clip_frame_last"),
    }


def compare_clips(first_by_clip, second_by_clip, clip_pairs, min_iou):
    """clip_pairs: [(first_id, second_id, first_failure, second_failure)] -> rows, pairs."""
    clip_rows, attempt_pairs = [], []
    for first_id, second_id, first_fail, second_fail in clip_pairs:
        a = first_by_clip.get(first_id, []) if first_fail else []
        b = second_by_clip.get(second_id, []) if second_fail else []
        pairs, only_first, only_second = pair_attempts(a, b, min_iou)
        clip_rows.append(
            {
                "clip_id": second_id,
                "first_failure": first_fail,
                "second_failure": second_fail,
                "failure_agree": first_fail == second_fail,
                "first_attempts": len(a),
                "second_attempts": len(b),
                "paired": len(pairs),
                "unpaired_first": only_first,
                "unpaired_second": only_second,
            }
        )
        for i, j, iou in pairs:
            attempt_pairs.append((second_id, a[i], b[j], iou))
    return clip_rows, attempt_pairs


# ---- run ------------------------------------------------------------------------------------
def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_config(config_path):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("rerate-agreement-config", config)
    _, taxonomy_sha = review.load_taxonomy(config["taxonomy"]["path"])
    if taxonomy_sha != config["taxonomy"]["sha256"]:
        raise ValueError("taxonomy differs from the pinned SHA-256")
    return config


def pair_rows(clip_id, first, second, iou, fields):
    row = {
        "clip_id": clip_id,
        "first_attempt": first["attempt"],
        "second_attempt": second["attempt"],
    }
    row["iou"] = None if iou is None else round(iou, 4)
    for key in ("clip_frame_first", "clip_frame_last"):
        row[f"first_{key}"], row[f"second_{key}"] = first[key], second[key]
    for field in fields:
        row[f"first_{field}"], row[f"second_{field}"] = first.get(field, ""), second.get(field, "")
    return row


def write_csv(path, rows):
    columns = list(rows[0]) if rows else ["clip_id"]
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run(config_path, output_root, command, lockfile):
    if v1.git("status", "--porcelain"):
        raise RuntimeError("working tree has uncommitted changes; commit before the run")
    config = load_config(config_path)
    fields = config["axes"] + config["secondary_fields"]
    min_iou = config["matching"]["min_iou"]
    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{config['run_label']}-{uuid4().hex[:8]}"
    out = Path(output_root) / config["analysis_id"] / run_id
    out.mkdir(parents=True)

    # primary: 702c2aa6 vs 34c61fb7
    p = config["rerate"]
    paths = {k: pinned_file(p[k], k) for k in p if isinstance(p[k], dict)}
    first_rows = read_rows(paths["first_sheet"])
    first_by_clip = judged_attempts(first_rows)
    excluded = json.loads(paths["first_excluded"].read_text(encoding="utf-8"))
    first_no_failure = {c["clip_id"] for c in excluded["clips"]}
    second_by_clip = judged_attempts(read_rows(paths["rerate_sheet"]))
    id_map = {r["new_clip_id"]: r["source_clip_id"] for r in read_rows(paths["rerate_map"])}
    second_no_failure = set(p["rerate_no_failure_clips"])
    tests = []
    known_first = {r["clip_id"] for r in first_rows} | first_no_failure
    tests.append(
        (
            "every re-rated clip maps to a first-round clip (judged or excluded as a success)",
            all(old in known_first for old in id_map.values()),
            f"{len(id_map)} mapped clips",
        )
    )
    unaccounted = [
        new for new in id_map if new not in second_by_clip and new not in second_no_failure
    ]
    tests.append(
        (
            "every re-rated clip is judged or recorded as 'no failure' by the rater",
            not unaccounted,
            f"unaccounted: {unaccounted}",
        )
    )
    clip_pairs = [
        (old, new, old not in first_no_failure, new not in second_no_failure)
        for new, old in sorted(id_map.items())
    ]
    clip_rows, pairs = compare_clips(first_by_clip, second_by_clip, clip_pairs, min_iou)
    label_pairs = [(a, b) for _, a, b, _ in pairs]
    primary = {
        "clips": len(clip_rows),
        "failure_agree": sum(r["failure_agree"] for r in clip_rows),
        "clips_with_failure_both": sum(
            r["first_failure"] and r["second_failure"] for r in clip_rows
        ),
        "attempt_count_agree": sum(
            r["first_attempts"] == r["second_attempts"] for r in clip_rows if r["failure_agree"]
        ),
        "first_attempts": sum(r["first_attempts"] for r in clip_rows),
        "second_attempts": sum(r["second_attempts"] for r in clip_rows),
        "paired_attempts": len(pairs),
        "unpaired_first": sum(r["unpaired_first"] for r in clip_rows),
        "unpaired_second": sum(r["unpaired_second"] for r in clip_rows),
        "iou_median": None,
        "axes": axis_table(label_pairs, config["axes"]),
        "all_axes_agree": sum(all(a[f] == b[f] for f in config["axes"]) for a, b in label_pairs),
        "secondary": axis_table(label_pairs, config["secondary_fields"]),
        "boundaries": boundary_stats(label_pairs, config["fps"]),
    }
    ious = sorted(iou for *_, iou in pairs)
    if ious:
        mid = len(ious) // 2
        primary["iou_median"] = round(
            ious[mid] if len(ious) % 2 else (ious[mid - 1] + ious[mid]) / 2, 4
        )
    write_csv(out / "rerate_clips.csv", clip_rows)
    write_csv(
        out / "rerate_attempt_pairs.csv", [pair_rows(c, a, b, i, fields) for c, a, b, i in pairs]
    )

    # secondary: episodes judged in 702c2aa6 and again in the natural folder (attempt order)
    n = config["natural"]
    npaths = {k: pinned_file(n[k], k) for k in n if isinstance(n[k], dict)}
    extra = json.loads(npaths["first_extra"].read_text(encoding="utf-8"))
    first_id = {}
    for clip in extra["clips"]:
        match = EXTRA_SOURCE.match(clip["source"])
        if match:
            first_id[int(match.group(1))] = clip["clip_id"]
    natural_id = {
        int(r["episode_index"]): r["clip_id"]
        for r in read_rows(npaths["clip_map"])
        if r["role"] == "natural_failure_candidate_consistency_recheck"
    }
    _, outcome_rows = review.read_csv(npaths["outcomes"])
    stage1 = {r["clip_id"]: r["has_failure"] for r in outcome_rows}
    natural_by_clip = judged_attempts(read_rows(npaths["sheet"]))
    tests.append(
        (
            "each consistency episode has one first-round clip and one natural-folder clip",
            all(e in first_id and e in natural_id for e in n["episodes"]),
            f"{len(n['episodes'])} episodes",
        )
    )
    nat_rows, nat_pairs = [], []
    for episode in n["episodes"]:
        old, new = first_id.get(episode), natural_id.get(episode)
        if old is None or new is None:
            continue
        a = first_by_clip.get(old, [])
        b = natural_by_clip.get(new, []) if stage1.get(new) == "YES" else []
        k = min(len(a), len(b))
        nat_rows.append(
            {
                "clip_id": new,
                "first_failure": bool(a),
                "second_stage1": stage1.get(new, ""),
                "failure_agree": bool(a) == (stage1.get(new) == "YES"),
                "first_attempts": len(a),
                "second_attempts": len(b),
                "paired_by_order": k,
            }
        )
        nat_pairs += [(new, a[i], b[i], None) for i in range(k)]
    secondary = {
        "clips": len(nat_rows),
        "failure_agree": sum(r["failure_agree"] for r in nat_rows),
        "attempt_count_agree": sum(r["first_attempts"] == r["second_attempts"] for r in nat_rows),
        "paired_attempts": len(nat_pairs),
        "axes": axis_table([(a, b) for _, a, b, _ in nat_pairs], config["axes"]),
    }
    write_csv(out / "natural_recheck_clips.csv", nat_rows)
    write_csv(
        out / "natural_recheck_attempt_pairs.csv",
        [pair_rows(c, a, b, i, fields) for c, a, b, i in nat_pairs],
    )

    summary = {"primary_rerate": primary, "secondary_natural_recheck": secondary}
    (out / "agreement_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    leaked = [
        f.name for f in out.iterdir() if re.search(r"episode", f.read_text(encoding="utf-8"), re.I)
    ]
    tests.append(("no output names an episode", not leaked, f"files naming an episode: {leaked}"))
    pins = [(p[k], k) for k in paths] + [(n[k], f"natural {k}") for k in npaths]
    inputs = [
        {"source": pin["path"], "version": label, "sha256": pin["sha256"]} for pin, label in pins
    ]
    generated = [
        {"path": str(f), "sha256": review.sha256(f)} for f in sorted(out.iterdir()) if f.is_file()
    ]
    text = (
        f"self agreement (same rater): {primary['failure_agree']}/{primary['clips']} clips agree on"
        f" failure present; {primary['paired_attempts']} attempt pairs, all six axes equal in"
        f" {primary['all_axes_agree']}; natural recheck {secondary['failure_agree']}"
        f"/{secondary['clips']} clips"
    )
    rec = record(
        config,
        config_path,
        run_id,
        executed_at,
        inputs,
        tests,
        generated,
        text,
        config["limitations"],
        command,
        lockfile,
        "REAL_G1_FAILURE",
    )
    (out / "run.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return out
