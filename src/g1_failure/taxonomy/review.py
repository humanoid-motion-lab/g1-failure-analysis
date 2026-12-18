"""Failure-mode taxonomy loading and review-sheet validation.

The validator never judges a clip. It only checks that what a human rater entered is
complete, uses taxonomy codes, and can be mapped back to episode log frames.
"""

import csv
import hashlib
import json
from pathlib import Path

from jsonschema import ValidationError

from g1_failure.validation import validate

SHEET_COLUMNS = [
    "clip_id",
    "attempt",
    "clip_frame_first",
    "clip_frame_last",
    "stage",
    "manner",
    "bag_position",
    "hand_state",
    "posture",
    "recovery",
    "unresolved_codes",
    "evidence",
    "confidence",
    "rater",
    "occlusion",
    "reviewed_at",
    "taxonomy_sha256",
]
CATEGORY_FIELDS = ["stage", "manner", "bag_position", "hand_state", "posture", "recovery"]
JUDGED_FIELDS = [*CATEGORY_FIELDS, "evidence", "confidence", "rater", "reviewed_at"]
INTEGER_FIELDS = ["attempt", "clip_frame_first", "clip_frame_last"]
CLIP_MAP_COLUMNS = ["clip_id", "episode_index", "start_frame", "end_frame", "fps", "non_blind"]
MERGED_COLUMNS = [
    "episode_index",
    "non_blind",
    "log_frame_first",
    "log_frame_last",
    "time_first_s",
    "time_last_s",
    *SHEET_COLUMNS,
]
UNDETERMINED = "UNDETERMINED"
NOT_REPRESENTABLE = "NOT_REPRESENTABLE"
NOT_REPRESENTABLE_LIMIT = 3


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_taxonomy(path):
    """Validated taxonomy dict and its file SHA-256."""
    taxonomy = json.loads(Path(path).read_text(encoding="utf-8"))
    validate("failure-taxonomy", taxonomy)
    allowed = allowed_codes(taxonomy)
    if set(allowed) != set(CATEGORY_FIELDS):
        raise ValidationError(f"Taxonomy must define {CATEGORY_FIELDS}, got {sorted(allowed)}")
    return taxonomy, sha256(path)


def allowed_codes(taxonomy):
    """Map each sheet category field to its set of taxonomy codes."""
    allowed = {}
    for axis in taxonomy["axes"]:
        for field in axis.get("fields", [axis]):
            codes = [c["code"] for c in field["categories"]]
            if len(codes) != len(set(codes)):
                raise ValidationError(f"Duplicate codes in {field['id']}")
            if UNDETERMINED not in codes:
                raise ValidationError(f"{field['id']} lacks {UNDETERMINED}")
            allowed[field["id"]] = set(codes)
    return allowed


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path, columns, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def is_pending(row):
    return all(not (row.get(field) or "").strip() for field in JUDGED_FIELDS)


def parse_row(row):
    record = {key: (row.get(key) or "").strip() for key in SHEET_COLUMNS}
    for key in INTEGER_FIELDS:
        try:
            record[key] = int(record[key])
        except ValueError:
            pass  # left as string so the schema reports the type error
    codes = record["unresolved_codes"]
    record["unresolved_codes"] = [c.strip() for c in codes.split("|") if c.strip()]
    return record


def validate_sheet(columns, rows, taxonomy, taxonomy_sha, clip_ids=None, require_complete=False):
    """Return (errors, summary). Errors are human-readable strings with row numbers."""
    errors = []
    missing = [c for c in SHEET_COLUMNS if c not in columns]
    extra = [c for c in columns if c not in SHEET_COLUMNS]
    if missing or extra:
        return [f"columns: missing {missing}, unexpected {extra}"], {}
    allowed = allowed_codes(taxonomy)
    reasons = {c["code"] for c in taxonomy["unresolved_codes"]}
    seen = set()
    judged = pending = 0
    for number, row in enumerate(rows, start=2):
        label = f"row {number}"
        clip = (row.get("clip_id") or "").strip()
        if clip_ids is not None and clip not in clip_ids:
            errors.append(f"{label}: unknown clip_id {clip!r}")
        if is_pending(row):
            pending += 1
            if require_complete:
                errors.append(f"{label}: not judged yet")
            continue
        judged += 1
        record = parse_row(row)
        try:
            validate("failure-review-row", record)
        except ValidationError as error:
            path = "/".join(str(p) for p in error.absolute_path) or "row"
            errors.append(f"{label}: {path}: {error.message}")
            continue
        for field in CATEGORY_FIELDS:
            if record[field] not in allowed[field]:
                errors.append(
                    f"{label}: {field}={record[field]} not in taxonomy {sorted(allowed[field])}"
                )
        unknown = [c for c in record["unresolved_codes"] if c not in reasons]
        if unknown:
            errors.append(f"{label}: unknown unresolved codes {unknown}")
        undetermined = [f for f in CATEGORY_FIELDS if record[f] == UNDETERMINED]
        if undetermined and not record["unresolved_codes"]:
            errors.append(f"{label}: {undetermined} UNDETERMINED requires unresolved_codes")
        if record["unresolved_codes"] and not undetermined:
            errors.append(f"{label}: unresolved_codes given but no axis is UNDETERMINED")
        if record["clip_frame_first"] > record["clip_frame_last"]:
            errors.append(f"{label}: clip_frame_first > clip_frame_last")
        if record["taxonomy_sha256"] != taxonomy_sha:
            errors.append(f"{label}: taxonomy_sha256 does not match the taxonomy file")
        key = (record["clip_id"], record["attempt"])
        if key in seen:
            errors.append(f"{label}: duplicate clip_id/attempt {key}")
        seen.add(key)
    not_representable = sum(
        NOT_REPRESENTABLE in parse_row(row)["unresolved_codes"]
        for row in rows
        if not is_pending(row)
    )
    summary = {
        "rows": len(rows),
        "judged": judged,
        "pending": pending,
        "errors": len(errors),
        "not_representable": not_representable,
    }
    if not_representable >= NOT_REPRESENTABLE_LIMIT:
        summary["warning"] = (
            f"{not_representable} NOT_REPRESENTABLE rows: stop judging and review taxonomy v2"
        )
    return errors, summary


def read_clip_map(path):
    columns, rows = read_csv(path)
    missing = [c for c in CLIP_MAP_COLUMNS if c not in columns]
    if missing:
        raise ValidationError(f"clip map lacks columns {missing}")
    return {
        row["clip_id"]: {
            "episode_index": int(row["episode_index"]),
            "start_frame": int(row["start_frame"]),
            "end_frame": int(row["end_frame"]),
            "fps": int(row["fps"]),
            "non_blind": row["non_blind"] == "true",
        }
        for row in rows
    }


def merge_with_clip_map(rows, clip_map):
    """Judged rows with episode index, log frames, time and non_blind added."""
    merged = []
    for row in rows:
        if is_pending(row):
            continue
        clip = clip_map[row["clip_id"].strip()]
        first = clip["start_frame"] + int(row["clip_frame_first"])
        last = clip["start_frame"] + int(row["clip_frame_last"])
        if last >= clip["end_frame"]:
            raise ValidationError(f"{row['clip_id']}: clip frame beyond clip end")
        merged.append(
            {
                "episode_index": clip["episode_index"],
                "non_blind": "true" if clip["non_blind"] else "false",
                "log_frame_first": first,
                "log_frame_last": last,
                "time_first_s": round(first / clip["fps"], 3),
                "time_last_s": round(last / clip["fps"], 3),
                **{key: row[key] for key in SHEET_COLUMNS},
            }
        )
    return merged
