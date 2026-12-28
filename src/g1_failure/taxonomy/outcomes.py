"""Stage 1 of two-stage judging: clip_outcomes.csv (does the clip show a failure?).

A judge folder that holds clip_outcomes.csv is judged in two stages:
1. per clip: YES / NO / UNDETERMINED (with a taxonomy unresolved code);
2. YES clips only: per-attempt rows in the unchanged taxonomy v1 judge sheet.
NO and UNDETERMINED clips keep their blank sheet row; they count as complete through this
file. The taxonomy file, the sheet schema and the NOT_REPRESENTABLE rule are unchanged.
"""

from jsonschema import ValidationError

from g1_failure.taxonomy import review
from g1_failure.validation import validate

FILE_NAME = "clip_outcomes.csv"
COLUMNS = [
    "clip_id",
    "has_failure",
    "unresolved_code",
    "evidence",
    "rater",
    "reviewed_at",
    "taxonomy_sha256",
]
VALUES = ("YES", "NO", "UNDETERMINED")
WITHOUT_ATTEMPTS = ("NO", "UNDETERMINED")


def blank_rows(clip_ids, taxonomy_sha):
    return [
        {column: "" for column in COLUMNS} | {"clip_id": c, "taxonomy_sha256": taxonomy_sha}
        for c in sorted(clip_ids)
    ]


def is_pending(row):
    return not (row.get("has_failure") or "").strip()


def row_errors(row, reasons, taxonomy_sha):
    """Messages for one judged row (empty list = valid)."""
    errors = []
    try:
        validate("clip-outcome-row", {k: (row.get(k) or "").strip() for k in COLUMNS})
    except ValidationError as error:
        path = "/".join(str(p) for p in error.absolute_path) or "row"
        errors.append(f"{path}: {error.message}")
    code = (row.get("unresolved_code") or "").strip()
    if code and code not in reasons:
        errors.append(f"unresolved_code {code} is not a taxonomy unresolved code")
    if (row.get("taxonomy_sha256") or "").strip() != taxonomy_sha:
        errors.append("taxonomy_sha256 does not match the taxonomy file")
    return errors


def validate_file(columns, rows, reasons, taxonomy_sha, clip_ids):
    """(errors, summary) for a whole clip_outcomes.csv."""
    errors = []
    if columns != COLUMNS:
        errors.append(f"columns differ from {COLUMNS}")
    ids = [r["clip_id"] for r in rows]
    if sorted(ids) != sorted(clip_ids) or len(set(ids)) != len(ids):
        errors.append("clip IDs differ from the judge sheet clips (each clip exactly once)")
    for row in rows:
        if is_pending(row):
            if (row.get("taxonomy_sha256") or "").strip() != taxonomy_sha:
                errors.append(f"{row['clip_id']}: taxonomy_sha256 does not match")
            continue
        errors += [f"{row['clip_id']}: {m}" for m in row_errors(row, reasons, taxonomy_sha)]
    summary = {v: sum(r["has_failure"] == v for r in rows) for v in VALUES}
    summary["pending"] = sum(is_pending(r) for r in rows)
    return errors, summary


def read(path):
    return review.read_csv(path)


def write(path, rows):
    review.write_csv(path, COLUMNS, rows)
