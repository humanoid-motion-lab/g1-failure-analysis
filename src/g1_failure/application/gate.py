"""Gate for failure episodes: they are readable only through a complete, valid judgement file.

The judgement file is the output of `review-validate --merged-out` (judged rows with episode
index and log frames). Without it, or if it does not match the fixed taxonomy, nothing in the
failure range is loaded.
"""

import hashlib
from pathlib import Path

from g1_failure.taxonomy import review


class FailureDataLocked(PermissionError):
    """Raised when failure episodes are requested without a valid judgement file."""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_judgements(merged_path, taxonomy_path, expected_taxonomy_sha, failure_range, require_all):
    """Return (rows, episodes) from the merged judgement file, or raise FailureDataLocked."""
    merged_path = Path(merged_path).expanduser()
    if not merged_path.is_file():
        raise FailureDataLocked(
            f"judgement file {merged_path} not found; failure episodes stay locked"
        )
    taxonomy, taxonomy_sha = review.load_taxonomy(taxonomy_path)
    if taxonomy_sha != expected_taxonomy_sha:
        raise FailureDataLocked("taxonomy file differs from the fixed taxonomy SHA-256")
    columns, rows = review.read_csv(merged_path)
    missing = [c for c in review.MERGED_COLUMNS if c not in columns]
    if missing:
        raise FailureDataLocked(f"judgement file lacks merged columns {missing}")
    if not rows:
        raise FailureDataLocked("judgement file has no judged rows")
    sheet_columns = [c for c in columns if c in review.SHEET_COLUMNS]
    sheet_rows = [{k: r[k] for k in review.SHEET_COLUMNS} for r in rows]
    errors, _ = review.validate_sheet(
        sheet_columns, sheet_rows, taxonomy, taxonomy_sha, require_complete=True
    )
    if errors:
        raise FailureDataLocked(f"judgement file fails validation: {errors[:3]}")
    low, high = failure_range
    episodes = sorted({int(r["episode_index"]) for r in rows})
    outside = [e for e in episodes if not low <= e <= high]
    if outside:
        raise FailureDataLocked(f"judgement rows outside the failure range: {outside}")
    if require_all and episodes != list(range(low, high + 1)):
        absent = sorted(set(range(low, high + 1)) - set(episodes))
        raise FailureDataLocked(f"judging incomplete; episodes without judgements: {absent}")
    for row in rows:
        row["episode_index"] = int(row["episode_index"])
        row["attempt"] = int(row["attempt"])
        row["log_frame_first"] = int(row["log_frame_first"])
        row["log_frame_last"] = int(row["log_frame_last"])
    return rows, episodes, taxonomy
