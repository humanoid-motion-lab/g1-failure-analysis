"""Literature evidence records: schema validity and usage rules."""

import json
from pathlib import Path

import pytest
from jsonschema import ValidationError

from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "docs" / "literature" / "literature_evidence.jsonl"
CORRECTIONS = ROOT / "docs" / "corrections" / "PRIOR_OUTPUT_CORRECTIONS.md"


def records():
    return [json.loads(line) for line in RECORDS.read_text(encoding="utf-8").splitlines()]


def test_all_records_validate_and_ids_are_unique():
    rows = records()
    for row in rows:
        validate("literature-evidence", row)
    ids = [row["evidence_id"] for row in rows]
    assert len(ids) == len(set(ids))


def test_current_records_are_summary_checked_and_not_citable():
    for row in records():
        assert row["verification_level"] == "SUMMARY_CHECKED"
        assert row["report_citable"] is False


def test_citable_record_requires_source_check():
    row = records()[0] | {"report_citable": True}
    with pytest.raises(ValidationError):
        validate("literature-evidence", row)
    validate("literature-evidence", row | {"verification_level": "SOURCE_CHECKED"})


def test_code_record_requires_commit_and_collection_note():
    row = next(r for r in records() if r["source_type"] == "code")
    with pytest.raises(ValidationError):
        validate("literature-evidence", row | {"version": "main"})
    missing = {k: v for k, v in row.items() if k != "collection_time_note"}
    with pytest.raises(ValidationError):
        validate("literature-evidence", missing)


def test_corrections_reference_existing_evidence():
    ids = {row["evidence_id"] for row in records()}
    text = CORRECTIONS.read_text(encoding="utf-8")
    cited = {token.strip(",") for token in text.split() if token.startswith("LIT-")}
    assert cited and cited <= ids
