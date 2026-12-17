"""Phase 0 JSON Schema and cross-record checks."""

import json
from functools import cache
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError

SCHEMAS = Path(__file__).with_name("contracts")


@cache
def validator(name):
    schema = json.loads((SCHEMAS / f"{name}.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)


def validate(name, record):
    validator(name).validate(record)
    if name == "manifest":
        start, end = record["start_s"], record["end_s"]
        if start is not None and end is not None and end <= start:
            raise ValidationError("end_s must be greater than start_s")
    if name == "run" and record["data_category"] != "SYNTHETIC_FIXTURE":
        if record["git_commit_sha"] is None:
            raise ValidationError("A Git commit SHA is required for non-fixture runs")


def validate_pair(pair, simulation, real):
    """Require two verified counterpart logs and explicit matching identifiers."""
    validate("sim-to-real-pair", pair)
    for side, record, category in (
        ("simulation", simulation, "SIM_SUCCESS"),
        ("real", real, "REAL_G1_FAILURE"),
    ):
        validate("manifest", record)
        reference = {key: record[key] for key in ("dataset_id", "episode_id", "segment_id")}
        if (
            record["data_category"] != category
            or record["access_status"] != "VERIFIED_LOG"
            or pair[side] != reference
            or record["pair_id"] != pair["pair_id"]
        ):
            raise ValidationError(f"Unverified or inconsistent counterpart: {side}")
    if pair["simulation"] == pair["real"]:
        raise ValidationError("Counterpart log references must differ")
    for key in (
        "robot_model",
        "policy_id",
        "command_id",
        "action_id",
        "initial_condition_id",
        "robot_configuration_id",
    ):
        if simulation[key] is None or simulation[key] != real[key]:
            raise ValidationError(f"Counterpart mismatch or missing identifier: {key}")
