"""Signal-consistency config: schema, taxonomy coverage, and list-only rules."""

import hashlib
import json
from pathlib import Path

from g1_failure.taxonomy import review
from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "taxonomy" / "signal_consistency.json"


def test_config_validates_and_pins_taxonomy():
    config = json.loads(CONFIG.read_text())
    validate("signal-consistency", config)
    taxonomy_path = ROOT / config["taxonomy"]["path"]
    assert hashlib.sha256(taxonomy_path.read_bytes()).hexdigest() == config["taxonomy"]["sha256"]


def test_every_taxonomy_code_has_one_expectation():
    config = json.loads(CONFIG.read_text())
    taxonomy, _ = review.load_taxonomy(ROOT / config["taxonomy"]["path"])
    allowed = review.allowed_codes(taxonomy)
    covered = [(e["field"], e["code"]) for e in config["expectations"]]
    assert len(covered) == len(set(covered))
    expected = {(f, c) for f, codes in allowed.items() for c in codes if c != "UNDETERMINED"}
    assert set(covered) == expected


def test_conditions_use_defined_signals_and_references():
    config = json.loads(CONFIG.read_text())
    for entry in config["expectations"]:
        for condition in entry.get("all_of", []):
            assert condition["signal"] in config["signals"]
            if "reference" in condition:
                assert condition["reference"] in config["reference_thresholds"]
            else:
                assert "value" in condition or condition["op"] in ("is_true", "is_false")


def test_rules_are_list_only():
    rules = json.loads(CONFIG.read_text())["rules"]
    assert rules["mismatch_action"] == "list_only"
    assert rules["modify_judgements"] is False and rules["use_in_analysis"] is False
