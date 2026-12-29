"""Stage 1 pre-registration config of synthetic generation v2 (config checks only, no sim)."""

import copy
import json
from pathlib import Path

import pytest
from jsonschema import ValidationError

from g1_failure.simfail import stage1_prereg

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "sim_v2_stage1_prereg.json"


@pytest.fixture
def config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def test_draft_config_validates_and_lists_pending(config):
    pending = stage1_prereg.check(config)
    assert config["status"] == "DRAFT_PROPOSED_VALUES"
    assert "verdict.min_effect" in pending
    assert "causes[heavy].calibration_grid" in pending
    assert config["data_category"] == "SIM_FAILURE" and config["provenance"] == "simulated"


def test_real_only_criteria_are_marked(config):
    criteria = {c["criterion_id"]: c for c in config["penalty"]["criteria"]}
    for k in ("R4", "R7"):
        assert criteria[k]["sim_status"] == "REAL_ONLY_NOT_VALIDATED_IN_SIM"
        assert "실측 전용, 시뮬 검증 안 됨" in criteria[k]["note"]
    bad = copy.deepcopy(config)
    for c in bad["penalty"]["criteria"]:
        if c["criterion_id"] == "R4":
            c["sim_status"] = "STAGE1_TARGET"
    with pytest.raises(ValidationError):
        stage1_prereg.check(bad)


def test_frozen_requires_all_confirmed(config):
    frozen = copy.deepcopy(config)
    frozen["status"] = "FROZEN"
    with pytest.raises(ValidationError, match="PROPOSED"):
        stage1_prereg.check(frozen)

    def confirm(node):
        if isinstance(node, dict):
            if set(node) == {"value", "status", "basis"}:
                node["status"] = "CONFIRMED"
            for v in node.values():
                confirm(v)
        elif isinstance(node, list):
            for v in node:
                confirm(v)

    confirm(frozen)
    assert stage1_prereg.check(frozen) == []


def test_holm_counts_and_cells(config):
    assert config["comparisons"]["n_tests"] == {
        "H1_observable": 2,
        "H2_privileged": 3,
        "H3_exploratory_matrix": 24,
        "total": 29,
    }
    bad = copy.deepcopy(config)
    bad["comparisons"]["holm_families"][0]["cells"].append(["R4", "early_close"])
    with pytest.raises(ValidationError, match="R4"):
        stage1_prereg.check(bad)
    bad = copy.deepcopy(config)
    bad["comparisons"]["n_tests"]["total"] = 30
    with pytest.raises(ValidationError, match="n_tests"):
        stage1_prereg.check(bad)


def test_v1_generation_config_unchanged(config):
    import hashlib

    base = config["base_generation_config"]
    assert hashlib.sha256((ROOT / base["path"]).read_bytes()).hexdigest() == base["sha256"]
