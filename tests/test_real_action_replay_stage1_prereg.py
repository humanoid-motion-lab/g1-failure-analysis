"""SYNTHETIC_FIXTURE: the stage-1 pre-registration draft is complete and nothing is frozen yet."""

import hashlib
import json
from pathlib import Path

from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads(
    (ROOT / "configs/real_action_replay_stage1_prereg.json").read_text(encoding="utf-8")
)


def _proposed(node, path=""):
    if isinstance(node, dict):
        if node.get("status") == "PROPOSED":
            yield path, node
        for k, v in node.items():
            yield from _proposed(v, f"{path}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _proposed(v, f"{path}[{i}]")


def test_draft_validates_and_is_not_frozen():
    validate("real-action-replay-stage1-config", CFG)
    assert CFG["status"] == "DRAFT_PROPOSED_VALUES"


def test_every_proposed_value_has_a_basis():
    found = list(_proposed(CFG))
    assert found
    for path, node in found:
        assert node.get("basis"), path
        assert "value" in node, path


def test_pinned_configs_match_files():
    for pin in CFG["pinned_configs"].values():
        assert hashlib.sha256((ROOT / pin["path"]).read_bytes()).hexdigest() == pin["sha256"]


def test_comparison_count_matches_holm_families():
    fall = len(CFG["fall_track"]["modifications"]) + len(CFG["fall_track"]["environment_controls"])
    reach = len(CFG["complete_failure_track"]["modifications"]) * 2
    assert CFG["analysis"]["comparisons_total"] == fall + reach == 12
