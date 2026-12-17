import csv
import json
from pathlib import Path

import networkx as nx
import pytest
from jsonschema import ValidationError

from g1_failure.__main__ import main
from g1_failure.graph.export import export_graph
from g1_failure.validation import SCHEMAS, validate, validate_pair, validator

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture
def manifest():
    return json.loads((FIXTURES / "synthetic_manifest.json").read_text())


@pytest.fixture
def graph():
    return json.loads((FIXTURES / "synthetic_graph.json").read_text())


@pytest.mark.parametrize("schema_path", sorted(SCHEMAS.glob("*.schema.json")))
def test_schema_definition(schema_path):
    validator(schema_path.name.removesuffix(".schema.json"))


def test_synthetic_manifest_is_valid(manifest):
    validate("manifest", manifest)
    assert manifest["data_category"] == "SYNTHETIC_FIXTURE"


@pytest.mark.parametrize(
    "changes",
    [
        {"data_category": "REAL_G1_FAILURE", "outcome": "FAILURE"},
        {"data_category": "SIM_SUCCESS", "provenance": "robot_measured"},
        {"outcome": "FAILURE"},
        {"start_s": 2},
    ],
)
def test_rejects_inconsistent_manifest(manifest, changes):
    with pytest.raises(ValidationError):
        validate("manifest", manifest | changes)


def test_pair_requires_matching_verified_counterparts(manifest):
    # In-memory synthetic records exercise schema branches for log categories.
    common = manifest | {
        "access_status": "VERIFIED_LOG",
        "outcome_evidence": "Fixture assertion",
        "license": "Fixture license",
        "data_uri": "fixture://counterpart",
        "sha256": "a" * 64,
        "robot_model": "Unitree G1",
        "robot_configuration_id": "fixture-robot",
        "policy_id": "fixture-policy",
        "command_id": "fixture-command",
        "initial_condition_id": "fixture-initial",
        "pair_id": "fixture-pair",
    }
    sim = common | {
        "provenance": "simulated",
        "outcome": "SUCCESS",
        "data_category": "SIM_SUCCESS",
    }
    real = common | {
        "provenance": "robot_measured",
        "outcome": "FAILURE",
        "episode_id": "fixture-02",
        "data_category": "REAL_G1_FAILURE",
        "sha256": "b" * 64,
    }
    keys = ("dataset_id", "episode_id", "segment_id")
    pair = {
        "schema_version": "0.1.0",
        "pair_id": "fixture-pair",
        "data_category": "SIM_SUCCESS_REAL_FAILURE_PAIR",
        "simulation": {key: sim[key] for key in keys},
        "real": {key: real[key] for key in keys},
        "evidence": dict.fromkeys(
            (
                "policy",
                "command",
                "action",
                "initial_conditions",
                "robot_configuration",
                "corresponding_execution",
            ),
            "SYNTHETIC_FIXTURE",
        ),
    }
    validate_pair(pair, sim, real)
    with pytest.raises(ValidationError, match="policy_id"):
        validate_pair(pair, sim, real | {"policy_id": "different"})
    with pytest.raises(ValidationError, match="counterpart"):
        validate_pair(pair, sim, real | {"access_status": "UNVERIFIED"})


def test_draft_parameters_are_unset():
    profile = json.loads((ROOT / "configs" / "joint_graph.draft.json").read_text())
    validate("joint-graph-config", profile)
    assert profile["sampling_period_s"] is None
    assert profile["edge_threshold"] is None
    with pytest.raises(ValidationError):
        validate("joint-graph-config", profile | {"status": "APPROVED"})


def test_missing_joint_sample():
    sample = {
        "episode_id": "fixture",
        "timestamp_s": 0,
        "joint_id": "fixture-joint",
        "position_rad": None,
        "velocity_rad_s": None,
        "target_rad": None,
        "torque_nm": None,
        "validity": "MISSING",
    }
    validate("joint-sample", sample)
    with pytest.raises(ValidationError):
        validate("joint-sample", sample | {"timestamp_s": -1})


def test_graph_round_trip(graph, tmp_path):
    nodes, edges, gexf = export_graph(graph, tmp_path)
    restored = nx.read_gexf(gexf)
    assert set(restored.nodes) == {"fixture-joint-a", "fixture-joint-b"}
    assert restored.nodes["fixture-joint-a"]["data_category"] == "SYNTHETIC_FIXTURE"
    assert restored["fixture-joint-a"]["fixture-joint-b"]["weight"] == 1
    with nodes.open(newline="") as handle:
        assert [row["Id"] for row in csv.DictReader(handle)] == list(restored.nodes)
    with edges.open(newline="") as handle:
        assert next(csv.DictReader(handle))["Source"] == "fixture-joint-a"


@pytest.mark.parametrize("change", ["negative", "missing-node", "duplicate", "direction"])
def test_rejects_invalid_graph(graph, tmp_path, change):
    edge = graph["edges"][0]
    if change == "negative":
        edge["Weight"] = -1
    elif change == "missing-node":
        edge["Target"] = "missing"
    elif change == "duplicate":
        graph["edges"].append(edge.copy())
    elif change == "direction":
        edge["Type"] = "Directed"
    with pytest.raises(ValidationError):
        export_graph(graph, tmp_path)
    assert not list(tmp_path.iterdir())


def test_smoke_creates_distinct_records(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    main(["smoke", "--output-root", str(tmp_path)])
    main(["smoke", "--output-root", str(tmp_path)])
    runs = sorted((tmp_path / "PHASE0").glob("*/run.json"))
    assert len(runs) == 2
    for path in runs:
        record = json.loads(path.read_text())
        validate("run", record)
        assert record["run_id"] == path.parent.name
        assert record["data_category"] == "SYNTHETIC_FIXTURE"
        assert record["next_stage_ready"] is False
