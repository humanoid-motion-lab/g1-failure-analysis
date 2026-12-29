"""Failure-type graph helpers on synthetic inputs (SYNTHETIC_FIXTURE)."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from g1_failure.graph import failure_type_graphs as ftg
from g1_failure.validation import validate


def run(fam, label):
    return SimpleNamespace(family=fam, label=label, run_id=f"{fam}-{label}")


def test_type_groups_maps_codes_and_drops_unknown():
    groups = {"NO_REACH": ["NO_REACH"], "CONTACT": ["EMPTY_CLOSE", "SLIP_OR_DROP"]}
    codes = {1: "NO_REACH", 2: "EMPTY_CLOSE", 3: "UNDETERMINED", 4: "SLIP_OR_DROP"}
    assert ftg.type_groups(codes, groups) == {1: "NO_REACH", 2: "CONTACT", 4: "CONTACT"}


def test_type_structure_value_and_permutation():
    s = np.full((6, 6), 0.1)
    s[:3, :3] = 0.7
    s[3:, 3:] = 0.5
    np.fill_diagonal(s, 1.0)
    types = ["a"] * 3 + ["b"] * 3
    assert ftg.type_structure(s, types) == pytest.approx(0.6 - 0.1)
    assert ftg.type_structure_test(s, types, None, 500, 0)["p"] < 0.2
    # within strata: a stratum with one type is skipped
    strata = ["x"] * 3 + ["y"] * 3
    assert np.isnan(ftg.type_structure(s, types, strata))


def test_type_structure_detects_planted_types_within_strata():
    rng = np.random.default_rng(2)
    n = 24
    types = np.array(["a", "b"] * 12)
    strata = np.array(["f1"] * 12 + ["f2"] * 12)
    s = 0.2 + 0.02 * rng.normal(size=(n, n))
    s = (s + s.T) / 2
    s[np.ix_(types == "a", types == "a")] += 0.2
    np.fill_diagonal(s, 1.0)
    assert ftg.type_structure_test(s, types, strata, 500, 0)["p"] < 0.05


def test_family_selection_rules():
    runs = (
        [run("push", "DROP")] * 4
        + [run("push", "SUCCESS")] * 3
        + [run("push", "FALL")] * 3
        + [run("weak", "NO_CONTACT")] * 5
        + [run("weak", "SUCCESS")]
    )
    assert ftg.sim_type_families(runs, "SUCCESS", "DROP", 3) == ["push"]
    assert ftg.sim_type_families(runs, "SUCCESS", "NO_CONTACT", 3) == []
    assert ftg.multi_type_families(runs, "SUCCESS", 3) == {"push": ["DROP", "FALL"]}


def test_group_r_is_fisher_z_mean_and_spearman_of_identical_graphs_is_one():
    a = np.array([[1.0, 0.5], [0.5, 1.0]])
    b = np.array([[1.0, 0.1], [0.1, 1.0]])
    g = ftg.group_r([a, b])
    assert g[0, 1] == pytest.approx(np.tanh((np.arctanh(0.5) + np.arctanh(0.1)) / 2))
    rng = np.random.default_rng(0)
    m = rng.uniform(-1, 1, (6, 6))
    m = (m + m.T) / 2
    assert ftg.upper_spearman(m, m) == pytest.approx(1.0)


def test_config_is_schema_valid_and_pins_the_shared_bases():
    root = Path(__file__).resolve().parents[1] / "configs"
    c = json.loads((root / "a04_failure_type_graphs_exploratory.json").read_text("utf-8"))
    validate("failure-type-graphs-config", c)
    other = json.loads((root / "a04_window_similarity_exploratory.json").read_text("utf-8"))
    assert c["base_configs"] == other["base_configs"]
