"""A04 synthetic-failure relation helpers on synthetic arrays only (SYNTHETIC_FIXTURE)."""

import json
from pathlib import Path

import numpy as np
import pytest

from g1_failure.graph import sim_failure_relations as sfr
from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]


def test_stratified_difference_removes_a_stratum_offset():
    # stratum b has a large offset and more failures; inside each stratum failure is +1
    values = [0, 0, 1, 1, 10, 11, 11, 11]
    is_fail = [0, 0, 1, 1, 0, 1, 1, 1]
    strata = ["a"] * 4 + ["b"] * 4
    assert sfr.stratified_difference(values, is_fail, strata) == pytest.approx(1.0)
    # a stratum without both labels does not count
    assert sfr.stratified_difference(values + [99], is_fail + [1], strata + ["c"]) == pytest.approx(
        1.0
    )


def test_stratified_permutation_detects_shift_and_not_noise_and_vectorises():
    rng = np.random.default_rng(3)
    strata = np.repeat(["a", "b", "c"], 20)
    is_fail = np.tile(np.r_[np.zeros(10), np.ones(10)], 3).astype(bool)
    offset = np.repeat([0.0, 5.0, -5.0], 20)
    shifted = offset + 1.0 * is_fail + 0.3 * rng.standard_normal(60)
    obs, p = sfr.stratified_permutation(shifted, is_fail, strata, 999, 0)
    assert obs == pytest.approx(1.0, abs=0.2) and p < 0.01
    noise = offset + rng.standard_normal(60)
    _, p = sfr.stratified_permutation(noise, is_fail, strata, 999, 0)
    assert p > 0.05
    obs2, p2 = sfr.stratified_permutation(np.c_[shifted, noise], is_fail, strata, 999, 0)
    assert obs2.shape == (2,) and obs2[0] == pytest.approx(obs)


def test_stratified_bootstrap_ci_covers_the_effect():
    rng = np.random.default_rng(4)
    strata = np.repeat(["a", "b"], 30)
    is_fail = np.tile(np.r_[np.zeros(15), np.ones(15)], 2).astype(bool)
    v = np.repeat([0.0, 3.0], 30) + 0.5 * is_fail + 0.2 * rng.standard_normal(60)
    lo, hi = sfr.stratified_bootstrap(v, is_fail, strata, 2000, 0.95, 0)
    assert lo < 0.5 < hi and hi - lo < 0.5


def test_mantel_identical_and_permuted_matrices():
    rng = np.random.default_rng(5)
    a = rng.standard_normal((8, 8))
    a = (a + a.T) / 2
    rho, p = sfr.mantel(a, a, 199, 0)
    assert rho == pytest.approx(1.0) and p < 0.05


def test_window_slice_anchor_and_stop_phase():
    phase = np.array(["settle"] * 100 + ["squeeze"] * 100 + ["release"] * 20)
    run = sfr.SimRun("x", "f", "SUCCESS", {}, None, None, phase)
    sl = sfr.window_slice(run, "squeeze", (-1.0, 3.0), "release", 50)
    assert (sl.start, sl.stop) == (50, 200)  # cut at the release phase
    assert sfr.window_slice(run, "lift", (0.0, 3.0), "release", 50) is None


def test_config_is_schema_valid_and_simulated():
    config = json.loads(
        (ROOT / "configs/a04_sim_failure_relations_exploratory.json").read_text("utf-8")
    )
    validate("sim-failure-relations-config", config)
    assert config["status"] == "EXPLORATORY_BEFORE_PROFILE_AGREEMENT"
    assert config["inputs"]["frozen_config"]["sha256"].startswith("de920f6c")
    assert any("SIM_FAILURE" in line for line in config["limitations"])
    assert "/home/" not in json.dumps(config)
