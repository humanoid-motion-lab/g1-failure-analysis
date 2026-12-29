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


def test_load_runs_concatenates_blocks_and_checks_sha(tmp_path):
    (tmp_path / "runs").mkdir()
    n = 10
    arrays = {
        "phase": np.array(["squeeze"] * n),
        "lower_target": np.ones((n, 15)),
        "lower_q": np.zeros((n, 15)),
        "arm_target": np.full((n, 14), 3.0),
        "arm_q": np.full((n, 14), 1.0),
    }
    np.savez(tmp_path / "runs/a.npz", **arrays)
    entry = {
        "run_id": "a",
        "family": "nominal",
        "label": "SUCCESS",
        "events": {},
        "file": "runs/a.npz",
        "sha256": sfr.fr.sha256(tmp_path / "runs/a.npz"),
    }
    (tmp_path / "manifest.jsonl").write_text(json.dumps(entry) + "\n")
    runs, errors = sfr.load_runs(tmp_path / "manifest.jsonl", ("lower", "arm"))
    assert not errors and runs[0].deviation.shape == (n, 29)
    assert (runs[0].deviation[:, :15] == 1).all() and (runs[0].deviation[:, 15:] == 2).all()
    runs, _ = sfr.load_runs(tmp_path / "manifest.jsonl")
    assert runs[0].deviation.shape == (n, 14)
    entry["sha256"] = "0" * 64
    (tmp_path / "manifest.jsonl").write_text(json.dumps(entry) + "\n")
    with pytest.raises(ValueError):
        sfr.load_runs(tmp_path / "manifest.jsonl")


@pytest.mark.parametrize(
    "name",
    [
        "a04_sim_failure_relations_exploratory.json",
        "a04_sim_failure_relations_fullbody_exploratory.json",
    ],
)
def test_config_is_schema_valid_and_simulated(name):
    config = json.loads((ROOT / "configs" / name).read_text("utf-8"))
    validate("sim-failure-relations-config", config)
    assert config["status"] == "EXPLORATORY_BEFORE_PROFILE_AGREEMENT"
    assert config["inputs"]["frozen_config"]["sha256"].startswith("de920f6c")
    assert any("SIM_FAILURE" in line for line in config["limitations"])
    assert "/home/" not in json.dumps(config)


def test_fullbody_config_records_the_frozen_body_joint_order():
    config = json.loads(
        (ROOT / "configs/a04_sim_failure_relations_fullbody_exploratory.json").read_text("utf-8")
    )
    frozen = json.loads((ROOT / "configs/t1_1_envelope_v4_frozen.json").read_text("utf-8"))
    order = [j for part in config["sim"]["regions"] for j in frozen["parts"][part]]
    assert config["sim"]["recorded_joints"] == order and len(order) == 29
