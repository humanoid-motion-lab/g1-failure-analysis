"""A04 exploratory relation helpers on synthetic arrays only (SYNTHETIC_FIXTURE)."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from g1_failure.graph import failure_relation_figures as fig
from g1_failure.graph import failure_relations as fr
from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]


def episode(n=400, pick=(50, 350)):
    return SimpleNamespace(frame=np.arange(n), pick_start=pick[0], pick_end=pick[1])


def test_closure_mask_respects_pick_phase_window_and_release():
    ep = episode()
    mask = fr.closure_mask(ep, anchor=100, release=None, start_s=-1.0, end_s=3.0, fps=50)
    assert mask.sum() == 200 and ep.frame[mask][0] == 50 and ep.frame[mask][-1] == 249
    mask = fr.closure_mask(ep, anchor=100, release=180, start_s=-1.0, end_s=3.0, fps=50)
    assert ep.frame[mask][-1] == 179  # frames from the release on are not used
    mask = fr.closure_mask(ep, anchor=60, release=None, start_s=-1.0, end_s=3.0, fps=50)
    assert ep.frame[mask][0] == 50  # never before the pick phase
    assert fr.span_mask(ep, 10, 60).sum() == 11


def test_sign_flip_detects_a_consistent_shift_and_not_noise():
    rng = np.random.default_rng(1)
    obs, p, n = fr.sign_flip(1.0 + 0.1 * rng.standard_normal(12), 2000, 0)
    assert n == 12 and obs > 0.9 and p < 0.01
    _, p, _ = fr.sign_flip(rng.standard_normal(12), 2000, 0)
    assert p > 0.05
    assert np.isnan(fr.sign_flip([np.nan, 1.0], 100, 0)[1])  # fewer than 2 finite values


def test_two_sample_permutation_p_definition():
    obs, p = fr.two_sample([5.0, 5.1, 4.9, 5.2], [0.0, 0.1, -0.1, 0.2], 999, 0)
    assert obs == pytest.approx(5.0) and p == pytest.approx(1 / 70, abs=0.02)
    # the smallest possible p is 1 / (B + 1)
    _, p = fr.two_sample([1.0, 1.0], [1.0, 1.0], 99, 0)
    assert p == 1.0


def test_family_and_region_mean():
    assert fr.family_of("cell:waist|left_arm") == "region_cells"
    assert fr.family_of("global_strength") == "global"
    metrics = {
        1: {"cell:a|a": 0.2, "cell:a|b": 0.4, "cell:b|b": 0.6},
        2: {"cell:a|a": 0.4, "cell:a|b": np.nan, "cell:b|b": 0.6},
    }
    out = fig.region_mean(metrics, ["a", "b"])
    assert out[0, 0] == pytest.approx(0.3) and out[0, 1] == out[1, 0] == pytest.approx(0.4)


def test_config_is_schema_valid_exploratory_and_pins_frozen_inputs():
    config = json.loads(
        (ROOT / "configs/a04_failure_relations_exploratory.json").read_text("utf-8")
    )
    validate("failure-relations-config", config)
    assert config["status"] == "EXPLORATORY_BEFORE_PROFILE_AGREEMENT"
    assert config["inputs"]["frozen_config"]["sha256"].startswith("de920f6c")
    assert config["inputs"]["taxonomy"]["sha256"].startswith("52dcf7fc")
    assert set(config["natural_cases"]) <= set(config["normal"]["exclude_episodes"])
    assert "/home/" not in json.dumps(config)
