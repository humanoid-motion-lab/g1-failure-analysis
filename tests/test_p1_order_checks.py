"""SYNTHETIC_FIXTURE tests of the P1 descriptive-check helpers."""

import json
from pathlib import Path

import numpy as np
import pytest
from jsonschema import ValidationError

from g1_failure.graph import p1_order_checks as po
from g1_failure.validation import validate

ROOT = Path(__file__).resolve().parents[1]


def _hand():
    # frames 100..159: short closure 105-109, gap of 2 (debounced) is not enough to join,
    # long closure 120-149, closure before the pick at 101
    closed = np.zeros(60, dtype=bool)
    closed[1] = True
    closed[5:10] = True
    closed[20:50] = True
    return closed, np.arange(100, 160)


def test_pick_closure_first_and_longest():
    closed, frame = _hand()
    first = po.pick_closure(closed, frame, 103, 140, 2, "first")
    longest = po.pick_closure(closed, frame, 103, 140, 2, "longest")
    assert first == (105, 110, 2)
    assert longest == (120, 150, 2)
    assert po.pick_closure(closed, frame, 151, 160, 2, "first") == (None, None, 0)


def test_closure_spans_and_release():
    closed, frame = _hand()
    spans = po.closure_spans(closed, frame, 2)
    assert spans == [(101, 102), (105, 110), (120, 150)]
    assert po.release_after(spans, 120) == 150
    with pytest.raises(ValueError):
        po.release_after(spans, 121)


def test_group_means_and_closest():
    row = np.array([0.5, 0.3, np.nan, 0.1, 0.2, 0.9])
    labels = ["failure_first", "failure_first", "failure_first", "regrasp_first", "normal", "x"]
    means = po.group_means(row, labels)
    assert means == pytest.approx({"failure_first": 0.4, "regrasp_first": 0.1, "normal": 0.2})
    assert po.closest(means) == "failure_first"
    assert po.closest({"failure_first": np.nan}) is None


def test_config_validates_and_attempt_index():
    cfg = json.loads(
        (ROOT / "configs/a04_p1_order_checks_exploratory.json").read_text(encoding="utf-8")
    )
    validate("p1-order-checks-config", cfg)
    assert cfg["failure_attempt_index"] == [1, 2]
    assert 36 in cfg["natural"]["separate_episodes"] and 36 not in cfg["natural"]["episodes"]
    bad = dict(cfg, failure_attempt_index=[1, 1])
    with pytest.raises(ValidationError):
        validate("p1-order-checks-config", bad)
