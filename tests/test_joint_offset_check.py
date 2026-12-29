"""SYNTHETIC_FIXTURE tests for the descriptive joint offset check."""

import numpy as np

from g1_failure.graph import joint_offset_check as jo


def test_segment_masks_split_frames():
    frame = np.arange(20)
    m = jo.segment_masks(frame, 5, 15, {"failure": (6, 9)})
    assert m["pre_pick"].sum() == 5
    assert m["post_pick"].sum() == 5
    assert list(np.flatnonzero(m["failure"])) == [6, 7, 8]


def test_robust_band_width():
    v = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
    lo, hi = jo.robust_band(v, k=2.0)
    half = 2.0 * (1.4826 * 1.0 + 0.001)
    assert np.isclose(lo[0], 2.0 - half) and np.isclose(hi[0], 2.0 + half)


def test_classify_rules():
    assert (
        jo.classify({"pre_pick": -5, "failure": -4, "regrasp": -6, "post_pick": -3})
        == "SESSION_WIDE"
    )
    assert (
        jo.classify({"pre_pick": 0.5, "failure": 3, "regrasp": 1, "post_pick": -1})
        == "FAILURE_ONLY"
    )
    assert jo.classify({"pre_pick": 3, "failure": -3, "regrasp": 3, "post_pick": 3}) == "NEITHER"
    assert (
        jo.classify({"pre_pick": 3, "failure": 3, "regrasp": np.nan, "post_pick": 3}) == "NEITHER"
    )
