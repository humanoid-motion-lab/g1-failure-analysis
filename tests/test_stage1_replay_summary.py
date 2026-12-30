"""Holm sensitivity of the stage-1 summary section (SYNTHETIC_FIXTURE p values)."""

from g1_failure.graph import stage1_replay_summary as s1s


def test_holm_step_down():
    assert s1s.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_holm_sensitivity_pads_to_18_with_p_one():
    rows = [
        {"comparison": "a", "p": "1e-4", "mean_difference": "1.0"},
        {"comparison": "b", "p": "2e-4", "mean_difference": "0.2"},
        {"comparison": "c", "p": "nan", "mean_difference": "1.0"},
    ]
    out = s1s.holm_sensitivity(rows)
    assert set(out) == {"a", "b"}  # the untested row only pads the family
    assert abs(out["a"][0] - 18e-4) < 1e-12 and out["a"][1] == "signal warns before the fall"
    assert abs(out["b"][0] - 17 * 2e-4) < 1e-12
    assert out["b"][1] == "no warning confirmed"  # size 0.2 < 0.3
