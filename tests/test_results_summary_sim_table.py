"""SYNTHETIC_FIXTURE: the sim perturbation table text is built from config values only."""

import pytest

from g1_failure.graph import results_summary as rs

CFG = {
    "task": {"mass": 1.0, "mu": 1.0, "squeeze": 0.03},
    "jitter": {
        "mass": {"uniform": [0.7, 1.3]},
        "mu": {"uniform": [0.8, 1.2]},
        "pos_err": [{"uniform": [-0.01, 0.01]}, {"uniform": [-0.01, 0.01]}, 0.0],
    },
    "families": {
        "nominal": {},
        "heavy": {"mass": {"uniform": [1.5, 5.0]}},
        "low_friction": {"mu": {"uniform": [0.05, 0.6]}},
        "weak_squeeze": {"squeeze": {"uniform": [-0.04, 0.015]}},
        "box_pos_error": {"pos_err": [{"uniform": [-0.12, 0.12]}, {"uniform": [-0.08, 0.08]}, 0.0]},
        "one_hand_offset": {
            "left_off": [
                {"uniform": [-0.04, 0.04]},
                {"uniform": [0.0, 0.06]},
                {"uniform": [-0.08, 0.08]},
            ]
        },
        "early_release": {
            "early_release": [
                {"choice": ["lift", "hold"]},
                {"uniform": [0.2, 0.8]},
                {"choice": ["left", "right", "both"]},
            ]
        },
        "push": {
            "push_N": {"uniform": [50, 400]},
            "push_dir": {"unit_vector_2d": True},
            "push_t": {"uniform": [0.5, 2.0]},
        },
        "carry_walk": {"walk_vx": {"signed_uniform": [0.1, 0.4]}},
    },
}


@pytest.mark.parametrize(
    ("spec", "kw", "want"),
    [
        ({"uniform": [50, 400]}, {"nd": 0, "unit": " N"}, "50–400 N"),
        ({"uniform": [0.2, 0.8]}, {"scale": 100, "unit": "%", "nd": 0}, "20–80%"),
        ({"uniform": [-0.04, 0.015]}, {"scale": 100, "unit": " cm"}, "−4–1.5 cm"),
        ({"uniform": [-0.12, 0.12]}, {"scale": 100, "unit": " cm"}, "±12 cm"),
        ({"signed_uniform": [0.1, 0.4]}, {"unit": " m/s"}, "±(0.1–0.4) m/s"),
        (1.0, {"unit": " kg"}, "1 kg"),
    ],
)
def test_range_text(spec, kw, want):
    assert rs._rng(spec, **kw) == want


def test_every_family_has_kind_and_text():
    assert set(rs.SIM_FAMILY_KIND) == set(rs.FAMILY_KO) == set(CFG["families"])
    for fam in CFG["families"]:
        assert rs.sim_family_desc(fam, CFG)


def test_values_come_from_config():
    assert "50–400 N" in rs.sim_family_desc("push", CFG)
    assert "20–80%" in rs.sim_family_desc("early_release", CFG)
    assert "1.5–5 kg" in rs.sim_family_desc("heavy", CFG)
    with pytest.raises(KeyError):
        rs.sim_family_desc("unknown", {**CFG, "families": {**CFG["families"], "unknown": {}}})
