"""Outcome arithmetic of PPO proposal section 7 (no data; SYNTHETIC_FIXTURE not needed)."""

from g1_failure.graph import reward_outcomes as ro


def test_discounted_sum_and_known_values():
    assert abs(ro.dsum(0.99, 950) - 100.0) < 0.1
    assert abs(0.995**150 - 0.472) < 0.001  # success discount at the 3 s hold (section 1-3)


def test_current_values_violate_principle_7():
    for g in ro.GAMMAS:
        p = ro.principle7(g)
        assert not p["idle_below_every_fall"] and not p["idle_below_attempt_failure"]


def test_fall_at_19s_with_events_breaks_principle_6_at_w_1e4():
    assert ro.reg_weight_cap()["fall at 19 s (both events)"] < 1e-4


def test_examples_satisfy_every_condition():
    for g, t_np, cf, ci in ro.EXAMPLES.values():
        c = ro.check_combo(g, t_np, cf, ci)
        assert c["ok"] and c["idle_value"] < c["earliest_fall_value"] < -ro.EVENTS


def test_long_t_np_with_short_gamma_is_infeasible():
    assert not ro.idle_design(0.99, 5, 1e-4)["feasible"]
    assert ro.idle_design(0.995, 2, 1e-4)["feasible"]


def test_late_success_gap_and_gamma_threshold():
    assert ro.late_success_gap(0.99, 19) < 1e-4  # 19 s success ~ attempt failure at 0.99
    g = ro.gamma_for_gap(0.05)
    assert abs(ro.late_success_gap(g, 19) - 0.05) < 1e-12 and 0.996 < g < 0.998
