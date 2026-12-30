# ruff: noqa: E501
"""Discounted outcome sums for PPO_REWARD_DESIGN_PROPOSAL.md section 7 (principles 6 and 7).

Pure arithmetic on the draft4 starting values (no data, no RL). Conventions, written out in the
document: 50 Hz, 19 s = 950 steps, a reward at step k counts gamma^k; success at t seconds is
gamma^(50 t); the tracking reward is left out (principle 6 bounds it separately by decision O);
the shaping reward's discounted sum is gamma^T Phi_T - Phi_0 with Phi_0 = 0 (start at d_max), so
0 on a true termination and at most 0.3 gamma^950 on truncation (the value bootstrap after a
truncation is not a reward and is not counted); regularization is 3 terms in [0, 1] with
per-term weight w, so at most 3 w per step.

Usage: python -m g1_failure.graph.reward_outcomes   (prints the markdown tables)
"""

FPS = 50
T_STEPS = 950
GAMMAS = (0.99, 0.995, 0.998)
TASK_REWARD_MAX = 1.3  # success +1 + shaping maximum 0.3 (principle 6)
SUCCESS, SHAPING_MAX = 1.0, 0.3
EVENTS = 0.1  # miss_grasp -0.05 + one_hand -0.05, at most once each (draft4 decision I)
FALL, NO_ATTEMPT = 1.0, 0.2
HOLD_STEPS = 150  # earliest success: the 3 s hold (decision G)
FALL_TIMES_S = (1, 5, 10)
T_NP_S = (2, 3, 5)
REG_TERMS = 3


def dsum(g, n):
    """sum_{k<n} g^k."""
    return n if g == 1 else (1 - g**n) / (1 - g)


def reg(g, n, w):
    """Discounted regularization penalty bound over n steps (3 terms, weight w each)."""
    return REG_TERMS * w * dsum(g, n)


def outcomes(g, w=0.0):
    """Discounted-sum range [min, max] of the four outcomes at the current draft4 values."""
    late = T_STEPS - 1
    out = {
        "success": (g**late * SUCCESS - EVENTS - reg(g, T_STEPS, w), g**HOLD_STEPS * SUCCESS),
        "attempt_failure": (-EVENTS - reg(g, T_STEPS, w), SHAPING_MAX * g**T_STEPS),
    }
    for t in FALL_TIMES_S:
        n = FPS * t
        out[f"fall_{t}s"] = (-FALL * g**n - EVENTS - reg(g, n, w), -FALL * g**n)
    out["idle"] = (-NO_ATTEMPT * g**late - reg(g, T_STEPS, w), -NO_ATTEMPT * g**late)
    return out


def undiscounted_worst(w=0.0):
    """Undiscounted penalty magnitude of the worst episode of each outcome (principle 6)."""
    r = REG_TERMS * w * T_STEPS
    return {
        "success": EVENTS + r,
        "attempt_failure": EVENTS + r,
        **{f"fall_{t}s": FALL + EVENTS + REG_TERMS * w * FPS * t for t in FALL_TIMES_S},
        "idle": NO_ATTEMPT + r,
    }


def principle7(g, w=0.0):
    """Checks of the order success > attempt failure > fall > idle on the outcome ranges.
    Same-end-time comparisons for success / attempt failure / fall (discounting alone makes a late
    fall look milder than an early miss); idle must be worse than the best (least bad) fall
    and the best attempt failure, i.e. idle max < min(other outcomes' max)."""
    o = outcomes(g, w)
    fall_best = max(o[f"fall_{t}s"][1] for t in FALL_TIMES_S)
    return {
        "attempt_failure_above_fall_same_time": FALL > EVENTS,
        "idle_below_every_fall": o["idle"][1] < -FALL * g ** (FPS * max(FALL_TIMES_S)),
        "idle_below_attempt_failure": o["idle"][1] < -EVENTS,
        "idle_max": o["idle"][1],
        "best_fall": fall_best,
    }


def idle_design(g, t_np, w=0.0, t_fall_min=FALL_TIMES_S[0]):
    """Feasible (c_fall, c_idle) for 'no progress for T_np s after the start -> terminate, -c_idle'.
    Conditions: (i) c_fall > EVENTS (fall worse than an attempt failure at the same time);
    (ii) c_idle g^(50 T_np) > c_fall g^(50 t_fall_min) (the earliest fall is still less bad than
    idling); (iii) c_idle g^(50 T_np) > EVENTS (idle worse than any attempt failure);
    (iv) c_idle + 3 w 50 T_np <= 1.3 and c_fall + EVENTS + 3 w 950 <= 1.3 (principle 6,
    undiscounted). Returns the c_fall interval and the c_idle lower bound as a function."""
    n_idle, n_fall = FPS * t_np, FPS * t_fall_min
    idle_cap = TASK_REWARD_MAX - REG_TERMS * w * n_idle
    fall_cap = TASK_REWARD_MAX - EVENTS - REG_TERMS * w * T_STEPS
    # (ii) and the idle cap: c_fall < idle_cap g^(n_idle - n_fall)
    fall_hi = min(fall_cap, idle_cap * g ** (n_idle - n_fall))
    return {
        "c_fall_lo": EVENTS,
        "c_fall_hi": fall_hi,
        "feasible": fall_hi > EVENTS and EVENTS / g**n_idle < idle_cap,
        "c_idle_hi": idle_cap,
        "c_idle_lo": lambda c_fall: max(c_fall * g ** (n_fall - n_idle), EVENTS / g**n_idle),
    }


def reg_weight_cap(c_fall=FALL, idle_pen=NO_ATTEMPT, idle_steps=T_STEPS):
    """Per-term weight w that keeps every outcome's undiscounted penalty <= 1.3 (principle 6)."""
    caps = {
        "success / attempt failure (19 s, both events)": (TASK_REWARD_MAX - EVENTS)
        / (REG_TERMS * T_STEPS),
        "fall at 19 s (both events)": (TASK_REWARD_MAX - EVENTS - c_fall) / (REG_TERMS * T_STEPS),
        "idle": (TASK_REWARD_MAX - idle_pen) / (REG_TERMS * idle_steps),
    }
    return caps


def reg_weight_cap_discounted(g, c_fall=FALL, idle_pen=NO_ATTEMPT, idle_steps=T_STEPS):
    """Same with discounted sums (fall at any whole second 1..19, penalty g^(50 t))."""
    fall = min(
        (TASK_REWARD_MAX - EVENTS - c_fall * g ** (FPS * t)) / (REG_TERMS * dsum(g, FPS * t))
        for t in range(1, 20)
    )
    return {
        "success / attempt failure": (TASK_REWARD_MAX - EVENTS) / (REG_TERMS * dsum(g, T_STEPS)),
        "fall": fall,
        "idle": (TASK_REWARD_MAX - idle_pen * g ** (idle_steps - 1))
        / (REG_TERMS * dsum(g, idle_steps)),
    }


def _f(x):
    return f"{x:+.3f}" if abs(x) >= 1e-3 or x == 0 else f"{x:+.1e}"


def tables():
    names = {
        "success": "성공 (3–19 s)",
        "attempt_failure": "시도 후 실패, 넘어짐 없음 (놓침 종료 또는 시간 잘림)",
        "fall_1s": "넘어짐 1 s",
        "fall_5s": "넘어짐 5 s",
        "fall_10s": "넘어짐 10 s",
        "idle": "가만히 있기 (no_attempt, 19 s)",
    }
    out = ["#### (a) 결과 4종의 할인 합 범위 (지금 값, 정규화 벌점 제외)", ""]
    out.append(
        "| 결과 | " + " | ".join(f"γ = {g}" for g in GAMMAS) + " | 할인 없는 벌점 최대 (원칙 6) |"
    )
    out.append("|---|" + "---|" * (len(GAMMAS) + 1))
    und = undiscounted_worst()
    for k, name in names.items():
        cells = [f"{_f(outcomes(g)[k][0])} ~ {_f(outcomes(g)[k][1])}" for g in GAMMAS]
        flag = "지킴" if und[k] <= TASK_REWARD_MAX else "**위반**"
        out.append(f"| {name} | " + " | ".join(cells) + f" | {und[k]:.2f} ({flag}) |")
    out += ["", "정규화 벌점(3항, 항별 가중치 w)을 넣은 최저값:", ""]
    out.append(
        "| 결과 | w | " + " | ".join(f"γ = {g}" for g in GAMMAS) + " | 할인 없는 벌점 최대 |"
    )
    out.append("|---|---|" + "---|" * (len(GAMMAS) + 1))
    for w in (1e-4, 1e-3):
        und = undiscounted_worst(w)
        for k in ("success", "fall_10s", "idle"):
            cells = [_f(outcomes(g, w)[k][0]) for g in GAMMAS]
            flag = " **위반**" if und[k] > TASK_REWARD_MAX + 1e-12 else ""
            out.append(f"| {names[k]} | {w:g} | " + " | ".join(cells) + f" | {und[k]:.3f}{flag} |")
    out += ["", "#### 원칙 7 점검 (지금 값)", ""]
    out.append("| 점검 | " + " | ".join(f"γ = {g}" for g in GAMMAS) + " |")
    out.append("|---|" + "---|" * len(GAMMAS))
    p = {g: principle7(g) for g in GAMMAS}
    rows = [
        (
            "시도 후 실패 > 넘어짐 (같은 시각: 넘어짐 1 > 사건 0.1)",
            "attempt_failure_above_fall_same_time",
        ),
        ("가만히 있기 < 가장 늦은 넘어짐(10 s)", "idle_below_every_fall"),
        ("가만히 있기 < 시도 후 실패 최저(−0.1)", "idle_below_attempt_failure"),
    ]
    for label, key in rows:
        out.append(
            f"| {label} | "
            + " | ".join(
                ("지킴" if p[g][key] else "**위반**")
                + (f" (가만히 {_f(p[g]['idle_max'])})" if key != rows[0][1] else "")
                for g in GAMMAS
            )
            + " |"
        )
    out += [
        "",
        "#### (b) T_np별 c_fall·c_idle 가능 범위 (정규화 w = 1e-4 포함, 가장 이른 넘어짐 1 s)",
        "",
    ]
    out.append("| T_np | γ | c_fall 범위 | c_idle 하한 = max(c_fall × k, m) | c_idle 상한 |")
    out.append("|---|---|---|---|---|")
    for t_np in T_NP_S:
        for g in GAMMAS:
            d = idle_design(g, t_np, 1e-4)
            k = g ** (FPS * (min(FALL_TIMES_S) - t_np))
            m = EVENTS / g ** (FPS * t_np)
            rng = f"{EVENTS:.2f} < c_fall ≤ {d['c_fall_hi']:.3f}" if d["feasible"] else "없음"
            out.append(
                f"| {t_np} s | {g} | {rng} | k = {k:.3f}, m = {m:.3f} | {d['c_idle_hi']:.3f} |"
            )
    out += ["", "#### 예시 조합 (결정 아님)", ""]
    out.append(
        "| 조합 | γ | T_np | c_fall | c_idle | 가만히 있기 할인 값 | 가장 이른 넘어짐(1 s) 할인 값 | 시도 후 실패 최저 | c_idle 하한 | 조건 |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for name, (g, t_np, cf, ci) in EXAMPLES.items():
        c = check_combo(g, t_np, cf, ci)
        out.append(
            f"| {name} | {g} | {t_np} s | {cf} | {ci} | {c['idle_value']:+.3f} | {c['earliest_fall_value']:+.3f} | "
            f"{-EVENTS:+.3f} | {c['c_idle_lo']:.3f} | {'모두 지킴' if c['ok'] else '위반'} |"
        )
    out += ["", "#### (c) 정규화 벌점 항별 가중치 w 상한 (3항 모두 [0, 1] 정규화 가정, 원칙 6)", ""]
    out.append("| 기준 | 할인 없음 | " + " | ".join(f"할인 γ = {g}" for g in GAMMAS) + " |")
    out.append("|---|---|" + "---|" * len(GAMMAS))
    cases = {"지금 값 (넘어짐 1, no_attempt 0.2 at 19 s)": (FALL, NO_ATTEMPT, T_STEPS)}
    for name, (_g, t_np, cf, ci) in EXAMPLES.items():
        cases[f"{name} (넘어짐 {cf}, 가만히 {ci} at {t_np} s)"] = (cf, ci, FPS * t_np)
    for name, (cf, ip, st) in cases.items():
        u = min(reg_weight_cap(cf, ip, st).values())
        ds = [min(reg_weight_cap_discounted(g, cf, ip, st).values()) for g in GAMMAS]
        out.append(f"| {name} | {u:.2e} | " + " | ".join(f"{x:.2e}" for x in ds) + " |")
    out += ["", "#### (e) 늦은 성공 − 시도 후 실패 (사건 벌점이 같을 때, 원칙 1)", ""]
    out.append("| 성공 시각 | " + " | ".join(f"γ = {g}" for g in GAMMAS) + " |")
    out.append("|---|" + "---|" * len(GAMMAS))
    for t_s in (10, 15, 19):
        out.append(
            f"| {t_s} s | " + " | ".join(f"{late_success_gap(g, t_s):.4f}" for g in GAMMAS) + " |"
        )
    out += ["", "| 기준 (19 s 성공이 시도 후 실패보다 이만큼 이상 나음) | 필요한 γ |", "|---|---|"]
    for gap, label in ((0.05, "사건 벌점 하나 0.05"), (0.1, "사건 벌점 둘 0.1")):
        out.append(f"| {label} | γ ≥ {gamma_for_gap(gap):.4f} |")
    return "\n".join(out)


EXAMPLES = {
    "예시 A": (0.995, 2, 0.5, 1.0),
    "예시 B": (0.998, 3, 0.8, 1.2),
}


def late_success_gap(g, t_s):
    """Late success at t_s seconds minus an attempt failure with the same event penalties."""
    return g ** min(FPS * t_s, T_STEPS - 1)


def gamma_for_gap(gap, t_s=19):
    """Smallest gamma at which a success at t_s still beats an attempt failure by `gap`."""
    import math

    return math.exp(math.log(gap) / min(FPS * t_s, T_STEPS - 1))


def check_combo(g, t_np, c_fall, c_idle, w=1e-4):
    """Every condition of idle_design for one combination, with margins."""
    d = idle_design(g, t_np, w)
    lo = d["c_idle_lo"](c_fall)
    return {
        "ok": d["c_fall_lo"] < c_fall <= d["c_fall_hi"] + 1e-12 and lo < c_idle <= d["c_idle_hi"],
        "idle_value": -c_idle * g ** (FPS * t_np),
        "earliest_fall_value": -c_fall * g ** (FPS * min(FALL_TIMES_S)),
        "c_idle_lo": lo,
        "c_fall_hi": d["c_fall_hi"],
    }


if __name__ == "__main__":
    print(tables())
