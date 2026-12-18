"""Type grouping (taxonomy v1 merge order) and episode-level statistics."""

import numpy as np
from scipy.stats import binomtest

STAGE_COARSE = {
    "APPROACH": "APPROACH",
    "CLOSING": "AFTER_CLOSING",
    "LIFTING": "AFTER_CLOSING",
    "AFTER_STANDING": "AFTER_CLOSING",
    "UNDETERMINED": "UNDETERMINED",
}
MANNER_COARSE = {
    "NO_REACH": "BEFORE_CONTACT",
    "EMPTY_CLOSE": "AFTER_CONTACT",
    "SLIP_OR_DROP": "AFTER_CONTACT",
    "UNDETERMINED": "UNDETERMINED",
}
INDUCED = "INDUCED_RELEASE"

# Level 0 is the full type; each further level applies one taxonomy v1 merge step:
# 1) drop the recovery axis, 2) merge stage, 3) merge manner.
LEVELS = {
    "L0_stage_manner_recovery": lambda c: f"{c['stage']}|{c['manner']}|{c['recovery']}",
    "L1_stage_manner": lambda c: f"{c['stage']}|{c['manner']}",
    "L2_stagecoarse_manner": lambda c: f"{STAGE_COARSE[c['stage']]}|{c['manner']}",
    "L3_stagecoarse_mannercoarse": lambda c: (
        f"{STAGE_COARSE[c['stage']]}|{MANNER_COARSE[c['manner']]}"
    ),
}


def failure_state_key(codes):
    return f"{codes['bag_position']}|{codes['hand_state']}|{codes['posture']}"


def bootstrap_ci(flags, rng, resamples, level):
    """Episode bootstrap percentile CI for a proportion (flags: 0/1 per episode)."""
    flags = np.asarray(flags, dtype=float)
    if not len(flags):
        return None, None
    draws = rng.integers(0, len(flags), size=(resamples, len(flags)))
    means = flags[draws].mean(axis=1)
    tail = (1 - level) / 2
    return float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def exact_binomial_p(hits, n, p0):
    """One-sided exact binomial p-value for a departure rate above the normal LOO rate."""
    if n == 0 or p0 is None:
        return None
    return float(binomtest(hits, n, p0, alternative="greater").pvalue)


def holm(pvalues):
    """Holm-adjusted p-values; None entries are left as None."""
    indexed = [(i, p) for i, p in enumerate(pvalues) if p is not None]
    order = sorted(indexed, key=lambda item: item[1])
    adjusted = [None] * len(pvalues)
    running = 0.0
    m = len(order)
    for rank, (i, p) in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[i] = running
    return adjusted


def group_rates(
    episodes,
    flags_by_episode,
    codes_by_episode,
    parts,
    loo_rates,
    level_fn,
    min_n,
    rng,
    resamples,
    level,
):
    """Rows of (group, part) departure statistics; inference only when n >= min_n."""
    groups = {}
    for episode in episodes:
        groups.setdefault(level_fn(codes_by_episode[episode]), []).append(episode)
    rows = []
    for group in sorted(groups):
        members = groups[group]
        for part in parts:
            flags = [int(flags_by_episode[e][part]) for e in members]
            n, hits = len(flags), int(sum(flags))
            p0 = loo_rates.get(part)
            allowed = n >= min_n
            low, high = bootstrap_ci(flags, rng, resamples, level) if allowed else (None, None)
            rows.append(
                {
                    "group": group,
                    "part": part,
                    "n_episodes": n,
                    "departures": hits,
                    "rate": hits / n if n else None,
                    "normal_loo_rate": p0,
                    "rate_ratio": (hits / n) / p0 if n and p0 else None,
                    "bootstrap_ci_low": low,
                    "bootstrap_ci_high": high,
                    "binomial_p_greater": exact_binomial_p(hits, n, p0) if allowed else None,
                    "analysis": "inference" if allowed else "case_description",
                    "episodes": ",".join(str(e) for e in members),
                }
            )
    # One call is one Holm family (one table: criterion x merge level x primary/sensitivity).
    pvalues = [r["binomial_p_greater"] for r in rows]
    tests = sum(p is not None for p in pvalues)
    for row, value in zip(rows, holm(pvalues), strict=True):
        row["binomial_p_holm"] = value
        row["holm_family_tests"] = tests
    return rows
