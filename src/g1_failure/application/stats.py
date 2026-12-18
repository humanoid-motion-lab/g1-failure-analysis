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
        # INDUCED_RELEASE (crosstab only; never in robot-side tables) keeps its own name
        f"{STAGE_COARSE[c['stage']]}|{MANNER_COARSE.get(c['manner'], c['manner'])}"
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


def holm_columns(rows, key):
    """Holm over the non-None `key` p-values of one table (one family); adds the test count."""
    pvalues = [r[key] for r in rows]
    tests = sum(p is not None for p in pvalues)
    for row, value in zip(rows, holm(pvalues), strict=True):
        row[f"{key}_holm"] = value
        row["holm_family_tests"] = tests
    return rows


def composition(episodes, source_by_episode):
    """'dataset:n;dataset:n' for a set of episodes (sorted by dataset name)."""
    counts = {}
    for e in episodes:
        counts[source_by_episode[e]] = counts.get(source_by_episode[e], 0) + 1
    return ";".join(f"{k}:{v}" for k, v in sorted(counts.items())) or "no_episodes"


def session_crosstab(episodes, codes_by_episode, level_fn, source_by_episode, rules):
    """Type x source_dataset counts with the 'indistinguishable from session' flags.

    A type is flagged when it occurs in one session only, when it makes up at least
    `type_share_of_session_min` of one session's episodes, or when at least
    `session_share_of_type_min` of its episodes come from one session.
    """
    sessions = sorted({source_by_episode[e] for e in episodes})
    session_size = {s: sum(source_by_episode[e] == s for e in episodes) for s in sessions}
    groups = {}
    for e in episodes:
        groups.setdefault(level_fn(codes_by_episode[e]), []).append(e)
    rows = []
    for group in sorted(groups):
        members = groups[group]
        counts = {s: sum(source_by_episode[e] == s for e in members) for s in sessions}
        present = [s for s in sessions if counts[s]]
        type_share = max(counts[s] / session_size[s] for s in present)
        session_share = max(counts[s] for s in present) / len(members)
        reasons = []
        if len(present) == 1:
            reasons.append("single_session")
        if type_share >= rules["type_share_of_session_min"]:
            reasons.append("type_share_of_session")
        if session_share >= rules["session_share_of_type_min"]:
            reasons.append("session_share_of_type")
        rows.append(
            {
                "group": group,
                "n_episodes": len(members),
                **{f"n_{s}": counts[s] for s in sessions},
                "sessions_present": len(present),
                "max_type_share_of_session": round(type_share, 4),
                "max_session_share_of_type": round(session_share, 4),
                "session_indistinguishable": bool(reasons),
                "session_indistinguishable_reasons": ",".join(reasons),
            }
        )
    return rows


def dispersion(hits, sizes):
    """Between-group dispersion of departure rates: sum_g n_g (p_g - p)^2 (rows = draws)."""
    hits = np.asarray(hits, dtype=float)
    sizes = np.asarray(sizes, dtype=float)
    pooled = hits.sum(axis=-1, keepdims=True) / sizes.sum()
    return (sizes * (hits / sizes - pooled) ** 2).sum(axis=-1)


def _permuted_labels(labels, strata, rng, resamples):
    labels = np.asarray(labels)
    draws = np.tile(labels, (resamples, 1))
    if strata is None:
        return rng.permuted(draws, axis=1)
    strata = np.asarray(strata)
    for stratum in np.unique(strata):
        cols = np.flatnonzero(strata == stratum)
        draws[:, cols] = rng.permuted(draws[:, cols], axis=1)
    return draws


def type_comparison(
    episodes,
    flags_by_episode,
    codes_by_episode,
    parts,
    level_fn,
    min_n,
    source_by_episode,
    indistinguishable,
    rng,
    resamples,
    stratified,
    min_groups=2,
):
    """Between-type departure-rate comparison by episode-level label permutation.

    Only types with n >= min_n enter; with fewer than `min_groups` such types the row is a
    case description. `stratified` permutes labels within source_dataset only (sensitivity).
    """
    groups = {}
    for e in episodes:
        groups.setdefault(level_fn(codes_by_episode[e]), []).append(e)
    kept = sorted(g for g, m in groups.items() if len(m) >= min_n)
    members = [e for g in kept for e in groups[g]]
    labels = np.array([kept.index(level_fn(codes_by_episode[e])) for e in members], dtype=int)
    strata = [source_by_episode[e] for e in members] if stratified else None
    allowed = len(kept) >= min_groups
    draws = _permuted_labels(labels, strata, rng, resamples) if allowed else None
    sizes = np.array([len(groups[g]) for g in kept])
    rows = []
    for part in parts:
        flags = np.array([int(flags_by_episode[e][part]) for e in members])
        hits = np.array([flags[labels == i].sum() for i in range(len(kept))])
        observed = float(dispersion(hits, sizes)) if allowed else None
        p = None
        if allowed:
            onehot = draws[:, :, None] == np.arange(len(kept))[None, None, :]
            perm_hits = (onehot * flags[None, :, None]).sum(axis=1)
            null = dispersion(perm_hits, sizes)
            p = float((1 + np.sum(null >= observed - 1e-12)) / (1 + resamples))
        rows.append(
            {
                "part": part,
                "groups": ";".join(kept),
                "n_groups": len(kept),
                "n_episodes": len(members),
                "group_rates": ";".join(
                    f"{g}:{int(hits[i])}/{int(sizes[i])}" for i, g in enumerate(kept)
                ),
                "groups_below_min_n": ";".join(
                    f"{g}:{len(m)}" for g, m in sorted(groups.items()) if g not in kept
                ),
                "statistic_dispersion": observed,
                "permutation": "session_stratified" if stratified else "unstratified",
                "permutation_p": p,
                "analysis": "inference" if allowed else "case_description",
                "session_indistinguishable_groups": ";".join(
                    g for g in kept if indistinguishable.get(g)
                ),
                # composition of every episode in the table (also those below min_n)
                "source_dataset": composition(episodes, source_by_episode),
                "episodes": ",".join(str(e) for e in members),
            }
        )
    return holm_columns(rows, "permutation_p")


def first_vs_regrasp(pairs, parts, min_n, source_by_episode, rng, resamples):
    """Within-episode first attempt vs first regrasp (same criterion), paired sign-flip test.

    pairs: {episode: (first_flags, regrasp_flags)}; two-sided on the summed difference.
    """
    episodes = sorted(pairs)
    allowed = len(episodes) >= min_n
    signs = rng.choice([-1, 1], size=(resamples, len(episodes))) if allowed else None
    rows = []
    for part in parts:
        first = np.array([int(pairs[e][0][part]) for e in episodes])
        regrasp = np.array([int(pairs[e][1][part]) for e in episodes])
        diff = first - regrasp
        p = None
        if allowed:
            observed = abs(diff.sum())
            null = np.abs((signs * diff[None, :]).sum(axis=1))
            p = float((1 + np.sum(null >= observed)) / (1 + resamples))
        rows.append(
            {
                "part": part,
                "n_episodes": len(episodes),
                "first_departures": int(first.sum()),
                "regrasp_departures": int(regrasp.sum()),
                "first_only": int((diff == 1).sum()),
                "regrasp_only": int((diff == -1).sum()),
                "sign_flip_p": p,
                "analysis": "inference" if allowed else "case_description",
                "source_dataset": composition(episodes, source_by_episode),
                "episodes": ",".join(str(e) for e in episodes),
            }
        )
    return holm_columns(rows, "sign_flip_p")
