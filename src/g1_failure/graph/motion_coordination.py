"""A07 stage 1: coordination of measured joint VELOCITIES per publisher phase (normal 64).

Not the tracking deviation of A04. For every normal episode and each of the five phases of
episodes.jsonl phase_boundaries_s, the 29 body-joint velocities (gradient of observation.state)
are detrended and correlated (Pearson, 406 pairs); the group graph per phase is the
equal-weight mean Fisher z. On the group graph: strongest positive / negative pairs, signed
triangles (structural balance) at fixed |r| thresholds, three chance references (per-joint
phase-randomised surrogates as in A04 graph-null-checks, spectrum-preserving random rotation,
sign shuffle), a seeded split half for stable triangles and pairs, sensitivities (detrend
degree, equal window length, trimmed ends, leave one episode out) and the verdict fixed in
configs/a07_motion_coordination_stage1.json.

Pure functions at the top are tested on SYNTHETIC_FIXTURE data.
"""

import csv
import json
import math
import platform
import sys
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.graph import failure_relations as fr
from g1_failure.graph import success_graphs as sg
from g1_failure.reference import data
from g1_failure.reference import split as sp
from g1_failure.validation import validate

FISHER_CLIP = 0.999999
TYPES = ("+++", "+--", "++-", "---")  # first two balanced, last two unbalanced
TYPE_KO = {
    "+++": "셋 다 같이 움직임",
    "+--": "둘은 같이, 하나는 반대",
    "++-": "어긋남(같이·같이·반대)",
    "---": "셋 모두 서로 반대",
}
VERDICT_KO = {
    "COORDINATION_STRUCTURE_TENTATIVE": "협응 구조 있음(잠정)",
    "IMBALANCE_TENTATIVE": "불균형 쪽(잠정)",
    "NOT_DISTINGUISHED": "우연 기준과 구분 안 됨",
    "UNDETERMINED": "판단 불가",
}
SCOPES = ("full", "half1", "half2")


# ---- pure functions (tested on synthetic data) -------------------------------------------------
def joint_velocity(position, frame, fps):
    """d(position)/dt in rad/s by numpy.gradient over the frame times (whole episode)."""
    position = np.asarray(position, dtype=float)
    t = np.asarray(frame, dtype=float) / fps
    if len(t) < 2:
        return np.full_like(position, np.nan)
    return np.gradient(position, t, axis=0)


def phase_edges(boundaries_s, first_frame, last_frame, fps):
    """[(start, stop)) frame spans of the phases split by the publisher boundaries."""
    b = [int(first_frame), *(round(s * fps) for s in boundaries_s), int(last_frame) + 1]
    if any(b2 < b1 for b1, b2 in zip(b, b[1:], strict=False)):
        raise ValueError(f"phase boundaries are not increasing: {b}")
    return list(zip(b[:-1], b[1:], strict=True))


def window_mask(frame, start, stop, variant, fps, trim_s=0.0, length_s=0.0):
    """Frames of one phase window: full [start, stop), trimmed ends, or centred fixed length."""
    f = np.asarray(frame)
    if variant == "trim":
        cut = round(trim_s * fps)
        start, stop = start + cut, stop - cut
    elif variant == "equal":
        n = round(length_s * fps)
        if stop - start < n:
            return np.zeros(len(f), dtype=bool)
        start = (start + stop) // 2 - n // 2
        stop = start + n
    elif variant != "full":
        raise ValueError(f"unknown window variant {variant}")
    return (f >= start) & (f < stop)


def static_columns(v, floor):
    """Joints whose velocity standard deviation in the window is below the floor (or NaN)."""
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(np.asarray(v, dtype=float), axis=0)
    return ~(sd >= floor)


def fisher_z(r):
    return np.arctanh(np.clip(np.asarray(r, dtype=float), -FISHER_CLIP, FISHER_CLIP))


def group_graph(z_stack, min_fraction):
    """Equal-weight mean Fisher z over windows -> (r, count, valid); r is NaN where fewer than
    ceil(min_fraction * windows) windows have the edge."""
    z = np.asarray(z_stack, dtype=float)
    count = np.isfinite(z).sum(axis=0)
    need = math.ceil(min_fraction * z.shape[0] - 1e-9)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nansum(z, axis=0) / count
    valid = count >= need
    r = np.where(valid, np.tanh(mean), np.nan)
    np.fill_diagonal(r, 1.0)
    return r, count, valid


def batch_phase_surrogates(x, rng, n):
    """n per-joint phase-randomised surrogates of one window (n, frames, joints): the method of
    graph_null_checks.phase_surrogate (same draws for n = 1)."""
    x = np.asarray(x, dtype=float)
    frames, k = x.shape
    out = np.full((n, frames, k), np.nan)
    valid = np.all(np.isfinite(x), axis=0)
    if not valid.any():
        return out
    f = np.fft.rfft(x[:, valid], axis=0)
    ph = rng.uniform(0.0, 2.0 * np.pi, size=(n, *f.shape))
    ph[:, 0] = 0.0
    if frames % 2 == 0:
        ph[:, -1] = 0.0
    out[:, :, valid] = np.fft.irfft(f[None] * np.exp(1j * ph), n=frames, axis=1)
    return out


def batch_pearson(xs):
    """Pearson matrices of a stack of windows (B, frames, joints); NaN for invalid joints."""
    xs = np.asarray(xs, dtype=float)
    b, n, k = xs.shape
    out = np.full((b, k, k), np.nan)
    valid = np.all(np.isfinite(xs), axis=(0, 1))
    if valid.sum() == 0 or n < 2:
        return out
    c = xs[:, :, valid] - xs[:, :, valid].mean(axis=1, keepdims=True)
    sd = c.std(axis=1, keepdims=True)
    good = np.all(sd[:, 0, :] > 0, axis=0)
    idx = np.flatnonzero(valid)[good]
    z = c[:, :, good] / sd[:, :, good]
    r = np.clip(np.einsum("bnk,bnl->bkl", z, z) / n, -1.0, 1.0)
    for i in range(b):
        np.fill_diagonal(r[i], 1.0)
    out[:, idx[:, None], idx[None, :]] = r
    return out


def triangle_index(k):
    return np.array(list(combinations(range(k), 3)), dtype=int)


def edge_signs(r, threshold):
    r = np.asarray(r, dtype=float)
    keep = np.isfinite(r) & (np.abs(r) >= threshold)
    s = np.where(keep, np.sign(r), 0.0)
    np.fill_diagonal(s, 0.0)
    return s


def triangle_codes(signs, tri):
    """Per triangle: -1 not all three edges kept, else index into TYPES."""
    a = signs[tri[:, 0], tri[:, 1]]
    b = signs[tri[:, 1], tri[:, 2]]
    c = signs[tri[:, 0], tri[:, 2]]
    present = (a != 0) & (b != 0) & (c != 0)
    npos = (a > 0).astype(int) + (b > 0) + (c > 0)
    code = np.select([npos == 3, npos == 1, npos == 2, npos == 0], [0, 1, 2, 3], default=-1)
    return np.where(present, code, -1)


def count_types(codes):
    counts = {t: int(np.sum(codes == i)) for i, t in enumerate(TYPES)}
    total = sum(counts.values())
    balanced = counts["+++"] + counts["+--"]
    return counts | {"total": total, "balance": balanced / total if total else None}


def triangles(r, threshold, tri):
    return count_types(triangle_codes(edge_signs(r, threshold), tri))


def spectrum_rotation(r, rng):
    """Random correlation matrix with the eigenvalues of r (negative ones set to 0) and random
    orthogonal eigenvectors, rescaled to unit diagonal; rows that are all NaN stay NaN."""
    r = np.asarray(r, dtype=float)
    off = r.copy()
    np.fill_diagonal(off, np.nan)
    rows = np.isfinite(off).any(axis=1)
    out = np.full_like(r, np.nan)
    m = int(rows.sum())
    if m < 2:
        return out
    sub = np.nan_to_num(r[np.ix_(rows, rows)], nan=0.0)
    np.fill_diagonal(sub, 1.0)
    lam = np.clip(np.linalg.eigvalsh((sub + sub.T) / 2), 0.0, None)
    q, rr = np.linalg.qr(rng.standard_normal((m, m)))
    q = q * np.sign(np.diag(rr))
    c = (q * lam) @ q.T
    d = np.sqrt(np.clip(np.diag(c), 1e-12, None))
    res = np.clip(c / np.outer(d, d), -1.0, 1.0)
    np.fill_diagonal(res, 1.0)
    out[np.ix_(rows, rows)] = res
    out[~np.isfinite(r)] = np.nan
    np.fill_diagonal(out, 1.0)
    return out


def sign_shuffle(r, threshold, rng):
    """Edges with |r| >= threshold keep their places and sizes; their signs are permuted."""
    r = np.asarray(r, dtype=float)
    iu = np.triu_indices(len(r), k=1)
    vals = r[iu]
    keep = np.isfinite(vals) & (np.abs(vals) >= threshold)
    new = vals.copy()
    new[keep] = np.abs(vals[keep]) * rng.permutation(np.sign(vals[keep]))
    out = np.full_like(r, np.nan)
    out[iu] = new
    out.T[iu] = new
    np.fill_diagonal(out, 1.0)
    return out


def null_band(values, q):
    """(median, lower, upper) of the central q band over finite values; Nones if none."""
    v = np.array([x for x in values if x is not None], dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return None, None, None
    lo, hi = np.quantile(v, [(1 - q) / 2, 1 - (1 - q) / 2])
    return float(np.median(v)), float(lo), float(hi)


def stable_edges(r_full, r_h1, r_h2, thr1, thr2, threshold):
    """Signed matrix of edges kept with the same sign in both halves and the full group."""
    s1 = edge_signs(r_h1, max(threshold, thr1))
    s2 = edge_signs(r_h2, max(threshold, thr2))
    sf = edge_signs(r_full, threshold)
    return np.where((s1 != 0) & (s1 == s2) & (s2 == sf), sf, 0.0)


def stable_triangles(r_full, r_h1, r_h2, thr1, thr2, threshold, tri):
    """(triangle rows, codes) whose three edges are all stable."""
    codes = triangle_codes(stable_edges(r_full, r_h1, r_h2, thr1, thr2, threshold), tri)
    keep = codes >= 0
    return tri[keep], codes[keep]


def decide(stats, vc, min_windows, min_triangles):
    """Verdict code and the list of checks for one phase (rule of the config verdict block)."""
    full = stats["full"]
    if stats["n_windows"] < min_windows or full["total"] < min_triangles:
        return "UNDETERMINED", [("enough windows and triangles", False)]
    eff = full["balance"] - stats["rot_median"]
    checks_common = [
        ("triangles above phase-surrogate q95", full["total"] > stats["surrogate_total_q95"]),
        ("at least one stable triangle", stats["n_stable"] >= 1),
    ]
    out = {}
    for sign, code in ((1, "COORDINATION_STRUCTURE_TENTATIVE"), (-1, "IMBALANCE_TENTATIVE")):
        outside = (
            full["balance"] > stats["rot_hi"] if sign > 0 else full["balance"] < stats["rot_lo"]
        )
        halves_ok = all(
            h["total"] >= min_triangles
            and h["balance"] is not None
            and sign * (h["balance"] - h["rot_median"]) >= vc["half_effect_min"]
            for h in stats["halves"]
        )
        sens_ok = all(
            sign * (s["balance"] - s["rot_median"]) > 0
            for s in stats["tau_sensitivity"]
            if s["total"] >= min_triangles
        )
        checks = checks_common + [
            ("balance outside the rotation-null 95% band", outside),
            ("effect >= effect_min", sign * eff >= vc["effect_min"]),
            ("both halves keep the direction", halves_ok),
            ("direction kept at the other tau values", sens_ok),
        ]
        out[code] = checks
        if all(ok for _, ok in checks):
            return code, checks
    return "NOT_DISTINGUISHED", out["COORDINATION_STRUCTURE_TENTATIVE"]


# ---- data -------------------------------------------------------------------------------------
class Ctx:
    """Loaded episodes, joints, phases and settings of one run."""


def load(cfg, base, paths, inputs, gc):
    frozen = json.loads(paths["frozen_config"].read_text(encoding="utf-8"))
    ctx = Ctx()
    ctx.gc, ctx.fps = gc, frozen["fps"]
    ctx.region_order = list(frozen["parts"])
    ctx.regions = {j: part for part, joints in frozen["parts"].items() for j in joints}
    ctx.joint_ids = tuple(j for j in frozen["joints"] if j in ctx.regions)
    ctx.cols = [frozen["joints"].index(j) for j in ctx.joint_ids]
    split = sp.load_split(paths["reference_split"])
    reference = sp.require_allowed(split["reference"], split, ["reference"])
    ctx.eps = sg.cohort_episodes(reference, cfg["cohort"]["exclude_episodes"])
    meta = data.read_meta(inputs["episodes_jsonl"])
    bad = [e for e in ctx.eps if meta[e]["tasks"] != cfg["phases"]["expected_tasks"]]
    if bad:
        raise ValueError(f"episodes with other publisher tasks: {bad}")
    episodes = data.load_episodes(
        inputs["a02_parquet"], inputs["frame_channels"], meta, ctx.eps, frozen["joints"], ctx.fps
    )
    ctx.vel, ctx.frames, ctx.modes, ctx.spans = {}, {}, {}, {}
    for e in ctx.eps:
        ep = episodes[e]
        ctx.vel[e] = joint_velocity(ep.position[:, ctx.cols], ep.frame, ctx.fps)
        ctx.frames[e] = ep.frame
        ctx.modes[e] = np.asarray(ep.stream_mode)
        ctx.spans[e] = phase_edges(
            meta[e]["phase_boundaries_s"], ep.frame[0], ep.frame[-1], ctx.fps
        )
    rng = np.random.default_rng(base["normal"]["half_split_seed"])
    half = set(rng.choice(sorted(ctx.eps), size=len(ctx.eps) // 2, replace=False).tolist())
    ctx.halves = (sorted(half), sorted(set(ctx.eps) - half))
    return ctx


def windows(ctx, cfg, detrend, variant="full"):
    """{phase: {episode: z-scored detrended velocities}} and the window rows."""
    sens, floor = cfg["sensitivities"], cfg["signal"]["static_std_floor_rad_s"]
    rel = ctx.gc["relations"]
    out = {p: {} for p in cfg["phases"]["keys"]}
    rows = []
    for e in ctx.eps:
        for p, (start, stop) in zip(cfg["phases"]["keys"], ctx.spans[e], strict=True):
            m = window_mask(
                ctx.frames[e], start, stop, variant, ctx.fps, sens["trim_s"], sens["equal_length_s"]
            )
            n = int(m.sum())
            row = {
                "episode": e,
                "phase": p,
                "phase_start_frame": start,
                "phase_stop_frame": stop,
                "first_frame": int(ctx.frames[e][m][0]) if n else None,
                "last_frame": int(ctx.frames[e][m][-1]) if n else None,
                "n_frames": n,
                "seconds": round(n / ctx.fps, 3),
                "stream_modes": "|".join(
                    f"{k}:{int(np.sum(ctx.modes[e][m] == k))}"
                    for k in sorted({int(x) for x in ctx.modes[e][m]})
                ),
            }
            if n < ctx.min_frames:
                rows.append(row | {"kept": False, "static_joints": ""})
                continue
            v = ctx.vel[e][m]
            pre = rel.preprocess_window(v, detrend_degree=detrend, smoothing_sigma_frames=None)
            x = pre.values.copy()
            static = static_columns(v, floor)
            x[:, static] = np.nan
            bad = static | ~np.all(np.isfinite(x), axis=0)
            row |= {
                "kept": True,
                "static_joints": "|".join(ctx.joint_ids[i] for i in np.flatnonzero(bad)),
            }
            rows.append(row)
            out[p][e] = x
    return out, rows


def phase_graph(ctx, cfg, xs, eps):
    z = [fisher_z(ctx.gc["relations"].pearson_matrix(xs[e])) for e in eps if e in xs]
    if not z:
        k = len(ctx.joint_ids)
        return np.full((k, k), np.nan), np.zeros((k, k), int), 0
    r, count, _ = group_graph(np.stack(z), cfg["group"]["edge_min_fraction"])
    return r, count, len(z)


def rotation_null(r, n, rng, taus, tri):
    """{tau: [triangle counts]} over n spectrum-preserving rotations of r."""
    res = {t: [] for t in taus}
    for _ in range(n):
        m = spectrum_rotation(r, rng)
        for t in taus:
            res[t].append(triangles(m, t, tri))
    return res


def band(rows, q):
    return null_band([c["balance"] for c in rows], q)


# ---- surrogates ------------------------------------------------------------------------------
def surrogate_sets(ctx, cfg, xs, pi, groups):
    """Per surrogate set and scope: the group r matrices (B, k, k) built from phase surrogates
    of every window, with the observed edge-validity of each scope."""
    ps = cfg["nulls"]["phase_surrogate"]
    k = len(ctx.joint_ids)
    sums = {s: np.zeros((ps["n"], k, k)) for s in groups}
    for e in sorted(xs):
        rng = np.random.default_rng([ps["seed"], pi, e])
        done = 0
        while done < ps["n"]:
            b = min(ps["chunk"], ps["n"] - done)
            z = np.nan_to_num(fisher_z(batch_pearson(batch_phase_surrogates(xs[e], rng, b))))
            for s, (eps, _) in groups.items():
                if e in eps:
                    sums[s][done : done + b] += z
            done += b
    out = {}
    for s, (_, (count, valid)) in groups.items():
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.tanh(sums[s] / count[None])
        r[:, ~valid] = np.nan
        for i in range(len(r)):
            np.fill_diagonal(r[i], 1.0)
        out[s] = r
    return out


def max_abs_edge(r):
    iu = np.triu_indices(r.shape[-1], k=1)
    v = np.abs(r[..., iu[0], iu[1]])
    return np.nanmax(np.where(np.isfinite(v), v, -np.inf), axis=-1)


# ---- run --------------------------------------------------------------------------------------
def write_csv(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _r(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def run(config_path, output_root, command, lockfile):
    from g1_failure.graph import motion_coordination_figures as figs
    from g1_failure.graph.readable_figures import joint_ko

    if fr.git("status", "--porcelain"):
        raise RuntimeError("working tree has uncommitted changes; commit before the run")
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("motion-coordination-config", cfg)
    base = json.loads(fr.pinned(cfg["base_configs"]["real"], "real base").read_text("utf-8"))
    validate("failure-relations-config", base)
    if sorted(cfg["cohort"]["exclude_episodes"]) != sorted(base["normal"]["exclude_episodes"]):
        raise ValueError("cohort must exclude the same episodes as the base config")
    paths = {k: fr.pinned(base["inputs"][k], k) for k in cfg["base_inputs_used"]}
    inputs = sg.resolve_inputs(cfg)
    gc = fr.load_graph_core(base["graph_core"])
    ctx = load(cfg, base, paths, inputs, gc)
    ctx.min_frames = base["windows"]["min_frames"]
    detrend = base["correlation"]["detrend_degree"]
    if base["correlation"]["method"] != "pearson":
        raise ValueError("stage 1 is written for the Pearson base method")
    keys, labels = (
        cfg["phases"]["keys"],
        dict(zip(cfg["phases"]["keys"], cfg["phases"]["labels_ko"], strict=True)),
    )
    tc, vc, nc = cfg["triangles"], cfg["verdict"], cfg["nulls"]
    taus = [tc["tau_primary"], *tc["tau_sensitivity"]]
    q = vc["quantile"]
    k = len(ctx.joint_ids)
    tri = triangle_index(k)
    iu = np.triu_indices(k, k=1)

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{cfg['run_label']}-{uuid4().hex[:8]}"
    out = Path(output_root) / cfg["analysis_id"] / run_id
    (out / "figures").mkdir(parents=True)
    tests = [("cohort size", len(ctx.eps) == 64, f"{len(ctx.eps)} episodes")]

    xs, win_rows = windows(ctx, cfg, detrend)
    write_csv(out / "windows.csv", win_rows)
    length_rows = []
    for p in keys:
        rows = [r for r in win_rows if r["phase"] == p]
        secs = np.array([r["seconds"] for r in rows if r["kept"]])
        modes = {}
        for r in rows:
            for part in filter(None, r["stream_modes"].split("|")):
                m, c = part.split(":")
                modes[m] = modes.get(m, 0) + int(c)
        tot = sum(modes.values()) or 1
        length_rows.append(
            {
                "phase": p,
                "phase_ko": labels[p],
                "windows_kept": int(len(secs)),
                "windows_short": int(sum(not r["kept"] for r in rows)),
                "seconds_median": _r(np.median(secs), 2) if len(secs) else None,
                "seconds_min": _r(secs.min(), 2) if len(secs) else None,
                "seconds_max": _r(secs.max(), 2) if len(secs) else None,
                "stream_mode_share": "|".join(f"{m}:{modes[m] / tot:.3f}" for m in sorted(modes)),
                "windows_with_static_joints": int(sum(bool(r["static_joints"]) for r in rows)),
            }
        )
    write_csv(out / "phase_window_lengths.csv", length_rows)

    # surrogate method check against the A04 function (first kept window)
    from g1_failure.graph import graph_null_checks as gnc

    e0 = next(e for p in keys for e in sorted(xs[p]))
    x0 = next(xs[p][e0] for p in keys if e0 in xs[p])
    a = batch_phase_surrogates(x0, np.random.default_rng(1), 1)[0]
    b = gnc.phase_surrogate(x0, np.random.default_rng(1))
    tests.append(
        (
            "surrogate equals graph_null_checks.phase_surrogate",
            bool(np.allclose(a, b, equal_nan=True)),
            f"episode {e0}",
        )
    )

    edge_rows, top_rows, tri_rows, stable_rows, pair_rows, sens_rows, verdicts = (
        [],
        [],
        [],
        [],
        [],
        [],
        {},
    )
    graphs, stable_by_phase, null_plot = {}, {}, {}
    names = [joint_ko(j) for j in ctx.joint_ids]
    for pi, p in enumerate(keys):
        scope_eps = {"full": ctx.eps, "half1": ctx.halves[0], "half2": ctx.halves[1]}
        obs, cnt, nwin = {}, {}, {}
        for s, eps in scope_eps.items():
            obs[s], cnt[s], nwin[s] = phase_graph(ctx, cfg, xs[p], eps)
        graphs[p] = obs["full"]
        groups = {
            s: (
                set(eps),
                (cnt[s], cnt[s] >= math.ceil(cfg["group"]["edge_min_fraction"] * nwin[s] - 1e-9)),
            )
            for s, eps in scope_eps.items()
        }
        surr = surrogate_sets(ctx, cfg, xs[p], pi, groups)
        surr_level = {s: float(np.quantile(max_abs_edge(surr[s]), q)) for s in SCOPES}
        surr_counts = {t: [triangles(m, t, tri) for m in surr["full"]] for t in taus}

        # pairs
        z_eps = np.stack(
            [fisher_z(gc["relations"].pearson_matrix(xs[p][e])) for e in sorted(xs[p])]
        )
        same_sign = np.nanmean(np.sign(z_eps) == np.sign(obs["full"])[None], axis=0)
        for i, j in zip(*iu, strict=True):
            edge_rows.append(
                {
                    "phase": p,
                    "joint_a": ctx.joint_ids[i],
                    "joint_b": ctx.joint_ids[j],
                    "name_a": names[i],
                    "name_b": names[j],
                    "region_a": ctx.regions[ctx.joint_ids[i]],
                    "region_b": ctx.regions[ctx.joint_ids[j]],
                    "n_windows": int(cnt["full"][i, j]),
                    "r_group": _r(obs["full"][i, j]),
                    "r_half1": _r(obs["half1"][i, j]),
                    "r_half2": _r(obs["half2"][i, j]),
                    "episode_sign_agreement": _r(same_sign[i, j], 3),
                    "above_surrogate_level": bool(
                        abs(np.nan_to_num(obs["full"][i, j])) > surr_level["full"]
                    ),
                }
            )
        ph_edges = [r for r in edge_rows if r["phase"] == p and r["r_group"] is not None]
        for kind, sign in (("same_direction", 1), ("opposite_direction", -1)):
            cand = sorted(
                (r for r in ph_edges if sign * r["r_group"] > 0), key=lambda r: -sign * r["r_group"]
            )[: cfg["pairs"]["top_n"]]
            for rank, r in enumerate(cand, 1):
                halves_same = (
                    r["r_half1"] is not None
                    and r["r_half2"] is not None
                    and np.sign(r["r_half1"]) == np.sign(r["r_half2"]) == sign
                )
                top_rows.append(
                    {"phase": p, "phase_ko": labels[p], "kind": kind, "rank": rank}
                    | {
                        key: r[key]
                        for key in (
                            "name_a",
                            "name_b",
                            "joint_a",
                            "joint_b",
                            "r_group",
                            "r_half1",
                            "r_half2",
                            "episode_sign_agreement",
                            "above_surrogate_level",
                        )
                    }
                    | {"both_halves_same_sign": bool(halves_same)}
                )

        # triangles, nulls, stable sets
        rot = {}
        for si, s in enumerate(SCOPES):
            rot[s] = rotation_null(
                obs[s],
                nc["spectrum_rotation"]["n"],
                np.random.default_rng([nc["spectrum_rotation"]["seed"], pi, si]),
                taus,
                tri,
            )
        rng_sh = np.random.default_rng([nc["sign_shuffle"]["seed"], pi])
        stats_by_tau = {}
        for t in taus:
            sh = [
                triangles(sign_shuffle(obs["full"], t, rng_sh), t, tri)
                for _ in range(nc["sign_shuffle"]["n"])
            ]
            st_tri, st_codes = stable_triangles(
                obs["full"],
                obs["half1"],
                obs["half2"],
                surr_level["half1"],
                surr_level["half2"],
                t,
                tri,
            )
            st_edges = stable_edges(
                obs["full"], obs["half1"], obs["half2"], surr_level["half1"], surr_level["half2"], t
            )
            row_t = {}
            for s in SCOPES:
                c = triangles(obs[s], t, tri)
                med, lo, hi = band(rot[s][t], q)
                row = (
                    {"phase": p, "phase_ko": labels[p], "tau": t, "scope": s, "n_windows": nwin[s]}
                    | {f"n_{ty}": c[ty] for ty in TYPES}
                    | {
                        "total": c["total"],
                        "balance": _r(c["balance"]),
                        "rotation_median": _r(med),
                        "rotation_lo": _r(lo),
                        "rotation_hi": _r(hi),
                        "rotation_mean_total": _r(np.mean([x["total"] for x in rot[s][t]]), 1),
                    }
                )
                if s == "full":
                    smed, slo, shi = band(sh, q)
                    totals = np.array([x["total"] for x in surr_counts[t]])
                    defined = [x for x in surr_counts[t] if x["total"] >= tc["min_triangles"]]
                    pmed, plo, phi = band(defined, q)
                    row |= {
                        "sign_shuffle_median": _r(smed),
                        "sign_shuffle_lo": _r(slo),
                        "sign_shuffle_hi": _r(shi),
                        "surrogate_total_median": _r(np.median(totals), 1),
                        "surrogate_total_q95": _r(np.quantile(totals, q), 1),
                        "surrogate_balance_defined_fraction": _r(len(defined) / len(totals), 3),
                        "surrogate_balance_median": _r(pmed),
                        "surrogate_balance_lo": _r(plo),
                        "surrogate_balance_hi": _r(phi),
                        "surrogate_edge_level": _r(surr_level["full"]),
                        "n_stable_triangles": len(st_tri),
                        "n_stable_pairs": int(np.sum(st_edges[iu] != 0)),
                    }
                else:
                    row |= {"surrogate_edge_level": _r(surr_level[s])}
                tri_rows.append(row)
                row_t[s] = row | {"rot_median": med, "rot_lo": lo, "rot_hi": hi, "c": c}
            stats_by_tau[t] = (row_t, st_tri, st_codes)
            for (a_, b_, c_), code in zip(st_tri, st_codes, strict=True):
                stable_rows.append(
                    {
                        "phase": p,
                        "phase_ko": labels[p],
                        "tau": t,
                        "type": TYPES[code],
                        "type_ko": TYPE_KO[TYPES[code]],
                        "joint_a": ctx.joint_ids[a_],
                        "joint_b": ctx.joint_ids[b_],
                        "joint_c": ctx.joint_ids[c_],
                        "names": f"{names[a_]} / {names[b_]} / {names[c_]}",
                        "r_ab": _r(obs["full"][a_, b_]),
                        "r_bc": _r(obs["full"][b_, c_]),
                        "r_ac": _r(obs["full"][a_, c_]),
                    }
                )
            for i, j in zip(*iu, strict=True):
                if st_edges[i, j] != 0:
                    pair_rows.append(
                        {
                            "phase": p,
                            "tau": t,
                            "name_a": names[i],
                            "name_b": names[j],
                            "joint_a": ctx.joint_ids[i],
                            "joint_b": ctx.joint_ids[j],
                            "sign": "+" if st_edges[i, j] > 0 else "-",
                            "r_group": _r(obs["full"][i, j]),
                            "r_half1": _r(obs["half1"][i, j]),
                            "r_half2": _r(obs["half2"][i, j]),
                        }
                    )
        prim, st_tri, st_codes = stats_by_tau[tc["tau_primary"]]
        stable_by_phase[p] = (
            st_tri,
            st_codes,
            stable_edges(
                obs["full"],
                obs["half1"],
                obs["half2"],
                surr_level["half1"],
                surr_level["half2"],
                tc["tau_primary"],
            ),
        )
        f = prim["full"]
        stats = {
            "n_windows": nwin["full"],
            "full": f["c"],
            "surrogate_total_q95": f["surrogate_total_q95"],
            "rot_median": f["rot_median"],
            "rot_lo": f["rot_lo"],
            "rot_hi": f["rot_hi"],
            "halves": [
                {
                    "total": prim[s]["c"]["total"],
                    "balance": prim[s]["c"]["balance"],
                    "rot_median": prim[s]["rot_median"],
                }
                for s in ("half1", "half2")
            ],
            "n_stable": len(st_tri),
            "tau_sensitivity": [
                {
                    "total": stats_by_tau[t][0]["full"]["c"]["total"],
                    "balance": stats_by_tau[t][0]["full"]["c"]["balance"],
                    "rot_median": stats_by_tau[t][0]["full"]["rot_median"],
                }
                for t in tc["tau_sensitivity"]
            ],
        }
        code, checks = decide(stats, vc, cfg["group"]["min_windows"], tc["min_triangles"])
        verdicts[p] = {
            "verdict": code,
            "verdict_ko": VERDICT_KO[code],
            "checks": [{"check": n, "ok": bool(ok)} for n, ok in checks],
            "balance": _r(f["c"]["balance"]),
            "rotation_median": _r(f["rot_median"]),
            "effect": _r(f["c"]["balance"] - f["rot_median"])
            if f["c"]["balance"] is not None and f["rot_median"] is not None
            else None,
            "triangles": f["c"]["total"],
            "surrogate_total_q95": f["surrogate_total_q95"],
            "n_stable_triangles": len(st_tri),
        }
        null_plot[p] = {t: stats_by_tau[t][0] for t in taus}

        # leave one out (primary tau, primary rotation median)
        if cfg["sensitivities"]["leave_one_out"]:
            bals = []
            for e in sorted(xs[p]):
                r_loo, _, _ = phase_graph(ctx, cfg, xs[p], [x for x in ctx.eps if x != e])
                bals.append(triangles(r_loo, tc["tau_primary"], tri)["balance"])
            v = [b for b in bals if b is not None]
            med = f["rot_median"]
            sens_rows.append(
                {
                    "phase": p,
                    "variant": "leave_one_out",
                    "tau": tc["tau_primary"],
                    "balance_min": _r(min(v)) if v else None,
                    "balance_max": _r(max(v)) if v else None,
                    "rotation_median": _r(med),
                    "leave_outs_effect_ge_min": int(sum(b - med >= vc["effect_min"] for b in v))
                    if med is not None
                    else None,
                    "leave_outs": len(bals),
                }
            )

    # window sensitivities
    variants = [(f"detrend_{d}", d, "full") for d in cfg["sensitivities"]["detrend_degree"]]
    variants += [("equal_length", detrend, "equal"), ("trim_ends", detrend, "trim")]
    for name, d, wv in variants:
        xv, _ = windows(ctx, cfg, d, wv)
        for pi, p in enumerate(keys):
            r_v, _, n_v = phase_graph(ctx, cfg, xv[p], ctx.eps)
            rot_v = rotation_null(
                r_v,
                nc["spectrum_rotation"]["n_sensitivity"],
                np.random.default_rng([nc["spectrum_rotation"]["seed"], pi, 99]),
                taus,
                tri,
            )
            for t in taus:
                c = triangles(r_v, t, tri)
                med, lo, hi = band(rot_v[t], q)
                sens_rows.append(
                    {
                        "phase": p,
                        "variant": name,
                        "tau": t,
                        "n_windows": n_v,
                        "total": c["total"],
                        "balance": _r(c["balance"]),
                        "rotation_median": _r(med),
                        "rotation_lo": _r(lo),
                        "rotation_hi": _r(hi),
                        "effect": _r(c["balance"] - med)
                        if c["balance"] is not None and med is not None
                        else None,
                    }
                )

    write_csv(out / "group_edges.csv", edge_rows)
    write_csv(out / "top_pairs.csv", top_rows)
    write_csv(out / "triangles.csv", tri_rows)
    write_csv(out / "stable_triangles.csv", stable_rows or [{"phase": None}])
    write_csv(out / "stable_pairs.csv", pair_rows or [{"phase": None}])
    write_csv(out / "sensitivity.csv", sens_rows)
    np.savez_compressed(out / "group_r.npz", joints=np.array(ctx.joint_ids), **graphs)

    fig_ctx = {
        "joint_ids": ctx.joint_ids,
        "regions": ctx.regions,
        "region_order": ctx.region_order,
        "keys": keys,
        "labels": labels,
        "tau": tc["tau_primary"],
        "taus": taus,
        "top": cfg["figures"]["top_edges"],
        "n": len(ctx.eps),
    }
    written = []
    figs.coordination_graphs(out / "figures", fig_ctx, graphs, written)
    figs.stable_triangle_figure(out / "figures", fig_ctx, graphs, stable_by_phase, written)
    figs.balance_figure(out / "figures", fig_ctx, null_plot, verdicts, written)

    summary = {
        "note": "EXPLORATORY_BEFORE_PROFILE_AGREEMENT. 실제 관절 속도의 상관이며 "
        "추종 오차가 아님. 원인은 미확정.",
        "cohort": {
            "name": cfg["cohort"]["name"],
            "n": len(ctx.eps),
            "half1": ctx.halves[0],
            "half2": ctx.halves[1],
        },
        "phases": length_rows,
        "verdicts": verdicts,
        "comparisons": {"pairs": int(len(iu[0])), "triangles": int(len(tri)), "phases": len(keys)},
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    generated = [
        {"path": str(f), "sha256": fr.sha256(f)} for f in sorted(out.rglob("*")) if f.is_file()
    ]
    rec = {
        "schema_version": "0.1.0",
        "analysis_id": cfg["analysis_id"],
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": fr.git("rev-parse", "--verify", "HEAD"),
        "data_category": "UNKNOWN",
        "inputs": [
            {
                "source": cfg["base_configs"]["real"]["path"],
                "version": "real_base_config",
                "sha256": cfg["base_configs"]["real"]["sha256"],
            }
        ]
        + [
            {
                "source": base["inputs"][k]["path"],
                "version": k,
                "sha256": base["inputs"][k]["sha256"],
            }
            for k in cfg["base_inputs_used"]
        ]
        + [
            {"source": str(p), "version": k, "sha256": cfg["inputs"][k]["sha256"]}
            for k, p in inputs.items()
        ],
        "config": {"path": str(config_path), "sha256": fr.sha256(config_path)},
        "command": [sys.executable, "-m", "g1_failure", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": fr.sha256(lockfile)},
        },
        "results": {
            "status": "PASS" if all(ok for _, ok, _ in tests) else "FAIL",
            "summary": "EXPLORATORY (before profile agreement), joint-velocity coordination, "
            f"normal {len(ctx.eps)}: "
            + ", ".join(f"{p} {v['verdict']}" for p, v in verdicts.items()),
        },
        "generated_files": generated,
        "tests": [
            {"name": n, "status": "PASS" if ok else "FAIL", "evidence": e} for n, ok, e in tests
        ],
        "limitations": cfg["limitations"],
        "next_stage_ready": False,
    }
    validate("run", rec)
    (out / "run.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return out
