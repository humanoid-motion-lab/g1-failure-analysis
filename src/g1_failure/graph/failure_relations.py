"""A04 exploratory: joint-relation graphs of the Trash failure attempts (before profile agreement).

Correlation, Fisher z aggregation, region metrics, Holm and BH come from g1-graph-core at the
commit pinned in the config (imported from its checkout; the commit and a clean tree are
checked). Permutation tests are vectorised here with the same p definition as g1-graph-core
((b + 1) / (B + 1), |T_perm| >= |T_obs|). See configs/a04_failure_relations_exploratory.json.
"""

import hashlib
import importlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.application import gate
from g1_failure.application import segments as sg
from g1_failure.phase import align as al
from g1_failure.reference import data
from g1_failure.reference import split as sp
from g1_failure.validation import validate

GLOBALS = ("global_strength", "modularity", "left_arm_trunk")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expand(path):
    return Path(path).expanduser()


def git(*args, cwd=None):
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def pinned(entry, label):
    path = expand(entry["path"])
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"{label} differs from the pinned SHA-256")
    return path


def load_graph_core(spec):
    """Import g1_graph_core from its checkout after checking commit and a clean tree."""
    root = expand(spec["path"])
    head = git("rev-parse", "HEAD", cwd=root)
    if head != spec["commit"]:
        raise ValueError(f"g1-graph-core is at {head}, config pins {spec['commit']}")
    if git("status", "--porcelain", cwd=root):
        raise ValueError("g1-graph-core checkout has uncommitted changes")
    sys.path.insert(0, str(root / "src"))
    modules = {
        m: importlib.import_module(f"g1_graph_core.{m}") for m in ("relations", "metrics", "stats")
    }
    if not Path(modules["relations"].__file__).resolve().is_relative_to(root.resolve()):
        raise ValueError("g1_graph_core was imported from somewhere else")
    return modules


# ---- windows ---------------------------------------------------------------------------------
def closure_release(episode, spec):
    """(anchor, release) of the criterion-B closure of a normal episode, or None."""
    closed = al.debounce(episode.hand_closed, spec["debounce_frames"])
    chosen, _ = al.select_closure(
        al.closures(closed), episode.frame, episode.pick_start, episode.pick_end, spec["edge_rule"]
    )
    if chosen is None:
        return None
    frame = episode.frame
    release = int(frame[chosen[1]]) if chosen[1] < len(frame) else None
    return int(frame[chosen[0]]), release


def closure_mask(episode, anchor, release, start_s, end_s, fps):
    f = episode.frame
    mask = (f >= episode.pick_start) & (f < episode.pick_end)
    mask &= (f >= anchor + round(start_s * fps)) & (f < anchor + round(end_s * fps))
    if release is not None:
        mask &= f < release
    return mask


def span_mask(episode, first, last_inclusive):
    f = episode.frame
    return (f >= episode.pick_start) & (f < episode.pick_end) & (f >= first) & (f <= last_inclusive)


# ---- per-window metrics ----------------------------------------------------------------------
def window_metrics(gc, r, joint_ids, regions, region_order, arm_trunk):
    rm = gc["metrics"].region_matrix(joint_ids, r, regions, region_order)
    out = {f"cell:{c.region_a}|{c.region_b}": c.mean_abs_r for c in rm.cells}
    out["global_strength"] = gc["metrics"].global_strength(r)
    out["modularity"] = gc["metrics"].modularity(joint_ids, r, regions)
    set_a = [j for j in joint_ids if regions[j] in arm_trunk["set_a"]]
    set_b = [j for j in joint_ids if regions[j] in arm_trunk["set_b"]]
    out["left_arm_trunk"] = gc["metrics"].between_set_strength(joint_ids, r, set_a, set_b)
    return out


# ---- tests (vectorised, same p definition as g1-graph-core) ----------------------------------
def sign_flip(d, n_perm, seed):
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return float("nan"), float("nan"), len(d)
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    stats = flips @ d / len(d)
    extreme = int(np.sum(np.abs(stats) >= abs(obs) * (1 - 1e-12)))
    return obs, (extreme + 1) / (n_perm + 1), len(d)


def two_sample(a, b, n_perm, seed):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan")
    obs = float(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random((n_perm, len(pooled))), axis=1)
    perm = pooled[order]
    stats = perm[:, : len(a)].mean(axis=1) - perm[:, len(a) :].mean(axis=1)
    extreme = int(np.sum(np.abs(stats) >= abs(obs) * (1 - 1e-12)))
    return obs, (extreme + 1) / (n_perm + 1)


def bootstrap_mean(values, gc, st):
    values = [float(v) for v in values if np.isfinite(v)]
    if len(values) < 2:
        return None
    res = gc["stats"].bootstrap_ci(
        values,
        lambda xs: float(np.mean(xs)),
        n_resamples=st["bootstrap_resamples"],
        confidence_level=st["confidence_level"],
        seed=st["seed"],
    )
    return [round(res.low, 4), round(res.high, 4)]


def holm_table(rows, gc, families):
    for fam in families:
        idx = [i for i, r in enumerate(rows) if r["family"] == fam and np.isfinite(r["p"])]
        if idx:
            adj = gc["stats"].holm([rows[i]["p"] for i in idx])
            for i, q in zip(idx, adj, strict=True):
                rows[i]["p_holm"] = float(q)
    return rows


def family_of(metric):
    return "region_cells" if metric.startswith("cell:") else "global"


# ---- main ------------------------------------------------------------------------------------
class Context:
    """Everything one variant needs: episodes, segments, settings."""


def correlate(gc, values, method, detrend, episode_id, window_id):
    return gc["relations"].window_correlation(
        values,
        episode_id=episode_id,
        window_id=window_id,
        method=method,
        detrend_degree=detrend,
        smoothing_sigma_frames=None,
    )


def build_windows(ctx, variant):
    """{group: {episode: (values, n_frames)}} for one variant."""
    w = ctx.config["windows"]
    start_s, end_s = w["closure_s"]
    shift = variant.get("shift_s", 0.0)
    start_s, end_s = start_s + shift, end_s + shift
    if variant.get("truncate_s"):
        end_s = start_s + variant["truncate_s"]
    signal = variant.get("signal", "tracking_deviation")
    groups = {"failure_first": {}, "regrasp_first": {}, "normal": {}, "natural": {}}

    def values(ep, mask):
        if signal == "position":
            return ep.position[mask][:, ctx.cols]
        return (ep.target - ep.position)[mask][:, ctx.cols]

    criterion = variant.get("criterion", "B")
    for e, segs in ctx.segments.items():
        ep = ctx.failures[e]
        first = next((s for s in segs if s.kind == "failure_attempt"), None)
        regrasp = next((s for s in segs if s.kind == "regrasp"), None)
        if criterion == "A":
            if first is not None:
                groups["failure_first"][e] = values(
                    ep, span_mask(ep, first.first_frame, first.last_frame)
                )
            continue
        if first is not None and first.has_closure:
            m = closure_mask(ep, first.anchor_frame, first.release_frame, start_s, end_s, ctx.fps)
            groups["failure_first"][e] = values(ep, m)
        if regrasp is not None:
            m = closure_mask(
                ep, regrasp.anchor_frame, regrasp.release_frame, start_s, end_s, ctx.fps
            )
            groups["regrasp_first"][e] = values(ep, m)
    for name, pool in (("normal", ctx.normal_eps), ("natural", ctx.natural_eps)):
        for e in pool:
            ep = ctx.normals[e]
            if criterion == "A":
                end = min(ep.pick_start + round(w["pick_max_s"] * ctx.fps), ep.pick_end)
                groups[name][e] = values(ep, span_mask(ep, ep.pick_start, end - 1))
                continue
            cr = ctx.closures.get(e)
            if cr is None:
                continue
            groups[name][e] = values(ep, closure_mask(ep, cr[0], cr[1], start_s, end_s, ctx.fps))
    return groups


def compute_variant(ctx, variant):
    gc, cfg = ctx.gc, ctx.config
    method = variant.get("method", cfg["correlation"]["method"])
    detrend = variant.get("detrend", cfg["correlation"]["detrend_degree"])
    groups = build_windows(ctx, variant)
    min_frames = cfg["windows"]["min_frames"]
    out = {}
    for group, by_ep in groups.items():
        windows = {}
        for e, vals in by_ep.items():
            windows[e] = correlate(gc, vals, method, detrend, str(e), group)
        kept = [wc for wc in windows.values() if wc.n_frames >= min_frames]
        agg = (
            gc["relations"].aggregate_fisher_z(
                list(windows.values()),
                joint_ids=ctx.joint_ids,
                weighting="equal",
                min_window_frames=min_frames,
            )
            if windows
            else None
        )
        metrics = {
            int(wc.episode_id): window_metrics(
                gc,
                wc.r,
                ctx.joint_ids,
                ctx.regions,
                ctx.region_order,
                cfg["metrics"]["left_arm_trunk"],
            )
            for wc in kept
        }
        out[group] = {
            "aggregate": agg,
            "metrics": metrics,
            "r": {int(wc.episode_id): wc.r for wc in kept},
            "frames": {int(wc.episode_id): wc.n_frames for wc in windows.values()},
            "excluded_short": sorted(
                int(wc.episode_id) for wc in windows.values() if wc.n_frames < min_frames
            ),
        }
    return out


def metric_names(result):
    for group in result.values():
        for m in group["metrics"].values():
            return list(m)
    return []


def paired_rows(result, a, b, st, gc, normal_override=None):
    names = metric_names(result)
    ma, mb = result[a]["metrics"], result[b]["metrics"]
    common = sorted(set(ma) & set(mb))
    rows = []
    for k, name in enumerate(names):
        d = [ma[e][name] - mb[e][name] for e in common]
        obs, p, n = sign_flip(d, st["permutations"], st["seed"] + k)
        rows.append(
            {
                "contrast": f"{a} - {b} (paired)",
                "metric": name,
                "family": family_of(name),
                "n_episodes": n,
                "mean_a": float(np.nanmean([ma[e][name] for e in common])) if common else None,
                "mean_b": float(np.nanmean([mb[e][name] for e in common])) if common else None,
                "difference": obs,
                "ci95": bootstrap_mean(d, gc, st),
                "p": p,
            }
        )
    return holm_table(rows, gc, ("region_cells", "global")), common


def unpaired_rows(result, a, b, st, gc, b_metrics=None):
    names = metric_names(result)
    ma = result[a]["metrics"]
    mb = b_metrics if b_metrics is not None else result[b]["metrics"]
    rows = []
    for k, name in enumerate(names):
        xa = [m[name] for m in ma.values()]
        xb = [m[name] for m in mb.values()]
        obs, p = two_sample(xa, xb, st["permutations"], st["seed"] + 100 + k)
        rows.append(
            {
                "contrast": f"{a} - {b}",
                "metric": name,
                "family": family_of(name),
                "n_a": len(xa),
                "n_b": len(xb),
                "mean_a": float(np.nanmean(xa)) if xa else None,
                "mean_b": float(np.nanmean(xb)) if xb else None,
                "difference": obs,
                "p": p,
            }
        )
    return holm_table(rows, gc, ("region_cells", "global"))


def pair_level(ctx, result):
    """Post-hoc: 406 joint pairs, paired Fisher z difference failure_first - regrasp_first."""
    gc, st = ctx.gc, ctx.config["statistics"]
    ra, rb = result["failure_first"]["r"], result["regrasp_first"]["r"]
    common = sorted(set(ra) & set(rb))
    iu = np.triu_indices(len(ctx.joint_ids), k=1)
    z = gc["relations"].fisher_z
    D = np.stack([z(ra[e])[iu] - z(rb[e])[iu] for e in common])  # (episodes, pairs)
    rng = np.random.default_rng(st["seed"] + 999)
    flips = rng.choice([-1.0, 1.0], size=(st["permutations"], len(common)))
    rows = []
    finite = np.isfinite(D).all(axis=0)
    Df = np.where(np.isfinite(D), D, 0.0)
    obs = Df.mean(axis=0)
    stats = flips @ Df / len(common)
    extreme = np.sum(np.abs(stats) >= np.abs(obs) * (1 - 1e-12), axis=0)
    p = (extreme + 1) / (st["permutations"] + 1)
    p = np.where(finite, p, np.nan)
    q = np.full_like(p, np.nan)
    q[finite] = gc["stats"].benjamini_hochberg(p[finite])
    ga = gc["relations"].inverse_fisher_z(
        np.nanmean(np.stack([z(ra[e])[iu] for e in common]), axis=0)
    )
    gb = gc["relations"].inverse_fisher_z(
        np.nanmean(np.stack([z(rb[e])[iu] for e in common]), axis=0)
    )
    for k, (i, j) in enumerate(zip(*iu, strict=True)):
        rows.append(
            {
                "joint_a": ctx.joint_ids[i],
                "joint_b": ctx.joint_ids[j],
                "region_a": ctx.regions[ctx.joint_ids[i]],
                "region_b": ctx.regions[ctx.joint_ids[j]],
                "r_failure_first": float(ga[k]),
                "r_regrasp_first": float(gb[k]),
                "mean_dz": float(obs[k]),
                "p": float(p[k]),
                "q_bh": float(q[k]),
            }
        )
    rows.sort(key=lambda r: (np.nan_to_num(r["p"], nan=2.0), -abs(r["mean_dz"])))
    for rank, r in enumerate(rows, start=1):
        r["rank_post_hoc"] = rank
    return rows, len(common)


def loo_rows(result, a, b, st):
    names = metric_names(result)
    ma, mb = result[a]["metrics"], result[b]["metrics"]
    common = sorted(set(ma) & set(mb))
    out = []
    for k, name in enumerate(names):
        diffs, ps = [], []
        for drop in common:
            d = [ma[e][name] - mb[e][name] for e in common if e != drop]
            obs, p, _ = sign_flip(d, st["permutations"], st["seed"] + k)
            diffs.append(obs)
            ps.append(p)
        full = np.nanmean([ma[e][name] - mb[e][name] for e in common])
        out.append(
            {
                "metric": name,
                "difference_full": float(full),
                "difference_min": float(np.nanmin(diffs)),
                "difference_max": float(np.nanmax(diffs)),
                "sign_changes": int(sum(np.sign(x) != np.sign(full) for x in diffs)),
                "p_max": float(np.nanmax(ps)),
                "p_min": float(np.nanmin(ps)),
            }
        )
    return out


def write_csv(path, rows):
    import csv

    columns = []
    for r in rows:
        for k in r:
            if k not in columns:
                columns.append(k)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or ["empty"])
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()}
            )


def prepare(config, paths, gc):
    """Context of the Trash run: episodes, segments, closures; and the anchor cross-check."""
    frozen = json.loads(paths["frozen_config"].read_text(encoding="utf-8"))
    fa = json.loads(paths["failure_application_config"].read_text(encoding="utf-8"))

    ctx = Context()
    ctx.gc, ctx.config, ctx.fps = gc, config, frozen["fps"]
    region_order = list(frozen["parts"])
    ctx.region_order = region_order
    ctx.regions = {j: part for part, joints in frozen["parts"].items() for j in joints}
    ctx.joint_ids = tuple(j for j in frozen["joints"] if j in ctx.regions)
    ctx.cols = [frozen["joints"].index(j) for j in ctx.joint_ids]

    rows, failure_eps, _ = gate.load_judgements(
        paths["judgements"],
        paths["taxonomy"],
        config["inputs"]["taxonomy"]["sha256"],
        fa["failure_range"],
        fa["require_all_episodes"],
    )
    split = sp.load_split(paths["reference_split"])
    reference = sp.require_allowed(split["reference"], split, ["reference"])
    excluded = set(config["normal"]["exclude_episodes"])
    ctx.normal_eps = [e for e in reference if e not in excluded]
    ctx.natural_eps = [e for e in config["natural_cases"] if e in reference]
    inputs = {k: expand(v["path"]) for k, v in frozen["inputs"].items()}
    meta = data.read_meta(inputs["episodes_jsonl"])
    hand = fa["channel_exclusions"]["hand_command_elements"]
    ctx.failures = data.load_episodes(
        inputs["a02_parquet"],
        inputs["frame_channels"],
        meta,
        failure_eps,
        frozen["joints"],
        ctx.fps,
        (),
        hand,
    )
    ctx.normals = data.load_episodes(
        inputs["a02_parquet"],
        inputs["frame_channels"],
        meta,
        sorted(set(ctx.normal_eps) | set(ctx.natural_eps)),
        frozen["joints"],
        ctx.fps,
        (),
        hand,
    )
    spec_b = frozen["criteria"][fa["roles"]["closure"]]
    debounce = fa.get("debounce_frames", spec_b.get("debounce_frames", 5))
    ctx.segments = {
        e: sg.segment_episode(
            ctx.failures[e], [r for r in rows if r["episode_index"] == e], debounce
        )[0]
        for e in failure_eps
    }
    ctx.closures = {e: closure_release(ctx.normals[e], spec_b) for e in ctx.normals}

    # cross-check: the closure anchors equal those of the failure-apply v2 run
    import csv

    with paths["failure_application_segments"].open(encoding="utf-8") as handle:
        prior = {
            (int(r["episode"]), r["segment"]): r["anchor_frame"]
            for r in csv.DictReader(handle)
            if r["criterion"] == "B"
        }
    mine = {
        (e, s.segment_id): float(s.anchor_frame)
        for e, segs in ctx.segments.items()
        for s in segs
        if s.has_closure
    }
    anchors_match = all(float(prior[k]) == v for k, v in mine.items() if k in prior) and set(
        prior
    ) <= set(mine)

    return ctx, anchors_match, mine, excluded


def run(config_path, output_root, command, lockfile):
    if git("status", "--porcelain"):
        raise RuntimeError("working tree has uncommitted changes; commit before the run")
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("failure-relations-config", config)
    paths = {k: pinned(v, k) for k, v in config["inputs"].items()}
    gc = load_graph_core(config["graph_core"])
    ctx, anchors_match, mine, excluded = prepare(config, paths, gc)
    st = config["statistics"]

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{config['run_label']}-{uuid4().hex[:8]}"
    out = Path(output_root) / config["analysis_id"] / run_id
    out.mkdir(parents=True)

    primary = compute_variant(ctx, {})
    p1, paired_eps = paired_rows(primary, "failure_first", "regrasp_first", st, gc)
    p2 = unpaired_rows(primary, "failure_first", "normal", st, gc)
    p3 = unpaired_rows(primary, "regrasp_first", "normal", st, gc)
    write_csv(out / "primary_failure_vs_regrasp_paired.csv", p1)
    write_csv(out / "secondary_vs_normal.csv", p2 + p3)
    pairs, n_pairs_eps = pair_level(ctx, primary)
    write_csv(out / "exploratory_joint_pairs_post_hoc.csv", pairs)
    write_csv(
        out / "loo_failure_vs_regrasp.csv", loo_rows(primary, "failure_first", "regrasp_first", st)
    )

    # sensitivities
    sens_rows = []
    variants = [("truncate_2s", {"truncate_s": config["windows"]["truncate_s"]})]
    variants += [
        (f"detrend_{d}", {"detrend": d}) for d in config["correlation"]["detrend_sensitivity"]
    ]
    variants += [("spearman", {"method": config["correlation"]["method_sensitivity"]})]
    variants += [(f"shift_{s:+.1f}s", {"shift_s": s}) for s in config["windows"]["shift_s"]]
    variants += [("position_graph", {"signal": "position"})]
    for name, variant in variants:
        res = compute_variant(ctx, variant)
        rows_a, _ = paired_rows(res, "failure_first", "regrasp_first", st, gc)
        rows_b = unpaired_rows(res, "failure_first", "normal", st, gc)
        for r in rows_a + rows_b:
            if r["family"] == "global":
                sens_rows.append({"variant": name} | r)
    crit_a = compute_variant(ctx, {"criterion": "A"})
    for r in unpaired_rows(crit_a, "failure_first", "normal", st, gc):
        if r["family"] == "global":
            sens_rows.append({"variant": "criterion_A_window"} | r)
    # normal reference change (secondary contrast only)
    with_natural = dict(primary["normal"]["metrics"]) | primary["natural"]["metrics"]
    for r in unpaired_rows(primary, "failure_first", "normal", st, gc, with_natural):
        if r["family"] == "global":
            sens_rows.append({"variant": "normal_with_natural_candidates"} | r)
    rng = np.random.default_rng(config["normal"]["half_split_seed"])
    eps = sorted(primary["normal"]["metrics"])
    half = set(rng.choice(eps, size=len(eps) // 2, replace=False).tolist())
    for label, keep in (("normal_half_1", half), ("normal_half_2", set(eps) - half)):
        sub = {e: m for e, m in primary["normal"]["metrics"].items() if e in keep}
        for r in unpaired_rows(primary, "failure_first", "normal", st, gc, sub):
            if r["family"] == "global":
                sens_rows.append({"variant": label} | r)
    write_csv(out / "sensitivity_global_metrics.csv", sens_rows)

    # window length vs strength (length control check)
    from scipy.stats import spearmanr

    length_rows = []
    for group in ("failure_first", "regrasp_first", "normal"):
        g = primary[group]
        es = sorted(g["metrics"])
        if len(es) >= 3:
            rho, p = spearmanr(
                [g["frames"][e] for e in es], [g["metrics"][e]["global_strength"] for e in es]
            )
            length_rows.append(
                {
                    "group": group,
                    "n": len(es),
                    "spearman_rho": float(rho),
                    "p": float(p),
                    "frames_min": min(g["frames"][e] for e in es),
                    "frames_max": max(g["frames"][e] for e in es),
                }
            )
    write_csv(out / "length_check.csv", length_rows)

    # natural failure candidates: case description (percentile in the normal distribution)
    case_rows = []
    for e, m in sorted(primary["natural"]["metrics"].items()):
        row = {"case": f"natural-{config['natural_cases'].index(e) + 1}"}
        for name in GLOBALS:
            ref = np.array([x[name] for x in primary["normal"]["metrics"].values()])
            row[name] = m[name]
            row[f"{name}_normal_percentile"] = float(np.mean(ref <= m[name]) * 100)
        case_rows.append(row)
    write_csv(out / "natural_candidates_cases.csv", case_rows)

    # group graphs (Fisher z means) and figures
    groups_out = {}
    for group in ("normal", "failure_first", "regrasp_first"):
        agg = primary[group]["aggregate"]
        np.savetxt(
            out / f"group_r_{group}.csv",
            agg.r,
            delimiter=",",
            header=",".join(ctx.joint_ids),
            comments="",
        )
        groups_out[group] = agg.r
    from g1_failure.graph import failure_relation_figures as fig

    fig.draw_all(out, ctx, primary, groups_out, p1, config["figures"]["visual_density"])

    summary = {
        "status": config["status"],
        "episodes": {g: len(primary[g]["metrics"]) for g in primary},
        "excluded_short_windows": {g: primary[g]["excluded_short"] for g in primary},
        "paired_episodes": len(paired_eps),
        "primary_global": [r for r in p1 if r["family"] == "global"],
        "primary_holm_below_alpha": [r["metric"] for r in p1 if r.get("p_holm", 1) < st["alpha"]],
        "secondary_holm_below_alpha": [
            f"{r['contrast']}: {r['metric']}" for r in p2 + p3 if r.get("p_holm", 1) < st["alpha"]
        ],
        "pair_level_q_below_0_05": sum(1 for r in pairs if r["q_bh"] < 0.05),
        "comparisons": {
            "primary": len(p1),
            "secondary": len(p2) + len(p3),
            "joint_pairs_post_hoc": len(pairs),
            "sensitivity_rows": len(sens_rows),
        },
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )

    tests = [
        (
            "closure anchors equal those of failure-apply v2",
            anchors_match,
            f"{len(mine)} segments with closure",
        ),
        (
            "normal reference excludes the natural failure candidates",
            not (set(primary["normal"]["metrics"]) & excluded),
            f"{len(primary['normal']['metrics'])} normal",
        ),
        (
            "29 body joints, 5 regions",
            len(ctx.joint_ids) == 29 and len(ctx.region_order) == 5,
            f"{len(ctx.joint_ids)}",
        ),
        (
            "paired episodes for the primary contrast >= 5",
            len(paired_eps) >= 5,
            f"{len(paired_eps)}",
        ),
    ]
    generated = [
        {"path": str(f), "sha256": sha256(f)} for f in sorted(out.iterdir()) if f.is_file()
    ]
    rec = {
        "schema_version": "0.1.0",
        "analysis_id": config["analysis_id"],
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": git("rev-parse", "--verify", "HEAD"),
        "data_category": "REAL_G1_FAILURE",
        "inputs": [
            {"source": v["path"], "version": k, "sha256": v["sha256"]}
            for k, v in config["inputs"].items()
        ],
        "config": {"path": str(config_path), "sha256": sha256(config_path)},
        "command": [sys.executable, "-m", "g1_failure", *command],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {"path": str(lockfile), "sha256": sha256(lockfile)},
        },
        "results": {
            "status": "PASS" if all(ok for _, ok, _ in tests) else "FAIL",
            "summary": f"EXPLORATORY (before profile agreement), g1-graph-core"
            f" {config['graph_core']['commit']}: {len(paired_eps)} paired episodes,"
            f" {len(summary['primary_holm_below_alpha'])} primary metrics below Holm alpha",
        },
        "generated_files": generated,
        "tests": [
            {"name": n, "status": "PASS" if ok else "FAIL", "evidence": e} for n, ok, e in tests
        ],
        "limitations": config["limitations"],
        "next_stage_ready": False,
    }
    validate("run", rec)
    (out / "run.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return out
