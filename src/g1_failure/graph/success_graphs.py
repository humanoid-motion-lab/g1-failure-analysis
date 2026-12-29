"""Success (normal grasp) joint-relation graphs with exactly the A04 failure-side methods.

For team member 2 (S04): only the normal reference windows of Trash are used, no failure
judgements. Signal, windows, detrend, correlation, Fisher z aggregation and graph-feature
definitions come unchanged from the pinned A04 configs; only the normal cohort (64 agreed;
63 and 69 as sensitivities) and the primary window (B closure window or A pick-start window)
are chosen in
configs/success_graphs.json. Output follows docs/A04_GRAPH_METHODOLOGY.md section 11-1:
window list, per-window 406-pair r and Fisher z, group graph in the common contract format,
graph features, run.json.
"""

import csv
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.graph import failure_relations as fr
from g1_failure.graph import graph_feature_analysis as gfa
from g1_failure.graph import graph_features as gf
from g1_failure.reference import data
from g1_failure.reference import split as sp
from g1_failure.validation import validate

INPUT_FILES = {
    "a02_parquet": "standardized_joint_series.parquet",
    "frame_channels": "frame_channels.parquet",
    "episodes_jsonl": "episodes.jsonl",
}
PHASE = {"B": "pick_closure_window_minus1_plus3s", "A": "pick_start_window_max12s"}
ANCHOR = {
    "B": "hand-command closure rise edge (debounced, longest closure), [-1, +3) s, inside the "
    "pick phase, before the release",
    "A": "publisher pick start (walk_end), up to pick_max_s, inside the pick phase",
}


def resolve_inputs(cfg, data_dir=None):
    """{name: Path} with SHA-256 checked; data_dir replaces the folder of every input."""
    out = {}
    for name, pin in cfg["inputs"].items():
        path = Path(data_dir) / INPUT_FILES[name] if data_dir else fr.expand(pin["path"])
        if not path.is_file():
            raise FileNotFoundError(f"input {name} not found: {path}")
        got = fr.sha256(path)
        if got != pin["sha256"]:
            raise ValueError(f"input {name} SHA-256 {got} differs from the config {pin['sha256']}")
        out[name] = path
    return out


def cohort_episodes(reference, exclude):
    return [int(e) for e in reference if int(e) not in set(exclude)]


def window_bounds(ep, mask):
    """First and last frame, frame count and stream modes (sorted unique) of a window mask."""
    f = ep.frame[mask]
    modes = sorted({int(m) for m in np.asarray(ep.stream_mode)[mask]})
    if len(f) == 0:
        return None, None, 0, modes
    return int(f[0]), int(f[-1]), int(mask.sum()), modes


def pick_columns(ep, first_frame, fps):
    """Pick-phase boundaries of the episode (episodes.jsonl phase_boundaries_s, as the
    analysis uses them; pick_end is exclusive) and the window start relative to them."""
    span = ep.pick_end - ep.pick_start
    if first_frame is None:
        since, rel = None, None
    else:
        since = round((first_frame - ep.pick_start) / fps, 4)
        rel = round((first_frame - ep.pick_start) / span, 4) if span > 0 else None
    return {
        "pick_start_frame": int(ep.pick_start),
        "pick_end_frame": int(ep.pick_end),
        "start_since_pick_s": since,
        "pick_rel_start": rel,
    }


def window_masks(ctx, criterion):
    """{episode: mask} of the normal windows, as failure_relations.build_windows does."""
    w = ctx.config["windows"]
    start_s, end_s = w["closure_s"]
    out = {}
    for e in ctx.normal_eps:
        ep = ctx.normals[e]
        if criterion == "A":
            end = min(ep.pick_start + round(w["pick_max_s"] * ctx.fps), ep.pick_end)
            out[e] = fr.span_mask(ep, ep.pick_start, end - 1)
            continue
        cr = ctx.closures.get(e)
        if cr is None:
            continue
        out[e] = fr.closure_mask(ep, cr[0], cr[1], start_s, end_s, ctx.fps)
    return out


def edge_rows(window_id, joint_ids, r):
    z = gf.fisher_z(r)
    rows = []
    for i, j in zip(*np.triu_indices(len(joint_ids), k=1), strict=True):
        rows.append(
            {
                "window_id": window_id,
                "joint_a": joint_ids[i],
                "joint_b": joint_ids[j],
                "r": float(r[i, j]) if np.isfinite(r[i, j]) else None,
                "fisher_z": float(z[i, j]) if np.isfinite(z[i, j]) else None,
            }
        )
    return rows


def prepare(base, paths, inputs, exclude, gc):
    frozen = json.loads(paths["frozen_config"].read_text(encoding="utf-8"))
    fa = json.loads(paths["failure_application_config"].read_text(encoding="utf-8"))
    ctx = fr.Context()
    ctx.gc, ctx.config, ctx.fps = gc, base, frozen["fps"]
    ctx.region_order = list(frozen["parts"])
    ctx.regions = {j: part for part, joints in frozen["parts"].items() for j in joints}
    ctx.joint_ids = tuple(j for j in frozen["joints"] if j in ctx.regions)
    ctx.cols = [frozen["joints"].index(j) for j in ctx.joint_ids]
    split = sp.load_split(paths["reference_split"])
    reference = sp.require_allowed(split["reference"], split, ["reference"])
    ctx.normal_eps = cohort_episodes(reference, exclude)
    ctx.natural_eps, ctx.failures, ctx.segments = [], {}, {}
    meta = data.read_meta(inputs["episodes_jsonl"])
    ctx.normals = data.load_episodes(
        inputs["a02_parquet"],
        inputs["frame_channels"],
        meta,
        ctx.normal_eps,
        frozen["joints"],
        ctx.fps,
        (),
        fa["channel_exclusions"]["hand_command_elements"],
    )
    spec_b = frozen["criteria"][fa["roles"]["closure"]]
    ctx.closures = {e: fr.closure_release(ctx.normals[e], spec_b) for e in ctx.normals}
    return ctx


def run(config_path, output_root, command, lockfile, data_dir=None):
    if fr.git("status", "--porcelain"):
        raise RuntimeError("working tree has uncommitted changes; commit before the run")
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("success-graphs-config", cfg)
    bc = cfg["base_configs"]
    base = json.loads(fr.pinned(bc["real"], "real base config").read_text(encoding="utf-8"))
    validate("failure-relations-config", base)
    gfc = json.loads(fr.pinned(bc["graph_features"], "graph features").read_text("utf-8"))
    if gfc["base_configs"]["real"]["sha256"] != bc["real"]["sha256"]:
        raise ValueError("graph-features config pins a different real base config")
    cohort, criterion = cfg["normal_cohort"], cfg["primary_window"]
    exclude = cfg["cohorts"][cohort]
    if cohort == "64" and sorted(exclude) != sorted(base["normal"]["exclude_episodes"]):
        raise ValueError("cohort 64 must exclude the same episodes as the failure-side analysis")
    if cohort == "63" and sorted(exclude) != sorted([*base["normal"]["exclude_episodes"], 32]):
        raise ValueError("cohort 63 must exclude the cohort-64 episodes and episode 32")
    paths = {k: fr.pinned(base["inputs"][k], k) for k in cfg["base_inputs_used"]}
    inputs = resolve_inputs(cfg, data_dir)
    gc = fr.load_graph_core(base["graph_core"])
    ctx = prepare(base, paths, inputs, exclude, gc)
    cc = base["correlation"]
    method, detrend = cc["method"], cc["detrend_degree"]
    min_frames = base["windows"]["min_frames"]

    executed_at = datetime.now(UTC)
    run_id = (
        f"{executed_at:%Y%m%dT%H%M%SZ}-{cfg['run_label']}-n{cohort}-{criterion}-{uuid4().hex[:8]}"
    )
    out = Path(output_root) / cfg["analysis_id"] / run_id
    (out / "gexf").mkdir(parents=True)

    # windows (same values as failure_relations.build_windows; checked below)
    built = fr.build_windows(ctx, {"criterion": criterion})["normal"]
    masks = window_masks(ctx, criterion)
    tests = []
    same = sorted(built) == sorted(masks) and all(
        np.array_equal(
            built[e], (ctx.normals[e].target - ctx.normals[e].position)[masks[e]][:, ctx.cols]
        )
        for e in built
    )
    tests.append(("windows equal failure_relations.build_windows", same, f"{len(built)} windows"))
    win_rows, edges, windows = [], [], []
    for e in sorted(built):
        ep = ctx.normals[e]
        first, last, n, modes = window_bounds(ep, masks[e])
        wc = fr.correlate(gc, built[e], method, detrend, str(e), "normal")
        wid = f"normal-{e:03d}-{criterion}"
        kept = wc.n_frames >= min_frames
        win_rows.append(
            {
                "window_id": wid,
                "episode": e,
                "anchor": ANCHOR[criterion],
                "phase": "pick",
                "first_frame": first,
                "last_frame": last,
                "n_frames": n,
                "stream_modes": "|".join(map(str, modes)),
                "kept": kept,
                "invalid_joints": "|".join(ctx.joint_ids[k] for k in wc.invalid_joints),
                **pick_columns(ep, first, ctx.fps),
            }
        )
        windows.append(wc)
        if kept:
            edges += edge_rows(wid, ctx.joint_ids, wc.r)
    kept = [w for w in windows if w.n_frames >= min_frames]
    agg = gc["relations"].aggregate_fisher_z(
        windows, joint_ids=ctx.joint_ids, weighting="equal", min_window_frames=min_frames
    )
    labels = [ctx.regions[j] for j in ctx.joint_ids]
    zs = {int(w.episode_id): gf.fisher_z(w.r) for w in kept}
    feat_rows = []
    for w in kept:
        e = int(w.episode_id)
        with np.errstate(all="ignore"):
            tz = np.nanmean(np.stack([z for k, z in zs.items() if k != e]), axis=0)
        feat_rows.append(
            {"window_id": f"normal-{e:03d}-{criterion}", "episode": e}
            | gf.window_features(w.r, ctx.joint_ids, labels, tz)
        )

    fr.write_csv(out / "windows.csv", win_rows)
    fr.write_csv(out / "window_edges.csv", edges)
    fr.write_csv(out / "window_features.csv", feat_rows)
    gid = f"success_normal{cohort}_{criterion}"
    np.savetxt(
        out / f"group_r_{gid}.csv",
        agg.r,
        delimiter=",",
        header=",".join(ctx.joint_ids),
        comments="",
    )
    comm, gfeat = gfa.group_graph_gexf(
        out / "gexf" / f"{gid}.gexf",
        f"{gid}: |r| graph (EXPLORATORY, before profile agreement)",
        ctx,
        agg.r,
        gfc["gexf"]["edge_min_abs_r"],
        gfc["gexf"]["layout_radius"],
    )
    fr.write_csv(out / "group_graph_features.csv", [{"group": gid} | gfeat])
    fr.write_csv(
        out / "group_communities.csv",
        [
            {"joint": j, "region": ctx.regions[j], "module": int(m)}
            for j, m in zip(ctx.joint_ids, comm, strict=True)
        ],
    )
    meta = gfa.CONTRACT_META["real"]["real_normal"]
    gfa.contract_export(
        out / "gephi" / gid, ctx, gid, agg.r, None, len(kept), meta, PHASE[criterion]
    )
    iu = np.triu_indices(len(ctx.joint_ids), k=1)
    mean_abs = float(np.nanmean(np.abs(agg.r[iu])))
    n_edges = sum(1 for r in edges if r["window_id"] == edges[0]["window_id"]) if edges else 0
    tests.append(("406 pairs per window", n_edges == len(iu[0]), f"{n_edges}"))
    tests.append(("29 nodes", len(ctx.joint_ids) == 29, f"{len(ctx.joint_ids)}"))
    summary = {
        "status": cfg["status"],
        "normal_cohort": cohort,
        "primary_window": criterion,
        "n_windows": len(windows),
        "n_windows_kept": len(kept),
        "excluded_short": sorted(int(w.episode_id) for w in windows if w.n_frames < min_frames),
        "n_nodes": len(ctx.joint_ids),
        "n_pairs": int(len(iu[0])),
        "group_graph_mean_abs_r": mean_abs,
        "group_graph_features": gfeat,
        "window_features_mean": {
            k: float(np.nanmean([r[k] for r in feat_rows])) for k in gf.GLOBAL_FEATURES
        },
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
            {"source": v["path"], "version": f"{k}_config", "sha256": v["sha256"]}
            for k, v in bc.items()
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
            "summary": f"EXPLORATORY (before profile agreement), success graphs: normal "
            f"{cohort}, window {criterion}, {len(kept)} windows kept, group mean |r| "
            f"{mean_abs:.4f}",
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


def compare_group_graph(new_csv, old_csv, atol=1e-12):
    """Largest absolute difference between two saved group_r CSV files (same joint order)."""
    with open(new_csv, encoding="utf-8") as a, open(old_csv, encoding="utf-8") as b:
        ha, hb = next(csv.reader(a)), next(csv.reader(b))
    if ha != hb:
        raise ValueError("joint order differs")
    x = np.loadtxt(new_csv, delimiter=",", skiprows=1)
    y = np.loadtxt(old_csv, delimiter=",", skiprows=1)
    return float(np.nanmax(np.abs(x - y))), bool(np.allclose(x, y, atol=atol, equal_nan=True))
