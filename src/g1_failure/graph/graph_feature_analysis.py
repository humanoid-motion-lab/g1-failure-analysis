"""A04 exploratory: graph-theoretic features of the joint-relation graphs (real or simulated).

One config, two runs: --dataset real (Trash, REAL_G1_FAILURE) and --dataset sim (box-squeeze,
SIM_FAILURE); the two are never pooled. Data, windows, correlation and statistics come from the
pinned base configs; feature definitions in graph_features. See
configs/a04_graph_features_exploratory.json.
"""

import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.graph import failure_relations as fr
from g1_failure.graph import graph_features as gf
from g1_failure.graph import sim_failure_relations as sfr
from g1_failure.validation import validate

BASE_SCHEMA = {"real": "failure-relations-config", "sim": "sim-failure-relations-config"}
DATA_CATEGORY = {"real": "REAL_G1_FAILURE", "sim": "SIM_FAILURE"}


def family_of(name):
    return name.split(":")[0] if ":" in name else "global"


def nanmean_z(rs):
    z = np.stack([gf.fisher_z(r) for r in rs])
    with np.errstate(all="ignore"):
        return np.nanmean(z, axis=0)


# ---- per-window features ---------------------------------------------------------------------
def real_features(ctx, variant, density=None, template_eps=None):
    """{group: {episode: features}}; template = normal reference Fisher z mean (own episode
    left out for normal windows); template_eps restricts the template episodes."""
    res = fr.compute_variant(ctx, variant)
    labels = [ctx.regions[j] for j in ctx.joint_ids]
    normal = res["normal"]["r"]
    pool = sorted(normal if template_eps is None else set(normal) & set(template_eps))
    full = nanmean_z([normal[e] for e in pool])
    out = {}
    for group in ("failure_first", "regrasp_first", "normal"):
        out[group] = {}
        for e, r in res[group]["r"].items():
            tz = full
            if group == "normal" and e in pool:
                tz = nanmean_z([normal[k] for k in pool if k != e])
            out[group][e] = gf.window_features(r, ctx.joint_ids, labels, tz, density)
    return out, res


def sim_features(ctx, variant, density=None, template_ids=None):
    """{run_id: features}; template = Fisher z mean of template_ids (default nominal SUCCESS;
    own run left out)."""
    res = sfr.compute_variant(ctx, variant)
    labels = [ctx.regions[j] for j in ctx.joint_ids]
    if template_ids is None:
        template_ids = [
            r.run_id
            for r in ctx.runs
            if r.label == ctx.success and r.family == ctx.config["sim"]["reference_family"]
        ]
    pool = [i for i in template_ids if i in res["r"]]
    full = nanmean_z([res["r"][i] for i in pool])
    out = {}
    for run_id, r in res["r"].items():
        tz = nanmean_z([res["r"][k] for k in pool if k != run_id]) if run_id in pool else full
        out[run_id] = gf.window_features(r, ctx.joint_ids, labels, tz, density)
    return out, res


# ---- tests -----------------------------------------------------------------------------------
def adjust(rows, gc):
    """Holm and BH within each family (global; each node feature over the joints)."""
    for fam in sorted({r["family"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["family"] == fam and np.isfinite(r["p"])]
        if not idx:
            continue
        ps = [rows[i]["p"] for i in idx]
        for i, h, q in zip(
            idx, gc["stats"].holm(ps), gc["stats"].benjamini_hochberg(ps), strict=True
        ):
            rows[i]["p_holm"], rows[i]["q_bh"] = float(h), float(q)
    return rows


def paired_table(fa, rg, names, st, gc, seed_offset=0):
    common = sorted(set(fa) & set(rg))
    d = np.array([[fa[e][n] - rg[e][n] for n in names] for e in common])
    rng = np.random.default_rng(st["seed"] + seed_offset)
    flips = rng.choice([-1.0, 1.0], size=(st["permutations"], len(common)))
    obs = np.nanmean(d, axis=0)
    dz = np.where(np.isfinite(d), d, 0.0)
    stats = flips @ dz / len(common)
    p = (np.sum(np.abs(stats) >= np.abs(obs) * (1 - 1e-12), axis=0) + 1) / (st["permutations"] + 1)
    rows = []
    for k, n in enumerate(names):
        rows.append(
            {
                "contrast": "failure_first - regrasp_first (paired)",
                "feature": n,
                "family": family_of(n),
                "n_units": len(common),
                "mean_a": float(np.nanmean([fa[e][n] for e in common])),
                "mean_b": float(np.nanmean([rg[e][n] for e in common])),
                "difference": float(obs[k]),
                "t": float(gf.paired_t(d[:, [k]])[0]),
                "p": float(p[k]),
            }
        )
    return adjust(rows, gc), common


def stratified_table(ctx, feats, names, families, st, gc, seed_offset=0):
    runs = [r for r in ctx.runs if r.run_id in feats and r.family in families]
    is_fail = np.array([r.label != ctx.success for r in runs])
    strata = np.array([r.family for r in runs])
    x = np.array([[feats[r.run_id][n] for n in names] for r in runs])
    obs, p = sfr.stratified_permutation(
        x, is_fail, strata, st["permutations"], st["seed"] + seed_offset
    )
    t = gf.stratified_t(x, is_fail, strata)
    rows = []
    for k, n in enumerate(names):
        rows.append(
            {
                "contrast": "failure - success (within family)",
                "feature": n,
                "family": family_of(n),
                "n_failure": int(is_fail.sum()),
                "n_success": int((~is_fail).sum()),
                "mean_failure": float(np.nanmean(x[is_fail, k])),
                "mean_success": float(np.nanmean(x[~is_fail, k])),
                "difference": float(obs[k]),
                "t": float(t[k]),
                "p": float(p[k]),
            }
        )
    return adjust(rows, gc)


def two_sample_rows(a, b, label, names, st, gc):
    rows = []
    for k, n in enumerate(names):
        xa = [m[n] for m in a.values()]
        xb = [m[n] for m in b.values()]
        obs, p = fr.two_sample(xa, xb, st["permutations"], st["seed"] + 100 + k)
        rows.append(
            {
                "contrast": label,
                "feature": n,
                "family": family_of(n),
                "n_a": len(xa),
                "n_b": len(xb),
                "mean_a": float(np.nanmean(xa)),
                "mean_b": float(np.nanmean(xb)),
                "difference": obs,
                "p": p,
            }
        )
    return adjust(rows, gc)


# ---- GEXF ------------------------------------------------------------------------------------
REGION_RGB = {
    "left_leg": (31, 119, 180),
    "right_leg": (23, 190, 207),
    "waist": (127, 127, 127),
    "left_arm": (214, 39, 40),
    "right_arm": (255, 127, 14),
}


def write_gexf(path, title, joint_ids, regions, order, node_attrs, edges, radius, edge_attrs):
    """GEXF 1.3 (Gephi): nodes with attributes and fixed circular coordinates grouped by
    region; edges with weight (non-negative) and attributes."""
    from xml.sax.saxutils import escape, quoteattr

    ordered = [j for reg in order for j in joint_ids if regions[j] == reg]
    angle = {j: 2 * np.pi * k / len(ordered) for k, j in enumerate(ordered)}
    node_keys = list(next(iter(node_attrs.values())).keys()) if node_attrs else []

    def typ(v):
        return "string" if isinstance(v, str) else "integer" if isinstance(v, int) else "double"

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<gexf xmlns="http://gexf.net/1.3" xmlns:viz="http://gexf.net/1.3/viz" version="1.3">',
        f"  <meta><creator>g1_failure A04</creator><description>{escape(title)}</description>"
        "</meta>",
        '  <graph defaultedgetype="undirected" mode="static">',
        '    <attributes class="node">',
        '      <attribute id="region" title="region" type="string"/>',
    ]
    sample = next(iter(node_attrs.values())) if node_attrs else {}
    for k in node_keys:
        lines.append(f'      <attribute id="{k}" title="{k}" type="{typ(sample[k])}"/>')
    lines.append("    </attributes>")
    lines.append('    <attributes class="edge">')
    for k, t in edge_attrs:
        lines.append(f'      <attribute id="{k}" title="{k}" type="{t}"/>')
    lines.append("    </attributes>")
    lines.append("    <nodes>")
    for j in joint_ids:
        x, y = radius * np.cos(angle[j]), radius * np.sin(angle[j])
        rgb = REGION_RGB.get(regions[j], (100, 100, 100))
        label = j.replace("_joint", "")
        lines.append(f"      <node id={quoteattr(j)} label={quoteattr(label)}>")
        lines.append("        <attvalues>")
        lines.append(f'          <attvalue for="region" value={quoteattr(regions[j])}/>')
        for k in node_keys:
            v = node_attrs[j][k]
            lines.append(f'          <attvalue for="{k}" value={quoteattr(str(v))}/>')
        lines.append("        </attvalues>")
        lines.append(f'        <viz:position x="{x:.2f}" y="{y:.2f}" z="0"/>')
        lines.append(f'        <viz:color r="{rgb[0]}" g="{rgb[1]}" b="{rgb[2]}"/>')
        lines.append('        <viz:size value="10"/>')
        lines.append("      </node>")
    lines.append("    </nodes>")
    lines.append("    <edges>")
    for k, (a, b, w, attrs, rgb) in enumerate(edges):
        lines.append(
            f'      <edge id="{k}" source={quoteattr(a)} target={quoteattr(b)} weight="{w:.6f}">'
        )
        lines.append("        <attvalues>")
        for key, _ in edge_attrs:
            lines.append(f'          <attvalue for="{key}" value={quoteattr(str(attrs[key]))}/>')
        lines.append("        </attvalues>")
        lines.append(f'        <viz:color r="{rgb[0]}" g="{rgb[1]}" b="{rgb[2]}"/>')
        lines.append("      </edge>")
    lines += ["    </edges>", "  </graph>", "</gexf>", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def group_graph_gexf(path, title, ctx, r, min_abs, radius):
    w = gf.weights(r)
    labels = [ctx.regions[j] for j in ctx.joint_ids]
    dist, bc = gf.paths(w)
    comm = gf.communities(w)
    attrs = {}
    part, cl = gf.participation(w, labels), gf.clustering(w)
    for k, j in enumerate(ctx.joint_ids):
        attrs[j] = {
            "strength": float(w[k].sum()),
            "betweenness": float(bc[k]),
            "participation": float(part[k]),
            "clustering": float(cl[k]),
            "module": int(comm[k]),
        }
    edges = []
    for i, j in zip(*np.triu_indices(len(ctx.joint_ids), k=1), strict=True):
        if abs(r[i, j]) < min_abs or not np.isfinite(r[i, j]):
            continue
        rgb = (178, 24, 43) if r[i, j] > 0 else (33, 102, 172)
        edges.append(
            (
                ctx.joint_ids[i],
                ctx.joint_ids[j],
                float(abs(r[i, j])),
                {"r": float(r[i, j]), "sign": "positive" if r[i, j] > 0 else "negative"},
                rgb,
            )
        )
    write_gexf(
        path,
        title,
        ctx.joint_ids,
        ctx.regions,
        ctx.region_order,
        attrs,
        edges,
        radius,
        [("r", "double"), ("sign", "string")],
    )
    return comm, {
        "mean_clustering": float(cl.mean()),
        "global_efficiency": gf.efficiency(dist),
        "detected_modularity": gf.modularity_q(w, comm),
        "n_modules": int(comm.max() + 1),
        "ari_vs_regions": gf.adjusted_rand(comm, labels),
    }


def contrast_gexf(path, title, ctx, t, mean_dz, component_of, node_rows, radius):
    attrs = {}
    by = {(r["feature"]): r for r in node_rows}
    for j in ctx.joint_ids:
        attrs[j] = {}
        for f in gf.NODE_FEATURES:
            row = by.get(f"{f}:{j}", {})
            attrs[j][f"{f}_difference"] = float(row.get("difference", np.nan))
            attrs[j][f"{f}_p_holm"] = float(row.get("p_holm", np.nan))
    edges = []
    for k, (i, j) in enumerate(zip(*np.triu_indices(len(ctx.joint_ids), k=1), strict=True)):
        if not np.isfinite(t[k]):
            continue
        rgb = (178, 24, 43) if t[k] > 0 else (33, 102, 172)
        edges.append(
            (
                ctx.joint_ids[i],
                ctx.joint_ids[j],
                float(abs(t[k])),
                {
                    "t": float(t[k]),
                    "mean_dz": float(mean_dz[k]),
                    "nbs_component": int(component_of.get((int(i), int(j)), -1)),
                },
                rgb,
            )
        )
    write_gexf(
        path,
        title,
        ctx.joint_ids,
        ctx.regions,
        ctx.region_order,
        attrs,
        edges,
        radius,
        [("t", "double"), ("mean_dz", "double"), ("nbs_component", "integer")],
    )


# ---- contract export (docs/JOINT_GRAPH_CONTRACT.md) ------------------------------------------
def _m(kind, outcome, category, provenance):
    return {
        "graph_kind": kind,
        "outcome": outcome,
        "data_category": category,
        "provenance": provenance,
    }


CONTRACT_META = {
    "real": {
        "phase": "pick_closure_window_minus1_plus3s",
        "real_normal": _m("NORMAL", "UNKNOWN", "UNKNOWN", "robot_measured"),
        "real_failure_first": _m("FAILURE", "FAILURE", "REAL_G1_FAILURE", "robot_measured"),
        "real_regrasp_first": _m("FAILURE", "UNKNOWN", "REAL_G1_FAILURE", "robot_measured"),
        "difference_meta": _m("DIFFERENCE", "UNKNOWN", "REAL_G1_FAILURE", "robot_measured"),
    },
    "sim": {
        "phase": "squeeze_window_minus1_plus3s",
        "sim_success": _m("NORMAL", "SUCCESS", "SIM_SUCCESS", "simulated"),
        "sim_failure": _m("FAILURE", "FAILURE", "SIM_FAILURE", "simulated"),
        "difference_meta": _m("DIFFERENCE", "UNKNOWN", "SIM_FAILURE", "simulated"),
    },
}


def contract_export(directory, ctx, graph_id, r, delta, n_units, meta, phase):
    """Group graph (r) or difference graph through graph.export: Weight is |r| or |delta|, signs
    kept in signed_corr / signed_delta. delta is the primary-contrast mean Fisher z difference
    (paired failure_first - regrasp_first; or within-family failure - success).
    profile_sha256 is null: the common profile is not approved yet."""
    from g1_failure.graph import export

    directory.mkdir(parents=True)
    nodes = [
        {
            "Id": j,
            "Label": j.replace("_joint", ""),
            "body_region": ctx.regions[j],
            "mean_abs_error": None,
            "valid_episodes": int(n_units),
        }
        for j in ctx.joint_ids
    ]
    edges = []
    for i, j in zip(*np.triu_indices(len(ctx.joint_ids), k=1), strict=True):
        value = r[i, j] if delta is None else delta[i, j]
        if not np.isfinite(value):
            continue
        edges.append(
            {
                "Source": ctx.joint_ids[i],
                "Target": ctx.joint_ids[j],
                "Type": "Undirected",
                "Weight": float(abs(value)),
                "signed_corr": float(np.clip(value, -1, 1)) if delta is None else None,
                "lag_ms": None,
                "n_episodes": int(n_units),
                "graph_kind": meta["graph_kind"],
                "action_id": "pick",
                "phase": phase,
                "signed_delta": float(value) if delta is not None else None,
            }
        )
    record = {
        "schema_version": "0.1.0",
        "graph_id": graph_id,
        "action_id": "pick",
        "phase": phase,
        "directed": False,
        "profile_sha256": None,
        "window_id": None,
        "nodes": nodes,
        "edges": edges,
    } | meta
    export.export_graph(record, directory)
    (directory / "graph.json").write_text(json.dumps(record, indent=1) + "\n", "utf-8")


# ---- extended sensitivities (NBS and node features) -------------------------------------------
def nbs_brief(res):
    comps = res["components"]
    return {
        "threshold": res["threshold"],
        "supra_edges": int(sum(c["size"] for c in comps)),
        "largest_component": comps[0]["size"] if comps else 0,
        "p_fwer_largest": comps[0]["p_fwer"] if comps else float("nan"),
    }


def node_sensitivity(name, rows, selected, alpha):
    nodes = [r for r in rows if r["family"] != "global"]
    summary = {
        "variant": name,
        "n_node_features": len(nodes),
        "n_holm_below_alpha": sum(1 for r in nodes if r.get("p_holm", 1) < alpha),
        "n_bh_below_alpha": sum(1 for r in nodes if r.get("q_bh", 1) < alpha),
    }
    picked = [
        {"variant": name, "feature": r["feature"], "t": r["t"], "p_holm": r.get("p_holm")}
        for r in nodes
        if r["feature"] in selected
    ]
    return summary, picked


def real_pair_d(res, common):
    eps = [e for e in common if e in res["failure_first"]["r"] and e in res["regrasp_first"]["r"]]
    iu = np.triu_indices(res["failure_first"]["r"][eps[0]].shape[0], k=1)
    d = np.stack(
        [
            gf.fisher_z(res["failure_first"]["r"][e])[iu]
            - gf.fisher_z(res["regrasp_first"]["r"][e])[iu]
            for e in eps
        ]
    )
    return np.where(np.isfinite(d), d, 0.0)


def sim_pair_z(res, runs):
    n = res["r"][runs[0].run_id].shape[0]
    iu = np.triu_indices(n, k=1)
    z = np.stack([gf.fisher_z(res["r"][r.run_id])[iu] for r in runs])
    return np.where(np.isfinite(z), z, 0.0)


# ---- run -------------------------------------------------------------------------------------
def summarise_loo(units, diff_fn, names, st):
    out = []
    for n in names:
        full = diff_fn(units, n)
        diffs = [diff_fn([u for u in units if u != drop], n) for drop in units]
        out.append(
            {
                "feature": n,
                "difference_full": full[0],
                "difference_min": float(np.nanmin([d[0] for d in diffs])),
                "difference_max": float(np.nanmax([d[0] for d in diffs])),
                "sign_changes": int(sum(np.sign(d[0]) != np.sign(full[0]) for d in diffs)),
                "p_full": full[1],
                "p_max": float(np.nanmax([d[1] for d in diffs])),
            }
        )
    return out


def run(config_path, dataset, output_root, command, lockfile):
    if fr.git("status", "--porcelain"):
        raise RuntimeError("working tree has uncommitted changes; commit before the run")
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("graph-features-config", config)
    base_pin = config["base_configs"][dataset]
    base = json.loads(fr.pinned(base_pin, f"{dataset} base config").read_text(encoding="utf-8"))
    validate(BASE_SCHEMA[dataset], base)
    paths = {k: fr.pinned(v, k) for k, v in base["inputs"].items()}
    gc = fr.load_graph_core(base["graph_core"])
    st = base["statistics"]
    feat_cfg, nbs_cfg = config["features"], config["nbs"]
    global_names = list(gf.GLOBAL_FEATURES)

    if dataset == "real":
        ctx, anchors_match, _, _ = fr.prepare(base, paths, gc)
    else:
        ctx, errors, _, eligible, _, _ = sfr.prepare(base, paths, gc)
    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{config['run_label']}-{dataset}-{uuid4().hex[:8]}"
    out = Path(output_root) / config["analysis_id"] / run_id
    (out / "gexf").mkdir(parents=True)
    n_nodes = len(ctx.joint_ids)
    extended = config.get("extended_sensitivity", False)
    nbs_sens, node_sens, node_sel = [], [], []
    iu = np.triu_indices(n_nodes, k=1)
    sens, tests = [], []

    if dataset == "real":
        feats, res = real_features(ctx, {})
        names = list(next(iter(feats["failure_first"].values())))
        primary, common = paired_table(
            feats["failure_first"], feats["regrasp_first"], names, st, gc
        )
        selected = {
            r["feature"]
            for r in primary
            if r["family"] != "global" and r.get("p_holm", 1) < st["alpha"]
        }
        secondary = []
        for g in ("failure_first", "regrasp_first"):
            secondary += two_sample_rows(
                feats[g], feats["normal"], f"{g} - normal", global_names, st, gc
            )

        def primary_global(f):
            rows, _ = paired_table(
                f["failure_first"], f["regrasp_first"], global_names, st, gc, seed_offset=7
            )
            return rows

        variants = [(f"binary_{int(d * 100)}pct", {}, d) for d in feat_cfg["binary_densities"]]
        w, c = base["windows"], base["correlation"]
        variants += [("truncate_2s", {"truncate_s": w["truncate_s"]}, None)]
        variants += [(f"detrend_{d}", {"detrend": d}, None) for d in c["detrend_sensitivity"]]
        variants += [(f"shift_{s:+.1f}s", {"shift_s": s}, None) for s in w["shift_s"]]
        for name, variant, density in variants:
            f, rv = real_features(ctx, variant, density)
            sens += [{"variant": name} | r for r in primary_global(f)]
            if extended:
                rows, _ = paired_table(f["failure_first"], f["regrasp_first"], names, st, gc)
                summ, picked = node_sensitivity(name, rows, selected, st["alpha"])
                node_sens.append(summ)
                node_sel += picked
                if density is None:
                    res_v = gf.nbs_paired(
                        real_pair_d(rv, common),
                        n_nodes,
                        nbs_cfg["threshold"],
                        nbs_cfg["permutations"],
                        st["seed"] + 77,
                    )
                    nbs_sens.append({"variant": name} | nbs_brief(res_v))
        # template change: the two seeded halves of the normal reference
        rng = np.random.default_rng(base["normal"]["half_split_seed"])
        eps = sorted(res["normal"]["r"])
        half = set(rng.choice(eps, size=len(eps) // 2, replace=False).tolist())
        for label, keep in (("template_half_1", half), ("template_half_2", set(eps) - half)):
            f, _ = real_features(ctx, {}, None, sorted(keep))
            rows = primary_global(f)
            sens += [{"variant": label} | r for r in rows if r["feature"] == "template_distance"]

        def loo_fn(units, n):
            d = [feats["failure_first"][e][n] - feats["regrasp_first"][e][n] for e in units]
            obs, p, _ = fr.sign_flip(d, st["permutations"], st["seed"])
            return obs, p

        loo = summarise_loo(common, loo_fn, global_names, st)
        # NBS on the paired Fisher z difference
        z = gf.fisher_z
        d = np.stack(
            [
                z(res["failure_first"]["r"][e])[iu] - z(res["regrasp_first"]["r"][e])[iu]
                for e in common
            ]
        )
        d = np.where(np.isfinite(d), d, 0.0)
        nbs = {
            str(thr): gf.nbs_paired(d, n_nodes, thr, nbs_cfg["permutations"], st["seed"] + 77)
            for thr in [nbs_cfg["threshold"], *nbs_cfg["threshold_sensitivity"]]
        }
        edge_t, edge_dz = gf.paired_t(d), d.mean(axis=0)
        if extended:
            for k, e in enumerate(common):
                res_v = gf.nbs_paired(
                    np.delete(d, k, axis=0),
                    n_nodes,
                    nbs_cfg["threshold"],
                    nbs_cfg["permutations"],
                    st["seed"] + 77,
                )
                nbs_sens.append({"variant": f"leave_out_episode_{e}"} | nbs_brief(res_v))
                keep = [x for x in common if x != e]
                rows, _ = paired_table(
                    {x: feats["failure_first"][x] for x in keep},
                    {x: feats["regrasp_first"][x] for x in keep},
                    names,
                    st,
                    gc,
                )
                summ, picked = node_sensitivity(
                    f"leave_out_episode_{e}", rows, selected, st["alpha"]
                )
                node_sens.append(summ)
                node_sel += picked
        groups = {
            "real_normal": res["normal"]["aggregate"].r,
            "real_failure_first": res["failure_first"]["aggregate"].r,
            "real_regrasp_first": res["regrasp_first"]["aggregate"].r,
        }
        tests += [
            ("closure anchors equal those of failure-apply v2", anchors_match, "cross-check"),
            ("paired episodes >= 5", len(common) >= 5, f"{len(common)}"),
        ]
        units = {g: len(v) for g, v in feats.items()}
        units_of = {f"real_{g}": n for g, n in units.items()}
        contrast_units = len(common)
    else:
        feats, res = sim_features(ctx, {})
        names = list(next(iter(feats.values())))
        primary = stratified_table(ctx, feats, names, eligible, st, gc)
        selected = {
            r["feature"]
            for r in primary
            if r["family"] != "global" and r.get("p_holm", 1) < st["alpha"]
        }
        nominal_ok = {
            r.run_id: feats[r.run_id]
            for r in ctx.runs
            if r.label == ctx.success and r.family == base["sim"]["reference_family"]
        }
        secondary = []
        for label in sorted({r.label for r in ctx.runs if r.label != ctx.success}):
            a = {r.run_id: feats[r.run_id] for r in ctx.runs if r.label == label}
            secondary += two_sample_rows(
                a, nominal_ok, f"{label} - SUCCESS(nominal)", global_names, st, gc
            )

        def primary_global(f, families=eligible):
            return stratified_table(ctx, f, global_names, families, st, gc, seed_offset=7)

        variants = [(f"binary_{int(d * 100)}pct", {}, d) for d in feat_cfg["binary_densities"]]
        w, c = base["windows"], base["correlation"]
        variants += [("truncate_2s", {"truncate_s": w["truncate_s"]}, None)]
        variants += [(f"detrend_{d}", {"detrend": d}, None) for d in c["detrend_sensitivity"]]
        variants += [(f"shift_{s:+.1f}s", {"shift_s": s}, None) for s in w["shift_s"]]
        variants += [
            ("lift_window", {"anchor_phase": w["lift_phase"], "span_s": w["lift_s"]}, None)
        ]
        runs_e = [r for r in ctx.runs if r.family in eligible]
        lab_e = np.array([r.label != ctx.success for r in runs_e])
        str_e = np.array([r.family for r in runs_e])
        for name, variant, density in variants:
            f, rv = sim_features(ctx, variant, density)
            sens += [{"variant": name} | r for r in primary_global(f)]
            if extended:
                rows = stratified_table(ctx, f, names, eligible, st, gc)
                summ, picked = node_sensitivity(name, rows, selected, st["alpha"])
                node_sens.append(summ)
                node_sel += picked
                if density is None:
                    res_v = gf.nbs_stratified(
                        sim_pair_z(rv, runs_e),
                        lab_e,
                        str_e,
                        n_nodes,
                        nbs_cfg["threshold"],
                        nbs_cfg["permutations"],
                        st["seed"] + 77,
                    )
                    nbs_sens.append({"variant": name} | nbs_brief(res_v))
        all_ok = [r.run_id for r in ctx.runs if r.label == ctx.success]
        f, _ = sim_features(ctx, {}, None, all_ok)
        sens += [
            {"variant": "template_all_success"} | r
            for r in primary_global(f)
            if r["feature"] == "template_distance"
        ]
        loo = []
        for drop in eligible:
            keep = [x for x in eligible if x != drop]
            loo += [{"dropped_family": drop} | r for r in primary_global(feats, keep)]
        runs = [r for r in ctx.runs if r.family in eligible]
        is_fail = np.array([r.label != ctx.success for r in runs])
        strata = np.array([r.family for r in runs])
        zx = np.stack([gf.fisher_z(res["r"][r.run_id])[iu] for r in runs])
        zx = np.where(np.isfinite(zx), zx, 0.0)
        nbs = {
            str(thr): gf.nbs_stratified(
                zx, is_fail, strata, n_nodes, thr, nbs_cfg["permutations"], st["seed"] + 77
            )
            for thr in [nbs_cfg["threshold"], *nbs_cfg["threshold_sensitivity"]]
        }
        edge_t = gf.stratified_t(zx, is_fail, strata)
        if extended:
            for drop in eligible:
                m = strata != drop
                res_v = gf.nbs_stratified(
                    zx[m],
                    is_fail[m],
                    strata[m],
                    n_nodes,
                    nbs_cfg["threshold"],
                    nbs_cfg["permutations"],
                    st["seed"] + 77,
                )
                nbs_sens.append({"variant": f"leave_out_family_{drop}"} | nbs_brief(res_v))
                keep = [x for x in eligible if x != drop]
                rows = stratified_table(ctx, feats, names, keep, st, gc)
                summ, picked = node_sensitivity(
                    f"leave_out_family_{drop}", rows, selected, st["alpha"]
                )
                node_sens.append(summ)
                node_sel += picked
        edge_dz = sfr.stratified_permutation(zx, is_fail, strata, 1, st["seed"])[0]
        ok_ids = {r.run_id for r in ctx.runs if r.label == ctx.success}
        fail_ids = {r.run_id for r in ctx.runs if r.label != ctx.success}
        groups = {
            "sim_success": sfr.group_aggregate(ctx, res, ok_ids),
            "sim_failure": sfr.group_aggregate(ctx, res, fail_ids),
        }
        tests += [
            ("no simulation run with an error", not errors, f"{len(errors)} errors"),
            (
                "at least 3 families in the within-family contrast",
                len(eligible) >= 3,
                ", ".join(eligible) or "none",
            ),
        ]
        units = {"failure": int(is_fail.sum()), "success": int((~is_fail).sum())}
        units_of = {"sim_success": len(ok_ids), "sim_failure": len(fail_ids)}
        contrast_units = len(runs)

    tests.append(
        ("29 body joints, 5 regions", n_nodes == 29 and len(ctx.region_order) == 5, f"{n_nodes}")
    )
    fr.write_csv(out / "primary_global.csv", [r for r in primary if r["family"] == "global"])
    fr.write_csv(out / "primary_nodes.csv", [r for r in primary if r["family"] != "global"])
    fr.write_csv(out / "secondary_global.csv", secondary)
    fr.write_csv(out / "sensitivity_global.csv", sens)
    fr.write_csv(out / "leave_one_out_global.csv", loo)
    if extended:
        fr.write_csv(out / "sensitivity_nbs.csv", nbs_sens)
        fr.write_csv(out / "sensitivity_nodes_summary.csv", node_sens)
        fr.write_csv(out / "sensitivity_nodes_selected.csv", node_sel)
    (out / "nbs.json").write_text(
        json.dumps(
            {
                k: v
                | {
                    "components": [
                        c
                        | {"joints": [[ctx.joint_ids[a], ctx.joint_ids[b]] for a, b in c["edges"]]}
                        for c in v["components"]
                    ]
                }
                for k, v in nbs.items()
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )

    # group graphs (communities) and contrast graph; GEXF for Gephi
    gx = config["gexf"]
    comm_rows, group_rows = [], []
    for g, r in groups.items():
        comm, gfeat = group_graph_gexf(
            out / "gexf" / f"{g}.gexf",
            f"{g}: |r| graph (EXPLORATORY, before profile agreement)",
            ctx,
            r,
            gx["edge_min_abs_r"],
            gx["layout_radius"],
        )
        group_rows.append({"group": g} | gfeat)
        comm_rows += [
            {"group": g, "joint": j, "region": ctx.regions[j], "module": int(m)}
            for j, m in zip(ctx.joint_ids, comm, strict=True)
        ]
        np.savetxt(
            out / f"group_r_{g}.csv",
            r,
            delimiter=",",
            header=",".join(ctx.joint_ids),
            comments="",
        )
    fr.write_csv(out / "group_graph_features.csv", group_rows)
    fr.write_csv(out / "group_communities.csv", comm_rows)
    main = nbs[str(nbs_cfg["threshold"])]
    component_of = {
        tuple(e): k for k, c in enumerate(main["components"]) if c["size"] >= 1 for e in c["edges"]
    }
    contrast_name = (
        "real_failure_minus_regrasp" if dataset == "real" else "sim_failure_minus_success"
    )
    contrast_gexf(
        out / "gexf" / f"{contrast_name}.gexf",
        f"{contrast_name}: edge weight |t|, NBS threshold {nbs_cfg['threshold']}",
        ctx,
        edge_t,
        edge_dz,
        component_of,
        [r for r in primary if r["family"] != "global"],
        gx["layout_radius"],
    )

    # contract exports (docs/JOINT_GRAPH_CONTRACT.md): nodes.csv, edges.csv, graph.gexf, graph.json
    meta = CONTRACT_META[dataset]
    for g, r in groups.items():
        contract_export(out / "gephi" / g, ctx, g, r, None, units_of[g], meta[g], meta["phase"])
    diff_name = (
        "real_failure_first_minus_regrasp_first"
        if dataset == "real"
        else ("sim_failure_minus_success")
    )
    delta = np.zeros((n_nodes, n_nodes))
    delta[iu] = edge_dz
    delta = delta + delta.T
    contract_export(
        out / "gephi" / diff_name,
        ctx,
        diff_name,
        None,
        delta,
        contrast_units,
        meta["difference_meta"],
        meta["phase"],
    )

    import xml.etree.ElementTree as ET

    gexf_files = sorted((out / "gexf").glob("*.gexf")) + sorted((out / "gephi").rglob("*.gexf"))
    parsed = 0
    for f in gexf_files:
        root = ET.parse(f).getroot()
        nodes = [e for e in root.iter() if e.tag.split("}")[-1] == "node"]
        parsed += len(nodes) == len(ctx.joint_ids)
    tests.append(
        (
            "GEXF files parse and hold every joint as a node",
            parsed == len(gexf_files) and parsed > 0,
            f"{parsed}/{len(gexf_files)} files",
        )
    )

    from g1_failure.graph import graph_feature_figures as fig

    fig.draw_all(
        out,
        dataset,
        ctx,
        primary,
        feats,
        groups,
        comm_rows,
        edge_t,
        main,
        eligible if dataset == "sim" else None,
    )

    alpha = st["alpha"]
    summary = {
        "status": config["status"],
        "dataset": dataset,
        "units": units,
        "primary_global": [r for r in primary if r["family"] == "global"],
        "primary_holm_below_alpha": [r["feature"] for r in primary if r.get("p_holm", 1) < alpha],
        "primary_bh_below_alpha": [r["feature"] for r in primary if r.get("q_bh", 1) < alpha],
        "secondary_holm_below_alpha": [
            f"{r['contrast']}: {r['feature']}" for r in secondary if r.get("p_holm", 1) < alpha
        ],
        "nbs": {
            k: [{"size": c["size"], "p_fwer": c["p_fwer"]} for c in v["components"][:3]]
            for k, v in nbs.items()
        },
        "group_graph_features": group_rows,
        "comparisons": {
            "primary_global": len(global_names),
            "primary_nodes": len(primary) - len(global_names),
            "secondary": len(secondary),
            "sensitivity_rows": len(sens),
            "nbs_thresholds": len(nbs),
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
        "analysis_id": config["analysis_id"],
        "run_id": run_id,
        "executed_at": executed_at.isoformat(),
        "git_commit_sha": fr.git("rev-parse", "--verify", "HEAD"),
        "data_category": DATA_CATEGORY[dataset],
        "inputs": [
            {
                "source": base_pin["path"],
                "version": f"{dataset}_base_config",
                "sha256": base_pin["sha256"],
            }
        ]
        + [
            {"source": v["path"], "version": k, "sha256": v["sha256"]}
            for k, v in base["inputs"].items()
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
            "summary": f"EXPLORATORY (before profile agreement), {dataset}, g1-graph-core"
            f" {base['graph_core']['commit']}: {len(summary['primary_holm_below_alpha'])}"
            " primary features below Holm alpha; NBS largest component p"
            f" {main['components'][0]['p_fwer'] if main['components'] else 'n/a'}",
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
