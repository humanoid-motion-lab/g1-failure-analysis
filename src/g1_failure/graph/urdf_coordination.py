"""A07 stage 1b: G1 URDF kinematic structure over the stage-1 joint-velocity coordination graphs.

Reads a finished stage-1 run (its config SHA must match the pinned stage-1 config), rebuilds the
per-episode Fisher z windows with the stage-1 code, checks that they give the run's group graph,
then (A) URDF tree, chain distance, axis types and the body-frame mirror sign, (B) per phase the
Spearman rho of |z| with chain distance under joint-label permutation (QAP), (C) left-right
homologous pairs in the body frame, (D) a draft fidelity score of the related pairs per episode
with a normal-64 threshold candidate and a split-half cross-check. Settings:
configs/a07_urdf_coordination_stage1b.json. Pure functions are tested on SYNTHETIC_FIXTURE data.
"""

import csv
import json
import platform
import sys
import xml.etree.ElementTree as ET
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from g1_failure.graph import failure_relations as fr
from g1_failure.graph import motion_coordination as mc
from g1_failure.graph import success_graphs as sg
from g1_failure.validation import validate

AXIS_TYPE = {(0, 1, 0): "pitch", (1, 0, 0): "roll", (0, 0, 1): "yaw"}
CLASS_KO = {
    "neighbour": "같은 팔다리·가까움(1–2)",
    "same_limb": "같은 팔다리·멂(3+)",
    "cross_limb": "다른 부위",
}


# ---- pure functions --------------------------------------------------------------------------
def parse_urdf(text):
    """{joint: {"parent", "child", "axis", "type"}} of the non-fixed joints."""
    root = ET.fromstring(text)
    out = {}
    for j in root.findall("joint"):
        if j.get("type") == "fixed":
            continue
        ax = j.find("axis")
        axis = tuple(
            int(round(float(v))) for v in (ax.get("xyz") if ax is not None else "1 0 0").split()
        )
        out[j.get("name")] = {
            "parent": j.find("parent").get("link"),
            "child": j.find("child").get("link"),
            "axis": axis,
            "type": AXIS_TYPE.get(tuple(abs(a) for a in axis), "other"),
        }
    return out


def chain_distance(info, joint_ids):
    """Number of joints on the tree path between the child links of two joints."""
    adj = {}
    for j in info.values():
        adj.setdefault(j["parent"], []).append(j["child"])
        adj.setdefault(j["child"], []).append(j["parent"])
    k = len(joint_ids)
    d = np.zeros((k, k), dtype=int)
    for a, ja in enumerate(joint_ids):
        start = info[ja]["child"]
        seen = {start: 0}
        q = deque([start])
        while q:
            u = q.popleft()
            for v in adj.get(u, []):
                if v not in seen:
                    seen[v] = seen[u] + 1
                    q.append(v)
        for b, jb in enumerate(joint_ids):
            d[a, b] = seen[info[jb]["child"]]
    return d


def body_sign_factor(joint, info):
    """-1 for right-side roll / yaw joints (identical L/R URDF axes), else +1."""
    return -1 if joint.startswith("right_") and info[joint]["type"] in ("roll", "yaw") else 1


def structure_class(a, b, regions, dist):
    if regions[a] != regions[b]:
        return "cross_limb"
    return "neighbour" if dist <= 2 else "same_limb"


def _rank(x):
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x))
    xs = np.asarray(x)[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2
        i = j + 1
    return ranks


def spearman(x, y):
    rx, ry = _rank(x), _rank(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def qap_spearman(m, dist, n_perm, rng):
    """Spearman of the upper triangle of m with dist; joint labels permuted on rows and columns
    together (two-sided p). Pairs with a NaN in m are left out."""
    k = len(m)
    iu = np.triu_indices(k, k=1)
    x, y = m[iu], dist[iu].astype(float)
    ok = np.isfinite(x)
    rho = spearman(x[ok], y[ok])
    hits = 0
    for _ in range(n_perm):
        p = rng.permutation(k)
        xp = m[np.ix_(p, p)][iu]
        okp = np.isfinite(xp)
        if abs(spearman(xp[okp], y[okp])) >= abs(rho) - 1e-12:
            hits += 1
    return rho, (hits + 1) / (n_perm + 1)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def fidelity(z_eps, pairs, ref_sign, reference=None):
    """{episode: (D, A)}: D = RMS over pairs of (episode z - reference mean z), A = share of
    pairs whose episode sign equals ref_sign. reference None = leave-one-out mean of z_eps."""
    eps = sorted(z_eps)
    if not pairs:
        return {e: (None, None) for e in eps}
    ii = np.array([p[0] for p in pairs])
    jj = np.array([p[1] for p in pairs])
    stack = np.stack([z_eps[e][ii, jj] for e in eps])
    total = np.nansum(stack, axis=0)
    count = np.isfinite(stack).sum(axis=0)
    out = {}
    for n, e in enumerate(eps):
        v = stack[n]
        if reference is None:
            own = np.isfinite(v)
            with np.errstate(invalid="ignore", divide="ignore"):
                ref = (total - np.where(own, v, 0.0)) / (count - own)
        else:
            ref = np.asarray(reference)[ii, jj]
        good = np.isfinite(v) & np.isfinite(ref)
        if not good.any():
            out[e] = (None, None)
            continue
        d = float(np.sqrt(np.mean((v[good] - ref[good]) ** 2)))
        a = float(np.mean(np.sign(v[good]) == np.asarray(ref_sign)[ii, jj][good]))
        out[e] = (d, a)
    return out


# ---- run --------------------------------------------------------------------------------------
def _csv(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _r(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def run(config_path, stage1_run, output_root, command, lockfile):
    from g1_failure.graph import urdf_coordination_figures as figs
    from g1_failure.graph.readable_figures import joint_ko

    if fr.git("status", "--porcelain"):
        raise RuntimeError("working tree has uncommitted changes; commit before the run")
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate("urdf-coordination-config", cfg)
    s1_path = fr.pinned(cfg["stage1_config"], "stage-1 config")
    cfg1 = json.loads(s1_path.read_text(encoding="utf-8"))
    stage1_run = Path(stage1_run)
    rec1 = json.loads((stage1_run / "run.json").read_text(encoding="utf-8"))
    if rec1["config"]["sha256"] != cfg["stage1_config"]["sha256"]:
        raise ValueError("stage-1 run used another config")
    if rec1["results"]["status"] != "PASS":
        raise ValueError("stage-1 run did not pass")
    urdf_path = fr.pinned(cfg["urdf"], "URDF")
    info = parse_urdf(urdf_path.read_text(encoding="utf-8"))

    base = json.loads(fr.pinned(cfg1["base_configs"]["real"], "real base").read_text("utf-8"))
    paths = {k: fr.pinned(base["inputs"][k], k) for k in cfg1["base_inputs_used"]}
    inputs = sg.resolve_inputs(cfg1)
    gc = fr.load_graph_core(base["graph_core"])
    ctx = mc.load(cfg1, base, paths, inputs, gc)
    ctx.min_frames = base["windows"]["min_frames"]
    xs, win_rows = mc.windows(ctx, cfg1, base["correlation"]["detrend_degree"])
    keys = cfg1["phases"]["keys"]
    labels = dict(zip(keys, cfg1["phases"]["labels_ko"], strict=True))
    joints = list(ctx.joint_ids)
    k = len(joints)
    iu = np.triu_indices(k, k=1)
    tau = cfg1["triangles"]["tau_primary"]
    summary1 = json.loads((stage1_run / "summary.json").read_text(encoding="utf-8"))
    halves = (summary1["cohort"]["half1"], summary1["cohort"]["half2"])
    saved = np.load(stage1_run / "group_r.npz")
    seconds = {(r["episode"], r["phase"]): r["seconds"] for r in win_rows}

    executed_at = datetime.now(UTC)
    run_id = f"{executed_at:%Y%m%dT%H%M%SZ}-{cfg['run_label']}-{uuid4().hex[:8]}"
    out = Path(output_root) / cfg["analysis_id"] / run_id
    (out / "figures").mkdir(parents=True)
    tests = [
        (
            "halves equal the stage-1 run",
            [sorted(h) for h in halves] == [sorted(h) for h in ctx.halves],
            f"{len(halves[0])} / {len(halves[1])} episodes from summary.json",
        )
    ]

    dist = chain_distance(info, joints)
    factor = np.array([body_sign_factor(j, info) for j in joints])
    joint_rows = [
        {
            "joint": j,
            "name": joint_ko(j),
            "region": ctx.regions[j],
            "parent_link": info[j]["parent"],
            "child_link": info[j]["child"],
            "axis": " ".join(map(str, info[j]["axis"])),
            "axis_type": info[j]["type"],
            "body_sign_factor": int(factor[n]),
        }
        for n, j in enumerate(joints)
    ]
    _csv(out / "urdf_joints.csv", joint_rows)
    cls = {
        (i, j): structure_class(joints[i], joints[j], ctx.regions, dist[i, j])
        for i, j in zip(*iu, strict=True)
    }

    z_by_phase, groups = {}, {}
    for p in keys:
        z_by_phase[p] = {
            e: mc.fisher_z(gc["relations"].pearson_matrix(xs[p][e])) for e in sorted(xs[p])
        }
        for s, eps in (("full", ctx.eps), ("half1", halves[0]), ("half2", halves[1])):
            stack = [z_by_phase[p][e] for e in eps if e in z_by_phase[p]]
            groups[p, s] = mc.group_graph(np.stack(stack), cfg1["group"]["edge_min_fraction"])[0]
        same = np.allclose(groups[p, "full"], saved[p], equal_nan=True, atol=1e-10)
        diff = np.nanmax(np.abs(groups[p, "full"] - saved[p]))
        tests.append(
            (f"group graph equals the stage-1 run ({p})", bool(same), f"max |diff| {diff:.2e}")
        )

    # (B) structure test
    tc = cfg["test"]
    test_rows, class_rows, pair_rows, homo_rows = [], [], [], []
    for pi, p in enumerate(keys):
        absz = np.abs(mc.fisher_z(groups[p, "full"]))
        rho, pval = qap_spearman(
            absz, dist, tc["permutations"], np.random.default_rng([tc["seed"], pi])
        )
        h = [
            spearman(
                np.abs(mc.fisher_z(groups[p, s]))[iu][np.isfinite(groups[p, s][iu])],
                dist[iu][np.isfinite(groups[p, s][iu])],
            )
            for s in ("half1", "half2")
        ]
        test_rows.append(
            {
                "phase": p,
                "phase_ko": labels[p],
                "rho": _r(rho),
                "p": _r(pval),
                "rho_half1": _r(h[0]),
                "rho_half2": _r(h[1]),
            }
        )
        r = groups[p, "full"]
        for c in CLASS_KO:
            v = [abs(r[i, j]) for (i, j), cc in cls.items() if cc == c and np.isfinite(r[i, j])]
            top = sorted(
                ((abs(r[i, j]), cc) for (i, j), cc in cls.items() if np.isfinite(r[i, j])),
                reverse=True,
            )[:25]
            class_rows.append(
                {
                    "phase": p,
                    "phase_ko": labels[p],
                    "class": c,
                    "class_ko": CLASS_KO[c],
                    "n_pairs": len(v),
                    "mean_abs_r": _r(np.mean(v)) if v else None,
                    "share_in_top25": _r(sum(cc == c for _, cc in top) / 25, 3),
                    "share_of_all": _r(len(v) / len(cls), 3),
                }
            )
        for (i, j), c in cls.items():
            bs = factor[i] * factor[j] * np.sign(r[i, j]) if np.isfinite(r[i, j]) else np.nan
            pair_rows.append(
                {
                    "phase": p,
                    "joint_a": joints[i],
                    "joint_b": joints[j],
                    "name_a": joint_ko(joints[i]),
                    "name_b": joint_ko(joints[j]),
                    "chain_distance": int(dist[i, j]),
                    "class": c,
                    "r_group": _r(r[i, j]),
                    "body_frame_sign": None if not np.isfinite(bs) else int(bs),
                }
            )
        for i, j_ in enumerate(joints):
            if j_.startswith("left_"):
                j = joints.index("right_" + j_[5:])
                v = r[i, j]
                bs = factor[i] * factor[j] * np.sign(v) if np.isfinite(v) else np.nan
                homo_rows.append(
                    {
                        "phase": p,
                        "phase_ko": labels[p],
                        "joint": j_[5:],
                        "name": joint_ko(j_).replace("왼 ", ""),
                        "r_group": _r(v),
                        "body_direction": None
                        if not np.isfinite(bs)
                        else ("거울 대칭으로 같이" if bs > 0 else "거울 대칭과 반대(엇갈림)"),
                        "r_half1": _r(groups[p, "half1"][i, j]),
                        "r_half2": _r(groups[p, "half2"][i, j]),
                    }
                )
    adj = holm([t["p"] for t in test_rows])
    for t, a in zip(test_rows, adj, strict=True):
        same_sign = (
            t["rho_half1"] is not None
            and t["rho_half2"] is not None
            and np.sign(t["rho_half1"]) == np.sign(t["rho_half2"]) == np.sign(t["rho"])
        )
        t["p_holm"] = _r(a)
        t["verdict"] = (
            "관절 사슬을 따름(잠정)"
            if a < tc["alpha"] and t["rho"] <= -tc["rho_min"] and same_sign
            else "사슬 구조와 관련 약함 또는 확인 안 됨"
        )
    _csv(out / "structure_test.csv", test_rows)
    _csv(out / "structure_classes.csv", class_rows)
    _csv(out / "pair_structure.csv", pair_rows)
    _csv(out / "homologous_pairs.csv", homo_rows)

    # (D) fidelity
    fc = cfg["fidelity"]
    stable = {}
    with open(stage1_run / "stable_pairs.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("phase") and float(row["tau"]) == tau:
                stable.setdefault(row["phase"], []).append(
                    (joints.index(row["joint_a"]), joints.index(row["joint_b"]))
                )
    fid_rows, thr_rows = [], []
    q = fc["threshold_quantile"]
    for p in keys:
        cand = stable.get(p, [])
        related = [
            (i, j)
            for i, j in cand
            if dist[i, j] <= cfg["structure"]["related_max_distance"]
            and ctx.regions[joints[i]] == ctx.regions[joints[j]]
        ]
        rule = "stable pairs within one limb, chain distance <= related_max_distance"
        if len(related) < fc["min_related_pairs"]:
            related, rule = cand, "all stable pairs (too few related pairs)"
        sign = np.sign(groups[p, "full"])
        scores = fidelity(z_by_phase[p], related, sign)
        d = np.array([v[0] for v in scores.values() if v[0] is not None])
        a = np.array([v[1] for v in scores.values() if v[1] is not None])
        lengths = [seconds[e, p] for e, v in scores.items() if v[0] is not None]
        for e, (dv, av) in scores.items():
            fid_rows.append(
                {"phase": p, "episode": e, "D": _r(dv), "A": _r(av, 3), "window_s": seconds[e, p]}
            )
        cross = []
        for src, dst in ((0, 1), (1, 0)):
            gsrc = groups[p, f"half{src + 1}"]
            pairs_h = [
                (i, j)
                for i, j in zip(*iu, strict=True)
                if np.isfinite(gsrc[i, j])
                and abs(gsrc[i, j]) >= tau
                and dist[i, j] <= cfg["structure"]["related_max_distance"]
                and ctx.regions[joints[i]] == ctx.regions[joints[j]]
            ]
            zsub = {e: z_by_phase[p][e] for e in halves[dst] if e in z_by_phase[p]}
            sc = fidelity(zsub, pairs_h, np.sign(gsrc), reference=mc.fisher_z(gsrc))
            dd = np.array([v[0] for v in sc.values() if v[0] is not None])
            cross.append((len(pairs_h), float(np.quantile(dd, q)) if len(dd) else None))
        thr_rows.append(
            {
                "phase": p,
                "phase_ko": labels[p],
                "related_rule": rule,
                "n_related_pairs": len(related),
                "related_pairs": "; ".join(
                    f"{joint_ko(joints[i])}–{joint_ko(joints[j])}({'+' if sign[i, j] > 0 else '-'})"
                    for i, j in related
                ),
                "D_median": _r(np.median(d)) if len(d) else None,
                "D_threshold_q95": _r(np.quantile(d, q)) if len(d) else None,
                "A_median": _r(np.median(a), 3) if len(a) else None,
                "A_threshold_q05": _r(np.quantile(a, 1 - q), 3) if len(a) else None,
                "normal_over_threshold": int(np.sum(d > np.quantile(d, q))) if len(d) else None,
                "n_episodes": int(len(d)),
                "D_vs_window_length_spearman": _r(spearman(d, lengths)) if len(d) > 2 else None,
                "cross_half1_to_2_pairs": cross[0][0],
                "cross_half1_to_2_threshold": _r(cross[0][1]),
                "cross_half2_to_1_pairs": cross[1][0],
                "cross_half2_to_1_threshold": _r(cross[1][1]),
            }
        )
    _csv(out / "fidelity_episodes.csv", fid_rows)
    _csv(out / "fidelity_thresholds.csv", thr_rows)

    written = []
    figs.structure_figure(out / "figures", keys, labels, class_rows, test_rows, homo_rows, written)
    figs.fidelity_figure(out / "figures", keys, labels, fid_rows, thr_rows, written)
    summary = {
        "note": "EXPLORATORY_BEFORE_PROFILE_AGREEMENT. 실제 관절 속도의 상관"
        "(추종 오차 아님). 원인은 미확정.",
        "stage1_run": str(stage1_run),
        "structure_test": test_rows,
        "fidelity": thr_rows,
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
                "source": cfg["stage1_config"]["path"],
                "version": "stage1_config",
                "sha256": cfg["stage1_config"]["sha256"],
            },
            {
                "source": str(stage1_run / "run.json"),
                "version": f"stage1_run {rec1['run_id']}",
                "sha256": fr.sha256(stage1_run / "run.json"),
            },
            {
                "source": cfg["urdf"]["path"],
                "version": cfg["urdf"]["version"],
                "sha256": cfg["urdf"]["sha256"],
            },
        ]
        + [
            {"source": str(p_), "version": k_, "sha256": cfg1["inputs"][k_]["sha256"]}
            for k_, p_ in inputs.items()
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
            "summary": "EXPLORATORY, URDF structure over joint-velocity coordination: "
            + ", ".join(f"{t['phase']} rho {t['rho']} p_holm {t['p_holm']}" for t in test_rows),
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
