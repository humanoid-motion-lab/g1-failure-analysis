"""Graph-theoretic features of one joint-relation graph (numpy only, no new dependency).

Weights are |r| with a zero diagonal (signs are not used: path and clustering measures need
non-negative weights). Edge length for shortest paths is 1 / weight. Binary graphs keep the
top fraction of edges by weight, all with weight 1.

- node strength: sum of weights
- participation coefficient (fixed regions): 1 - sum_m (s_im / s_i)^2
- weighted clustering (Onnela et al. 2005): geometric mean of triangle weights, weights scaled by
  the largest weight; the same formula gives the binary clustering coefficient
- global efficiency: mean of 1 / shortest-path length over ordered pairs (0 if disconnected)
- betweenness: Brandes' algorithm on 1 / weight lengths (ties within a relative 1e-9 counted
  as equal paths), normalised by (n - 1)(n - 2) / 2
- communities: Newman's leading-eigenvector method with repeated splitting (deterministic);
  modularity Q of the detected partition; adjusted Rand index against the fixed regions
- template distance: root mean square of the Fisher z difference to a template graph over pairs
- network-based statistic (Zalesky et al. 2010): connected components of supra-threshold edges,
  component size (edges) against the permutation distribution of the largest component
"""

import numpy as np

NODE_FEATURES = ("strength", "betweenness", "participation", "clustering")
GLOBAL_FEATURES = (
    "mean_clustering",
    "global_efficiency",
    "detected_modularity",
    "n_modules",
    "ari_vs_regions",
    "template_distance",
)


def weights(r):
    w = np.abs(np.asarray(r, dtype=float))
    w = np.where(np.isfinite(w), w, 0.0)
    np.fill_diagonal(w, 0.0)
    return w


def binarize(w, density):
    n = w.shape[0]
    iu = np.triu_indices(n, k=1)
    k = max(1, int(round(density * len(iu[0]))))
    cutoff = np.sort(w[iu])[-k]
    b = (w >= cutoff).astype(float)
    np.fill_diagonal(b, 0.0)
    return b


def participation(w, labels):
    labels = np.asarray(labels)
    s = w.sum(axis=1)
    out = np.ones(len(s))
    for m in np.unique(labels):
        out -= (w[:, labels == m].sum(axis=1) / np.where(s > 0, s, 1.0)) ** 2
    return np.where(s > 0, out, 0.0)


def clustering(w):
    top = w.max()
    if top <= 0:
        return np.zeros(w.shape[0])
    t = np.cbrt(w / top)
    cyc = np.diag(t @ t @ t)
    k = (w > 0).sum(axis=1)
    den = k * (k - 1)
    return np.where(den > 0, cyc / np.where(den > 0, den, 1), 0.0)


def paths(w):
    """Shortest-path lengths (1 / weight) and normalised betweenness (Brandes)."""
    n = w.shape[0]
    length = np.where(w > 0, 1.0 / np.where(w > 0, w, 1.0), np.inf)
    dist_all = np.full((n, n), np.inf)
    bc = np.zeros(n)
    for s in range(n):
        dist = np.full(n, np.inf)
        sigma = np.zeros(n)
        dist[s], sigma[s] = 0.0, 1.0
        pred = [[] for _ in range(n)]
        done = np.zeros(n, dtype=bool)
        order = []
        while True:
            cand = np.where(done, np.inf, dist)
            v = int(np.argmin(cand))
            if not np.isfinite(cand[v]):
                break
            done[v] = True
            order.append(v)
            for u in np.flatnonzero(np.isfinite(length[v]) & ~done):
                alt = dist[v] + length[v, u]
                tol = 1e-9 * max(alt, dist[u] if np.isfinite(dist[u]) else alt)
                if alt < dist[u] - tol:
                    dist[u], sigma[u], pred[u] = alt, sigma[v], [v]
                elif abs(alt - dist[u]) <= tol:
                    sigma[u] += sigma[v]
                    pred[u].append(v)
        dist_all[s] = dist
        delta = np.zeros(n)
        for u in reversed(order):
            for v in pred[u]:
                delta[v] += sigma[v] / sigma[u] * (1.0 + delta[u])
            if u != s:
                bc[u] += delta[u]
    bc /= 2.0  # undirected: every pair counted from both ends
    norm = (n - 1) * (n - 2) / 2
    return dist_all, bc / norm if norm > 0 else bc


def efficiency(dist):
    n = dist.shape[0]
    inv = np.where(np.isfinite(dist) & (dist > 0), 1.0 / np.where(dist > 0, dist, 1.0), 0.0)
    np.fill_diagonal(inv, 0.0)
    return float(inv.sum() / (n * (n - 1)))


def modularity_q(w, labels):
    labels = np.asarray(labels)
    two_m = w.sum()
    if two_m <= 0:
        return float("nan")
    k = w.sum(axis=1)
    same = labels[:, None] == labels[None, :]
    return float(((w - np.outer(k, k) / two_m) * same).sum() / two_m)


def communities(w, tol=1e-10):
    """Newman leading-eigenvector communities with repeated splitting; labels 0..m-1."""
    n = w.shape[0]
    two_m = w.sum()
    if two_m <= 0:
        return np.zeros(n, dtype=int)
    k = w.sum(axis=1)
    b = w - np.outer(k, k) / two_m
    labels = np.zeros(n, dtype=int)
    queue = [np.arange(n)]
    next_label = 1
    while queue:
        g = queue.pop(0)
        if len(g) < 2:
            continue
        bg = b[np.ix_(g, g)].copy()
        bg -= np.diag(bg.sum(axis=1))
        vals, vecs = np.linalg.eigh(bg)
        if vals[-1] <= tol:
            continue
        v = vecs[:, -1]
        v = v * np.sign(v[np.argmax(np.abs(v))])  # fixed sign: deterministic labels
        s = np.where(v >= 0, 1.0, -1.0)
        if abs(s.sum()) == len(s) or s @ bg @ s <= tol:
            continue
        part_a, part_b = g[s > 0], g[s < 0]
        labels[part_b] = next_label
        next_label += 1
        queue += [part_a, part_b]
    _, labels = np.unique(labels, return_inverse=True)
    return labels


def adjusted_rand(a, b):
    from math import comb

    a, b = np.asarray(a), np.asarray(b)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((ai.max() + 1, bi.max() + 1), dtype=int)
    np.add.at(table, (ai, bi), 1)
    sum_ij = sum(comb(int(x), 2) for x in table.ravel())
    sum_a = sum(comb(int(x), 2) for x in table.sum(axis=1))
    sum_b = sum(comb(int(x), 2) for x in table.sum(axis=0))
    total = comb(len(a), 2)
    expected = sum_a * sum_b / total if total else 0.0
    top = (sum_a + sum_b) / 2
    return float((sum_ij - expected) / (top - expected)) if top != expected else 1.0


def fisher_z(r):
    return np.arctanh(np.clip(np.asarray(r, dtype=float), -0.999999, 0.999999))


def template_distance(r, template_z):
    iu = np.triu_indices(len(template_z), k=1)
    d = fisher_z(r)[iu] - template_z[iu]
    d = d[np.isfinite(d)]
    return float(np.sqrt(np.mean(d**2))) if len(d) else float("nan")


def window_features(r, joint_ids, region_labels, template_z=None, density=None):
    """{feature: value}: GLOBAL_FEATURES and NODE_FEATURES per joint ('strength:<joint>')."""
    w = weights(r)
    if density is not None:
        w = binarize(w, density)
    dist, bc = paths(w)
    cl = clustering(w)
    labels = communities(w)
    out = {
        "mean_clustering": float(cl.mean()),
        "global_efficiency": efficiency(dist),
        "detected_modularity": modularity_q(w, labels),
        "n_modules": float(labels.max() + 1),
        "ari_vs_regions": adjusted_rand(labels, region_labels),
        "template_distance": (
            template_distance(r, template_z) if template_z is not None else float("nan")
        ),
    }
    values = {
        "strength": w.sum(axis=1),
        "betweenness": bc,
        "participation": participation(w, region_labels),
        "clustering": cl,
    }
    for name, arr in values.items():
        for j, v in zip(joint_ids, arr, strict=True):
            out[f"{name}:{j}"] = float(v)
    return out


# ---- network-based statistic -----------------------------------------------------------------
def components(n, edges):
    """Connected components (as edge index lists) of the graph on n nodes with the given edges."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in edges:
        ra, rb = find(i), find(j)
        if ra != rb:
            parent[ra] = rb
    groups = {}
    for k, (i, _) in enumerate(edges):
        groups.setdefault(find(i), []).append(k)
    return list(groups.values())


def _max_component(n, pairs, mask):
    edges = [pairs[k] for k in np.flatnonzero(mask)]
    return max((len(c) for c in components(n, edges)), default=0)


def paired_t(d):
    """Column t statistics of (units, edges) differences."""
    n = d.shape[0]
    sd = d.std(axis=0, ddof=1)
    return d.mean(axis=0) / np.where(sd > 0, sd, np.inf) * np.sqrt(n)


def nbs_paired(d, n_nodes, threshold, n_perm, seed):
    """NBS for paired differences d (units, pairs in triu order); sign-flip permutations."""
    pairs = list(zip(*np.triu_indices(n_nodes, k=1), strict=True))
    t = paired_t(d)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for b in range(n_perm):
        flips = rng.choice([-1.0, 1.0], size=(d.shape[0], 1))
        null[b] = _max_component(n_nodes, pairs, np.abs(paired_t(d * flips)) > threshold)
    return _nbs_result(n_nodes, pairs, t, threshold, null, n_perm)


def stratified_t(x, is_fail, strata):
    """Within-stratum (failure - success) differences pooled with weights n_s n_f / (n_s + n_f),
    divided by their standard error; x is (units, pairs)."""
    num = np.zeros(x.shape[1])
    var = np.zeros(x.shape[1])
    den = 0.0
    for s in np.unique(strata):
        m = strata == s
        f, c = x[m & is_fail], x[m & ~is_fail]
        if len(f) < 2 or len(c) < 2:
            continue
        w = len(f) * len(c) / (len(f) + len(c))
        num += w * (f.mean(axis=0) - c.mean(axis=0))
        var += w**2 * (f.var(axis=0, ddof=1) / len(f) + c.var(axis=0, ddof=1) / len(c))
        den += w
    se = np.sqrt(var) / den
    return (num / den) / np.where(se > 0, se, np.inf)


def nbs_stratified(x, is_fail, strata, n_nodes, threshold, n_perm, seed):
    """NBS for a failure/success contrast within strata; labels permuted within stratum."""
    pairs = list(zip(*np.triu_indices(n_nodes, k=1), strict=True))
    t = stratified_t(x, is_fail, strata)
    rng = np.random.default_rng(seed)
    idx = {s: np.flatnonzero(strata == s) for s in np.unique(strata)}
    null = np.empty(n_perm)
    for b in range(n_perm):
        perm = is_fail.copy()
        for ii in idx.values():
            perm[ii] = rng.permutation(is_fail[ii])
        null[b] = _max_component(n_nodes, pairs, np.abs(stratified_t(x, perm, strata)) > threshold)
    return _nbs_result(n_nodes, pairs, t, threshold, null, n_perm)


def _nbs_result(n_nodes, pairs, t, threshold, null, n_perm):
    supra = np.flatnonzero(np.abs(t) > threshold)
    comps = components(n_nodes, [pairs[k] for k in supra])
    out = []
    for comp in sorted(comps, key=len, reverse=True):
        size = len(comp)
        p = (int(np.sum(null >= size)) + 1) / (n_perm + 1)
        out.append(
            {
                "edges": [(int(pairs[supra[k]][0]), int(pairs[supra[k]][1])) for k in comp],
                "t": [float(t[supra[k]]) for k in comp],
                "size": size,
                "p_fwer": p,
            }
        )
    return {"threshold": threshold, "components": out, "null_max_median": float(np.median(null))}
