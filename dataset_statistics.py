"""The 86 summary statistics of a labeled dataset.

All neighbor statistics are leave-one-out statistics of the Euclidean nearest neighbors. Names of the statistics:

  logn, C, logC, lognpc, prior_*, emax   sample size, number of classes, examples per class, class proportions
  err_k, err_bestk                       error of the k-nearest-neighbor classifier, smallest of these errors
  plug_k, plug_sqrt                      plug-in error with the label shares among the k nearest neighbors
  dis_k, pd_k                            share of neighbors with another label, probability that two neighbors differ
  agqQ_k, ag0_k, ag1_k, aglt_k           distribution of the share of neighbors with the same label
  lcF_*, inf_*, lc_exp, lc_slope         learning curves on subsamples (F: share in thousandths) and their limits
  id_mle_k, id_twonn, mlrQ               intrinsic dimension, ratios of the distances to the own and to another class
  mst_cross, ghp_knn                     minimum spanning tree of the neighbor graph and the GHP bound
  lda_err, lda_plug                      linear discriminant with a regularized covariance matrix
  e1qJ, d10qJ, e1_dcorr                  1NN error and disagreement by the distance to the neighbors
  ch_1nn, ch_inf                         Cover-Hart estimates from the 1NN error and from its limit
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.neighbors import NearestNeighbors

MAX_NEIGHBORS = 72
K_ERROR = (1, 3, 5, 7, 11, 15, 21, 31, 45, 63)
K_PLUG_IN = (5, 10, 20, 40, 63)
K_DISAGREEMENT = (3, 10, 20, 40, 63)
AGREEMENT_QUANTILES = (0.05, 0.1, 0.25, 0.5)
CURVE_STATISTICS = ("err_1", "err_5", "plug_10", "dis_10")


def cover_hart(error, C):
    """Lower Cover-Hart bound on the Bayes error for a 1NN error (number or array) and C classes."""
    error = np.minimum(np.asarray(error, float), (C - 1) / C)
    return (C - 1) / C * (1 - np.sqrt(np.maximum(0.0, 1 - C / (C - 1) * error)))


def ghp_bound(cross, C):
    """Generalized Henze-Penrose bound for the share of tree edges between classes, relative to 2n."""
    return float((C - 1) / C * (1 - np.sqrt(max(0.0, 1 - 2 * C / (C - 1) * cross))))


def nearest_neighbors(X, k):
    """Distances and indices of the k nearest other examples of every example."""
    n = len(X)
    k = int(min(k, n - 1))
    dist, idx = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", n_jobs=1).fit(X).kneighbors(X)
    own = idx == np.arange(n)[:, None]
    own[~own.any(1), -1] = True
    return dist[~own].reshape(n, k), idx[~own].reshape(n, k)


def neighborhood_statistics(L, y, C, k_error, k_plug_in, k_disagreement, k_agreement=(), k_pairs=()):
    """Statistics of the labels L (n x k) of the nearest neighbors, sorted by distance."""
    n, k_max = L.shape
    rows = np.arange(n)
    count = np.zeros((n, C), np.int32)
    nearest = np.zeros((n, C))
    nearest[rows, L[:, 0]] = 1e-3  # ties are decided by the nearest neighbor
    out = {}
    for k in range(1, k_max + 1):
        count[rows, L[:, k - 1]] += 1
        if k in k_error:
            out[f"err_{k}"] = float(((count + nearest).argmax(1) != y).mean())
        if k in k_plug_in:
            out[f"plug_{k}"] = float((1 - count.max(1) / k).mean())
        own = count[rows, y] / k
        if k in k_disagreement:
            out[f"dis_{k}"] = float((1 - own).mean())
        if k in k_pairs and k > 1:
            out[f"pd_{k}"] = float(1 - ((count * (count - 1.0)).sum(1) / (k * (k - 1.0))).mean())
        if k in k_agreement:
            for q, v in zip(AGREEMENT_QUANTILES, np.quantile(own, AGREEMENT_QUANTILES)):
                out[f"agq{int(q * 100)}_{k}"] = float(v)
            out[f"ag0_{k}"] = float((own == 0).mean())
            out[f"ag1_{k}"] = float((own == 1).mean())
            out[f"aglt_{k}"] = float((own < 0.5).mean())
    for k in k_error:  # more neighbors requested than available
        if f"err_{k}" not in out:
            out[f"err_{k}"] = out.get(f"err_{k_max}", float(((count + nearest).argmax(1) != y).mean()))
    return out


def power_law_limit(m, e):
    """Least-squares fit of e(m) = a + b m^-c with a, b >= 0; returns the limit a and the exponent c."""
    m, e = np.asarray(m, float), np.asarray(e, float)
    best = (np.inf, float(e[-1]), 0.0)
    for c in np.linspace(0.05, 2.0, 40):
        x = m**-c
        a, b = np.linalg.lstsq(np.c_[np.ones_like(m), x], e, rcond=None)[0]
        if b < 0:
            a, b = float(e.mean()), 0.0
        if a < 0:
            a, b = 0.0, float(max(0.0, (e @ x) / (x @ x)))
        squares = float(((a + b * x - e) ** 2).sum())
        if squares < best[0]:
            best = (squares, a, c)
    return best[1], best[2]


def learning_curve_statistics(X, y, C, full, rng):
    """1NN, 5NN, plug-in and disagreement statistics on subsamples and their limits for infinitely many examples."""
    n = len(y)
    curve, out = {}, {}
    for share, repeats in ((0.5, 2), (0.25, 2), (0.125, 3)):
        m = int(n * share)
        if m < 30:
            m = min(n, 30)
        values = []
        for _ in range(repeats):
            s = rng.choice(n, m, replace=False)
            if len(np.unique(y[s])) < 2:
                continue
            _, idx = nearest_neighbors(X[s], 10)
            values.append(neighborhood_statistics(y[s][idx], y[s], C, (1, 5), (10,), (10,)))
        if not values:
            values = [full]
        for key in CURVE_STATISTICS:
            curve[share, key] = float(np.mean([v[key] for v in values]))
            out[f"lc{int(share * 1000)}_{key}"] = curve[share, key]
    sizes = [n * 0.125, n * 0.25, n * 0.5, n]
    for key in CURVE_STATISTICS:
        errors = [curve[0.125, key], curve[0.25, key], curve[0.5, key], full[key]]
        limit, exponent = power_law_limit(sizes, errors)
        out[f"inf_{key}"] = limit
        if key == "err_1":
            out["lc_exp"] = exponent
            out["lc_slope"] = float(np.polyfit(np.log(sizes), np.log(np.maximum(errors, 1e-4)), 1)[0])
    return out


def geometry_statistics(dist, L, y):
    """Intrinsic dimension and ratio of the distances to the nearest example of the same and of another class."""
    n = len(y)
    out = {}
    log_dist = np.log(np.maximum(dist, 1e-12))
    for k in (10, 20):
        spacing = (log_dist[:, k - 1 : k] - log_dist[:, : k - 1]).sum(1) / (k - 1)
        out[f"id_mle_{k}"] = float(np.log(1.0 / max(np.mean(spacing), 1e-9)))
    ratio = log_dist[:, 1] - log_dist[:, 0]
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    out["id_twonn"] = float(np.log(len(ratio) / max(ratio.sum(), 1e-9))) if len(ratio) > 10 else 0.0
    same = L == y[:, None]
    beyond = dist[:, -1] * 1.5 + 1e-12  # distance used when a class does not occur among the neighbors
    to_same = np.where(same.any(1), dist[np.arange(n), same.argmax(1)], beyond)
    to_other = np.where((~same).any(1), dist[np.arange(n), (~same).argmax(1)], beyond)
    log_ratio = np.log(np.maximum(to_same, 1e-12)) - np.log(np.maximum(to_other, 1e-12))
    for q in (0.25, 0.5, 0.75, 0.9):
        out[f"mlr{int(q * 100)}"] = float(np.quantile(log_ratio, q))
    return out


def spanning_tree_statistics(dist, idx, y, C):
    """Minimum spanning tree of the symmetric graph of the 10 nearest neighbors."""
    n = len(y)
    k = min(10, dist.shape[1])
    rows = np.repeat(np.arange(n), k)
    weights = np.maximum(dist[:, :k].ravel(), 1e-9)
    G = coo_matrix((weights, (rows, idx[:, :k].ravel())), shape=(n, n)).tocsr()
    tree = minimum_spanning_tree(G.maximum(G.T)).tocoo()
    cross = float((y[tree.row] != y[tree.col]).sum() / max(len(tree.row), 1))
    return dict(mst_cross=cross, ghp_knn=ghp_bound(cross * (n - 1) / (2 * n), C))


def linear_model_statistics(X, y, C, rng, max_components=128):
    """Two-fold error and plug-in error of a linear discriminant with Ledoit-Wolf shrinkage."""
    X = np.asarray(X, np.float64)
    n, D = X.shape
    X = X - X.mean(0)
    if D > max_components:
        Vt = np.linalg.svd(X[rng.choice(n, min(n, 2000), replace=False)], full_matrices=False)[2]
        X = X @ Vt[:max_components].T
    sd = X.std(0)
    X = X[:, sd > 1e-10 * max(sd.max(), 1e-30)]
    if X.shape[1] == 0:
        e = float(1 - np.bincount(y).max() / n)
        return dict(lda_err=e, lda_plug=e)
    perm = rng.permutation(n)
    halves = (perm[: n // 2], perm[n // 2 :])
    errors, plug_in = [], []
    for a, b in (halves, halves[::-1]):
        Xa, ya = X[a], y[a]
        classes = np.unique(ya)
        M = np.stack([Xa[ya == c].mean(0) for c in classes])
        R = Xa - M[np.searchsorted(classes, ya)]
        S = R.T @ R / max(len(ya) - len(classes), 1)
        p = S.shape[0]
        scale = np.trace(S) / p
        R2 = R**2
        b2 = ((R2.T @ R2) / len(ya) - S**2).sum() / len(ya)
        d2 = ((S - scale * np.eye(p)) ** 2).sum()
        shrinkage = float(np.clip(b2 / max(d2, 1e-30), 0.0, 1.0))
        S = (1 - shrinkage) * S + shrinkage * scale * np.eye(p) + 1e-9 * scale * np.eye(p)
        W = np.linalg.solve(S, M.T)
        proportions = np.array([(ya == c).mean() for c in classes])
        scores = X[b] @ W - 0.5 * (M * W.T).sum(1)[None] + np.log(proportions)[None]
        scores -= scores.max(1, keepdims=True)
        P = np.exp(scores)
        P /= P.sum(1, keepdims=True)
        errors.append((classes[P.argmax(1)] != y[b]).mean())
        plug_in.append((1 - P.max(1)).mean())
    return dict(lda_err=float(np.mean(errors)), lda_plug=float(np.mean(plug_in)))


def distance_statistics(dist, L, y):
    """1NN error and disagreement among 10 neighbors within quartiles of the distance to the neighbors."""
    out = {}
    e1 = (L[:, 0] != y).astype(float)
    first = dist[:, 0]
    quartile = np.searchsorted(np.quantile(first, [0.25, 0.5, 0.75]), first, side="right")
    for j in range(4):
        members = quartile == j
        out[f"e1q{j + 1}"] = float(e1[members].mean()) if members.any() else float(e1.mean())
    k = min(10, L.shape[1])
    disagreement = 1 - (L[:, :k] == y[:, None]).mean(1)
    kth = dist[:, k - 1]
    low, high = np.quantile(kth, [0.25, 0.75])
    out["d10q1"] = float(disagreement[kth <= low].mean())
    out["d10q4"] = float(disagreement[kth >= high].mean())
    rank = np.argsort(np.argsort(first)) / max(len(first) - 1, 1)
    out["e1_dcorr"] = float(np.corrcoef(rank, e1)[0, 1]) if e1.std() > 0 else 0.0
    return out


def summary_statistics(X, y, C, seed=0):
    """Dictionary of the 86 statistics of inputs X (n x D) and labels y in 0, ..., C-1."""
    rng = np.random.default_rng(seed)
    X, y = np.asarray(X, np.float32), np.asarray(y, int)
    n = len(y)
    share = np.bincount(y, minlength=C) / n
    present = share[share > 0]
    T = dict(
        logn=np.log(n),
        C=C,
        logC=np.log(C),
        lognpc=np.log(n / C),
        prior_ent=float(-(present * np.log(present)).sum() / np.log(C)),
        prior_max=float(share.max()),
        prior_min=float(share.min()),
        emax=float(1 - share.max()),
    )
    dist, idx = nearest_neighbors(X, MAX_NEIGHBORS)
    L = y[idx]
    k_sqrt = int(np.clip(np.round(np.sqrt(n)), 3, MAX_NEIGHBORS))
    T.update(
        neighborhood_statistics(
            L, y, C, K_ERROR, K_PLUG_IN + (k_sqrt,), K_DISAGREEMENT, k_agreement=(10, 40), k_pairs=(10, 40)
        )
    )
    T["plug_sqrt"] = T[f"plug_{k_sqrt}"]
    if k_sqrt not in K_PLUG_IN:
        del T[f"plug_{k_sqrt}"]
    T.update(learning_curve_statistics(X, y, C, T, rng))
    T.update(geometry_statistics(dist, L, y))
    T.update(spanning_tree_statistics(dist, idx, y, C))
    T.update(linear_model_statistics(X, y, C, rng))
    T.update(distance_statistics(dist, L, y))
    T["ch_1nn"] = float(cover_hart(T["err_1"], C))
    T["ch_inf"] = float(cover_hart(T["inf_err_1"], C))
    T["err_bestk"] = float(min(T[f"err_{k}"] for k in K_ERROR))
    return T
