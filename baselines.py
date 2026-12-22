"""Classical estimators of the Bayes error used for comparison.

The estimators in FROM_STATISTICS are read from the summary statistics; the slower estimators are computed from the
data.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler

from dataset_statistics import ghp_bound

FROM_STATISTICS = {
    "1NN Cover-Hart": "ch_1nn",
    "5NN error": "err_5",
    "kNN error at the best k": "err_bestk",
    "DE-kNN plug-in": "plug_sqrt",
    "1NN extrapolated": "ch_inf",
    "LDA plug-in": "lda_plug",
}
FROM_DATA = ["GHP bound", "KDE plug-in", "LR error", "LR soft labels"]


def spanning_tree_edges(X):
    """Euclidean minimum spanning tree of all examples (Prim's algorithm)."""
    D = pairwise_distances(np.asarray(X, np.float64), n_jobs=1)
    n = len(D)
    best = D[0].copy()
    best[0] = np.inf
    parent = np.zeros(n, int)
    in_tree = np.zeros(n, bool)
    in_tree[0] = True
    rows, cols = [], []
    for _ in range(n - 1):
        j = int(np.argmin(best))
        rows.append(parent[j])
        cols.append(j)
        in_tree[j] = True
        best[j] = np.inf
        closer = (D[j] < best) & ~in_tree
        best[closer] = D[j][closer]
        parent[closer] = j
    return np.array(rows), np.array(cols)


def ghp(X, y, C):
    """Generalized Henze-Penrose bound from the Euclidean minimum spanning tree."""
    a, b = spanning_tree_edges(X)
    return ghp_bound((y[a] != y[b]).sum() / (2 * len(y)), C)


def kde_plug_in(X, y, C, seed):
    """Plug-in error of Gaussian kernel density estimates on at most 8 principal components, fitted on one half."""
    n = len(y)
    Z = PCA(8, random_state=0).fit_transform(X) if X.shape[1] > 8 else X
    bandwidth = n ** (-1.0 / (Z.shape[1] + 4)) * Z.std(0).mean()
    perm = np.random.default_rng(seed).permutation(n)
    a, b = perm[: n // 2], perm[n // 2 :]
    L = np.full((len(b), C), -np.inf)
    for c in range(C):
        members = a[y[a] == c]
        if len(members) > 1:
            density = KernelDensity(bandwidth=bandwidth).fit(Z[members])
            L[:, c] = density.score_samples(Z[b]) + np.log(len(members) / len(a))
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    return float((1 - P.max(1)).mean())


def logistic_regression(X, y, seed):
    """Cross-validated error and plug-in error of a logistic regression on at most 100 principal components."""
    Z = PCA(100, random_state=0).fit_transform(X) if X.shape[1] > 100 else X
    split = KFold if np.unique(y, return_counts=True)[1].max() < 3 else StratifiedKFold
    folds = split(3, shuffle=True, random_state=seed)
    try:
        P = cross_val_predict(LogisticRegression(max_iter=300), Z, y, cv=folds, method="predict_proba")
    except ValueError:  # a training fold with a single class
        return np.nan, np.nan
    return float((np.unique(y)[P.argmax(1)] != y).mean()), float((1 - P.max(1)).mean())


def estimates_from_data(X, y, C, seed=0):
    """The four estimators that need the inputs."""
    X = np.asarray(X, np.float64)
    Z = np.nan_to_num(StandardScaler().fit_transform(X))
    error, soft = logistic_regression(Z, y, seed)
    return dict(zip(FROM_DATA, (ghp(X, y, C), kde_plug_in(Z, y, C, seed), error, soft)))
