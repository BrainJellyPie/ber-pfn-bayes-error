"""Further classical estimators of the Bayes error.

From the summary statistics:
  Cover-Hart estimates from the 1NN error of the examples with the closest neighbors and from the kNN errors, k = 3 to 21;
  the limit of e(m) = e_inf + b m^(-2/d) with the estimated intrinsic dimension d;
  a weighted mean of plug-in errors at several k whose weights cancel the leading bias terms (k/n)^(i/d)
From the inputs (semi-synthetic datasets with 2,000 examples and CIFAR-10H):
  Cover-Hart estimates after a projection on 16, 32 or 64 principal components, whitening and a discriminant projection,
  and the smallest of these values; limits of the learning curves of a logistic regression and a support vector machine;
  plug-in error of temperature-scaled extremely randomized trees

usage: python classical_estimators.py
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from benchmark_tools import bayes_error, draw_labels, save, softmax, with_bayes_error
from dataset_statistics import cover_hart, nearest_neighbors
from large_tables import learning_curve_limit
from pools import REPRESENTATIONS, build_pool
from real_benchmarks import dataset_seed, semi_synthetic_conditions
from reference_estimators import fitted_temperature, folds

QUARTER, HALF, DIMENSION = "Cover-Hart, closest quarter", "Cover-Hart, closest half", "dimension-based limit"


def dimension_based_limit(T, C):
    d = np.clip(np.exp(T["id_mle_20"].to_numpy(float)), 1, 100)
    share = np.array([0.125, 0.25, 0.5, 1.0])
    curves = T[["lc125_err_1", "lc250_err_1", "lc500_err_1", "err_1"]].to_numpy(float)
    limits = []
    for di, e in zip(d, curves):
        x = share ** (-2 / di)
        slope = max(np.polyfit(x, e, 1)[0], 0.0)
        limits.append(np.clip(e.mean() - slope * x.mean(), 0, 1))
    return cover_hart(limits, C)


def plug_in_ensemble(T):
    d = np.clip(np.exp(T["id_mle_20"].to_numpy(float)), 1, 100)
    ks = np.array([5, 10, 20, 40, 63])
    out = []
    for di, n, g, limit in zip(d, np.exp(T["logn"]), T[[f"plug_{k}" for k in ks]].to_numpy(float), T["emax"]):
        terms = int(min(np.ceil(di), 3))
        A = np.stack([np.ones(5)] + [(ks / n) ** (i / di) for i in range(1, terms + 1)])
        weights = np.linalg.pinv(A) @ np.eye(terms + 1)[0]
        out.append(np.clip(weights @ g, 0, limit))
    return np.array(out)


def from_statistics(T):
    """Estimates that need only the summary statistics (one row per dataset)."""
    C = T["C"].to_numpy(float)
    out = {QUARTER: cover_hart(T["e1q1"], C), HALF: cover_hart((T["e1q1"] + T["e1q2"]) / 2, C)}
    for k in (3, 5, 7, 11, 15, 21):
        out[f"Cover-Hart of the {k}NN error"] = cover_hart(T[f"err_{k}"], C)
    out[DIMENSION] = dimension_based_limit(T, C)
    out["plug-in ensemble"] = plug_in_ensemble(T)
    return pd.DataFrame(out, index=T.index)


def cover_hart_of(X, y, C):
    _, idx = nearest_neighbors(np.asarray(X, np.float32), 1)
    return float(cover_hart((y[idx[:, 0]] != y).mean(), C))


def after_projections(X, y, C, halves):
    """Cover-Hart estimates in transformed representations."""
    U = PCA(min(64, X.shape[1], len(y) - 1), random_state=0).fit_transform(X)
    U = U[:, U.std(0) > 1e-8 * U.std(0).max()]
    out = {f"Cover-Hart, {k} components": cover_hart_of(U[:, :k], y, C) for k in (16, 32, 64)}
    out["Cover-Hart, whitened"] = cover_hart_of(U / U.std(0), y, C)
    errors = []
    for a, b in (halves, halves[::-1]):  # projection fitted on one half, neighbors within the other half
        Z = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(U[a], y[a]).transform(U[b])
        _, idx = nearest_neighbors(np.asarray(Z, np.float32), 1)
        errors.append(float((y[b][idx[:, 0]] != y[b]).mean()))
    out["Cover-Hart, discriminant projection"] = float(cover_hart(np.mean(errors), C))
    out["Cover-Hart, smallest of all"] = min([cover_hart_of(X, y, C), *out.values()])
    return out


def learning_curve_limits(X, y, perm):
    """Limits of the learning curves of two classifiers, tested on one quarter of the data."""
    Z = StandardScaler().fit_transform(X)
    Z = PCA(100, random_state=0).fit_transform(Z) if X.shape[1] > 100 else Z
    test, train = perm[: len(y) // 4], perm[len(y) // 4 :]
    sizes = [len(train) // 8, len(train) // 4, len(train) // 2, len(train)]
    models = {
        "logistic regression limit": lambda: LogisticRegression(max_iter=300),
        "support vector machine limit": lambda: SVC(C=3.0),
    }
    out = {}
    for name, model in models.items():
        curve = []
        for m in sizes:
            subsets = [train[j * m : (j + 1) * m] for j in range(min(2, len(train) // m))]
            subsets = [s for s in subsets if len(np.unique(y[s])) > 1]
            errors = [float((model().fit(Z[s], y[s]).predict(Z[test]) != y[test]).mean()) for s in subsets]
            curve.append(np.mean(errors) if errors else np.nan)
        complete = np.isfinite(curve).all()
        out[name] = learning_curve_limit(sizes, curve) if complete else float(np.nanmin(curve))
    return out


def calibrated_trees(X, y, C):
    """Plug-in error of cross-validated tree probabilities after temperature scaling."""
    P = np.full((len(y), C), 1e-6)
    for a, b in folds(X, y, C):
        trees = ExtraTreesClassifier(200, min_samples_leaf=3, random_state=0).fit(X[a], y[a])
        P[np.ix_(b, trees.classes_)] += trees.predict_proba(X[b])
    L = np.log(P)
    return bayes_error(softmax(L / fitted_temperature(L, y)))


def from_inputs(X, y, C, seed):
    """Estimates that need the inputs of a dataset."""
    X, n = X.astype(np.float64), len(y)
    perm = np.random.default_rng(seed).permutation(n)
    out = after_projections(X, y, C, (perm[: n // 2], perm[n // 2 :]))
    out.update(learning_curve_limits(X, y, perm))
    out["calibrated tree ensemble"] = calibrated_trees(X, y, C)
    return out


def datasets():
    """Inputs, labels and descriptions of the semi-synthetic datasets with 2,000 examples and of CIFAR-10H."""
    for rep in REPRESENTATIONS:
        pool = build_pool(rep)
        for c in semi_synthetic_conditions(rep, pool):
            if c["n"] == 2000:
                yield pool, with_bayes_error(pool[c["teacher"]], c["target"], steps=60)[1], dict(
                    c, group="semi-synthetic"
                )
    for rep in ("c10_clip", "c10_rn18"):
        pool = build_pool(rep)
        for n in (1000, 2000, 4000):
            for r in range(4):
                seed = dataset_seed("cifar10h", rep, n, r)
                yield pool, pool["human"], dict(group="CIFAR-10H", rep=rep, n=n, r=r, seed=seed)


if __name__ == "__main__":
    rows = []
    for pool, P, c in datasets():
        rng = np.random.default_rng(c["seed"])
        idx = rng.choice(len(P), c["n"], replace=False)
        y = draw_labels(rng, P[idx])
        rows.append(dict(c, ber=bayes_error(P), estimates=from_inputs(pool["X"][idx], y, P.shape[1], c["seed"])))
    save("classical_estimators", rows)
