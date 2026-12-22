"""Learning curves of classifiers on real labels.

The training examples come from the teacher part and one half of the pool, and the other half of the pool is the
test set; the roles of the halves are then exchanged. A logistic regression, whose regularization is chosen on a
hold-out set, and a one-hidden-layer network are compared, and a power law e(m) = e_inf + b m^-g is fitted to the
lower error.

usage: python learning_curves.py      writes results/learning_curves.json
"""

import json
import os

import numpy as np
from scipy.optimize import curve_fit
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import paths
from pools import parts


def logistic_regression(X, y, rng):
    p = rng.permutation(len(y))
    held_out, train = p[: len(y) // 5], p[len(y) // 5 :]

    def error(C):
        model = LogisticRegression(C=C, max_iter=500).fit(X[train], y[train])
        return (model.predict(X[held_out]) != y[held_out]).mean()

    return LogisticRegression(C=min((0.3, 3.0, 30.0), key=error), max_iter=500).fit(X, y)


def test_errors(X, y, X_test, y_test, m):
    """Test errors of both classifiers after training on m random examples."""
    rng = np.random.default_rng(m)
    s = rng.permutation(len(y))[:m]
    scaler = StandardScaler().fit(X[s])
    Z, Z_test = scaler.transform(X[s]), scaler.transform(X_test)
    linear = logistic_regression(Z, y[s], rng)
    network = MLPClassifier((512,), early_stopping=True, max_iter=200, random_state=0).fit(Z, y[s])
    return [float((model.predict(Z_test) != y_test).mean()) for model in (linear, network)]


def limit(sizes, errors):
    """Limit of the fitted power law, or None if the fit does not converge."""
    try:
        w, _ = curve_fit(
            lambda m, e, b, g: e + b * np.power(m, -g),
            np.array(sizes, float),
            errors,
            p0=[errors[-1] * 0.8, 1.0, 0.5],
            bounds=([0, 0, 0.05], [1, 1e4, 2]),
            maxfev=20000,
        )
        return float(w[0])
    except RuntimeError:
        return None


if __name__ == "__main__":
    out = {}
    for rep in ("c10_clip", "c10_rn18", "c100_clip", "agnews"):
        X, y, Xt, yt = parts(rep)
        p = np.random.default_rng(0).permutation(len(y))
        halves = p[: len(y) // 2], p[len(y) // 2 :]
        largest = len(yt) + len(halves[0])
        sizes = [m for m in (1000, 2000, 4000, 8000) if m < largest] + [largest]
        folds = []
        for a, b in (halves, halves[::-1]):
            X_train, y_train = np.vstack([Xt, X[a]]), np.concatenate([yt, y[a]])
            folds.append([test_errors(X_train, y_train, X[b], y[b], m) for m in sizes])
        linear, network = np.mean(folds, axis=0).T
        best = np.minimum(linear, network)
        out[rep] = dict(sizes=sizes, logistic_regression=linear.tolist(), network=network.tolist(), best=best.tolist())
        out[rep]["limit"] = limit(sizes, best)
        print(rep, dict(zip(sizes, np.round(100 * best, 2))))
    with open(os.path.join(paths.RESULTS, "learning_curves.json"), "w") as f:
        json.dump(out, f, indent=1)
