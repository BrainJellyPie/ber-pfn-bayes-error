"""Errors of classifiers on real labels with the largest available training sets.

A logistic regression, a network with 512 hidden units, 300 extremely randomized trees and, for at most 20,000
training examples, a support vector machine are compared on 10% of the training examples; the best one is tested on
examples of the pool that are not used for training.

usage: python classifiers.py      writes work/classifiers/<representation>.json
"""

import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import ExtraTreeClassifier

import paths
from benchmark_tools import unit_length
from pools import REPRESENTATIONS, covertype, parts


def tree_predictions(X, y, sets, trees=300):
    """Predictions of extremely randomized trees; the trees are not stored."""
    P = [0.0 for _ in sets]
    for i in range(trees):
        tree = ExtraTreeClassifier(max_features="sqrt", random_state=i).fit(X, y)
        P = [p + tree.predict_proba(Z) for p, Z in zip(P, sets)]
    return [tree.classes_[p.argmax(1)] for p in P]


def fit_and_test(X, y, X_test, y_test):
    """Test error of the classifier with the lowest validation error."""
    scaler = StandardScaler().fit(X)
    Z, Z_test = scaler.transform(X).astype(np.float32), scaler.transform(X_test).astype(np.float32)
    p = np.random.default_rng(1).permutation(len(y))
    validation, train = p[: len(y) // 10], p[len(y) // 10 :]
    models = {
        "logistic regression": LogisticRegression(max_iter=300 if len(y) <= 100000 else 60),
        "network": MLPClassifier((512,), early_stopping=True, max_iter=100, random_state=0),
    }
    if len(y) <= 20000:
        models["support vector machine"] = SVC(C=10.0, gamma="scale")
    sets = [Z[validation], Z_test]
    predictions = {}
    for name, model in models.items():
        model.fit(Z[train], y[train])
        predictions[name] = [model.predict(S) for S in sets]
    predictions["extremely randomized trees"] = tree_predictions(Z[train], y[train], sets)
    errors = {k: (float((v != y[validation]).mean()), float((t != y_test).mean())) for k, (v, t) in predictions.items()}
    best = min(errors, key=lambda k: errors[k][0])
    return dict(best=best, test=errors[best][1], n_train=len(y), errors={k: e[1] for k, e in errors.items()})


def splits(rep):
    """Training and test sets: the pool is the test set if further examples exist, otherwise its two halves in turn."""
    X, y, Xt, yt = parts(rep)
    if rep in ("mnist", "fashion"):
        return [(Xt, yt, X, y)]
    if rep == "covtype":
        A = covertype()
        q = np.random.default_rng(0).permutation(len(A))
        sample, rest = A[q[:20000], :-1].astype(np.float64), A[q[20000:]]
        sd = sample.std(0)
        sd[sd == 0] = 1
        more = ((rest[:, :-1] - sample.mean(0)) / sd).astype(np.float32), rest[:, -1].astype(int) - 1
    elif rep in ("c10_rn18", "c100_clip", "agnews"):
        d = np.load(os.path.join(paths.FEATURES, rep + "_more.npz"))
        more = unit_length(d["X"]), d["y"]
    else:
        p = np.random.default_rng(0).permutation(len(y))
        a, b = p[: len(y) // 2], p[len(y) // 2 :]
        return [(np.vstack([Xt, X[i]]), np.r_[yt, y[i]], X[j], y[j]) for i, j in ((a, b), (b, a))]
    return [(np.vstack([Xt, more[0]]), np.r_[yt, more[1]], X, y)]


if __name__ == "__main__":
    for rep in REPRESENTATIONS:
        folds = [fit_and_test(*split) for split in splits(rep)]
        out = dict(rep=rep, error=float(np.mean([f["test"] for f in folds])), n_train=folds[0]["n_train"], folds=folds)
        with open(os.path.join(paths.CLASSIFIERS, rep + ".json"), "w") as f:
            json.dump(out, f, indent=1)
        print(rep, round(out["error"], 4), "with", out["n_train"], "training examples")
