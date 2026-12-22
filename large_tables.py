"""Estimates from 4,000 examples of seven large tables and classifiers trained on up to three million examples.

BER-PFN receives five samples of 4,000 examples of each table. Gradient-boosted trees and a network are trained on
4,000, 16,000, 64,000, 256,000 and all examples (at most one million); the classifier with the lower validation
error is tested on separate examples. For HIGGS, the trees are also trained on up to three million examples of the
complete file.

usage: python large_tables.py {tables,higgs}
"""

import gzip
import json
import os
import pickle
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.neural_network import MLPClassifier

import paths
import scientific_tables
from benchmark_tools import evaluate, seed_of
from chosen_bayes_errors import LARGE_TABLES


def boosted_trees(X, y, X_validation, y_validation, C):
    """Prediction function of gradient-boosted trees with early stopping."""
    params = dict(
        objective="binary" if C == 2 else "multiclass",
        learning_rate=0.1,
        num_leaves=63,
        min_data_in_leaf=20,
        feature_fraction=0.6,
        bagging_fraction=0.8,
        bagging_freq=1,
        verbose=-1,
        num_threads=1,
        seed=0,
    )
    if C > 2:
        params["num_class"] = C
    model = lgb.train(
        params,
        lgb.Dataset(X, y),
        1000 if C == 2 else 400,
        valid_sets=[lgb.Dataset(X_validation, y_validation)],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    if C == 2:
        return lambda Z: (model.predict(Z) > 0.5).astype(int)
    return lambda Z: model.predict(Z).argmax(1)


def neural_network(X, y):
    model = MLPClassifier(
        (256, 256), early_stopping=True, n_iter_no_change=5, max_iter=60, batch_size=256, random_state=0
    )
    return model.fit(X, y).predict


def test_error(X, y, X_test, y_test, C, network=True):
    """Test error of the classifier with the lower error on 10% of the training examples."""
    k = max(len(y) // 10, 200)
    models = {"trees": boosted_trees(X[k:], y[k:], X[:k], y[:k], C)}
    if network:
        models["network"] = neural_network(X[k:], y[k:])
    validation = {name: float((f(X[:k]) != y[:k]).mean()) for name, f in models.items()}
    best = min(validation, key=validation.get)
    return dict(best=best, error=float((models[best](X_test) != y_test).mean()))


def learning_curve_limit(sizes, errors):
    """Limit of the power law e(n) = a + b n^-c fitted to a learning curve."""
    n, e = np.asarray(sizes, float), np.asarray(errors, float)
    fit = least_squares(
        lambda w: w[0] + w[1] * (n / n[0]) ** (-w[2]) - e,
        [e[-1] * 0.8, max(e[0] - e[-1], 1e-3), 0.5],
        bounds=([0, 0, 0.05], [1, 1, 2]),
    )
    return float(fit.x[0])


def table(name):
    """Samples of 4,000 examples with short learning curves, and the learning curve of the whole table."""
    X, y = scientific_tables.load(name)
    C, held_out = int(y.max() + 1), min(20000, len(y) // 5)
    X_test, y_test, X, y = X[:held_out], y[:held_out], X[held_out:], y[held_out:]
    N = min(len(y), 1_000_000)
    samples = []
    for r in range(5):
        seed = seed_of("large_tables", name, r)
        idx = np.random.default_rng(seed).choice(N, 4000, replace=False)
        row = dict(rep=name, r=r, n=4000, C=C, seed=seed) | evaluate(X[idx], y[idx], C, seed, slow=False)
        sizes = (500, 1000, 2000, 4000)
        curve = [test_error(X[idx][:m], y[idx][:m], X_test, y_test, C)["error"] for m in sizes]
        samples.append(row | dict(error_4000=curve[-1], limit=learning_curve_limit(sizes, curve)))
    curve = {}
    for n in [m for m in (16000, 64000, 256000) if m < N] + [N]:
        curve[n] = test_error(X[:n], y[:n], X_test, y_test, C, network=n <= 256000 or N <= 330000)
        print(name, n, curve[n])
    return dict(rep=name, C=C, N=N, samples=samples, curve=curve)


def tables():
    for name in LARGE_TABLES:
        out = table(name)
        with open(os.path.join(paths.CLASSIFIERS, f"large_{name}.pkl"), "wb") as f:
            pickle.dump(out, f)


def higgs():
    """Trees trained on up to three million examples of the complete HIGGS file."""
    with gzip.open(os.path.join(paths.RAW, "higgs_head.gz"), "rt") as f:
        blocks = pd.read_csv(f, header=None, nrows=3_200_000, dtype=np.float32, chunksize=400_000)
        A = np.concatenate([b.to_numpy() for b in blocks])
    y, X = A[:, 0].astype(int), A[:, 1:]
    p = np.random.default_rng(0).permutation(len(y))
    test, train = p[:200_000], p[200_000:]
    errors = {}
    for n in (256_000, 1_000_000, 3_000_000):
        rows = np.sort(train[:n])[np.random.default_rng(1).permutation(n)]
        errors[n] = test_error(X[rows], y[rows], X[test], y[test], 2, network=False)["error"]
        print("higgs", n, errors[n])
    with open(os.path.join(paths.CLASSIFIERS, "higgs_complete.json"), "w") as f:
        json.dump(errors, f)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
