"""Simple estimators for comparison with BER-PFN.

  calibrated  plug-in error of cross-validated logistic-regression probabilities after temperature scaling
              (semi-synthetic datasets with 2,000 examples)
  linear      ridge regression on the inputs of BER-PFN and a linear correction w a + b of the Cover-Hart estimate a
  recalibrated  correctors that receive only the Cover-Hart estimate and the size and class statistics, with or without
              the geometry statistics, trained like BER-PFN with five seeds

usage: python reference_estimators.py {calibrated,linear,recalibrated}      writes results/reference_<name>.json
"""

import json
import os
import sys

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import paths
from benchmark_tools import (
    TEST,
    TRAINING,
    VALIDATION,
    bayes_error,
    draw_labels,
    load,
    load_tasks,
    softmax,
    with_bayes_error,
)
from berpfn import BERPFN, GROUPS, ONE_MODEL, inputs, statistics_table
from pools import REPRESENTATIONS, build_pool
from real_benchmarks import semi_synthetic_conditions


def folds(X, y, C):
    """Three folds; classes with fewer than three examples are not stratified."""
    frequent = np.bincount(y, minlength=C)[y] >= 3
    return StratifiedKFold(3, shuffle=True, random_state=0).split(X, np.where(frequent, y, 0))


def fitted_temperature(L, y):
    """Temperature that minimizes the log loss of the scores L."""

    def loss(u):
        return -np.log(np.maximum(softmax(L / np.exp(u))[np.arange(len(y)), y], 1e-12)).mean()

    return np.exp(minimize_scalar(loss, bounds=(-3, 4), method="bounded").x)


def cross_validated_scores(X, y, C):
    Z = StandardScaler().fit_transform(X)
    Z = PCA(100, random_state=0).fit_transform(Z) if Z.shape[1] > 100 else Z
    L = np.full((len(y), C), -30.0)
    for a, b in folds(Z, y, C):
        model = LogisticRegression(max_iter=300).fit(Z[a], y[a])
        d = model.decision_function(Z[b])
        L[np.ix_(b, model.classes_)] = np.c_[-d, d] / 2 if d.ndim == 1 else d
    return L


def calibrated():
    errors = []
    for rep in REPRESENTATIONS:
        pool = build_pool(rep)
        for c in semi_synthetic_conditions(rep, pool):
            if c["n"] != 2000:
                continue
            rng = np.random.default_rng(c["seed"])
            idx = rng.choice(len(pool["y"]), 2000, replace=False)
            P = with_bayes_error(pool[c["teacher"]], c["target"], steps=60)[1]
            y = draw_labels(rng, P[idx])
            L = cross_validated_scores(pool["X"][idx], y, P.shape[1])
            estimates = bayes_error(softmax(L / fitted_temperature(L, y))), bayes_error(softmax(L))
            errors.append([100 * abs(e - c["target"]) for e in estimates])
    return dict(zip(("calibrated", "uncalibrated"), np.mean(errors, axis=0)), datasets=len(errors))


def benchmark_error(name, estimate, rows):
    """Mean absolute error, or mean distance to the Bayes-error range on the label-noise benchmark, x 100."""
    if name == "label_noise":
        low, high = (np.array([r[k] for r in rows]) for k in ("low", "high"))
        return float(100 * np.maximum(np.maximum(low - estimate, estimate - high), 0).mean())
    return float(100 * np.abs(estimate - np.array([r["ber"] for r in rows])).mean())


def benchmarks():
    names = ("semi_synthetic", "cifar10h", "label_noise")
    return dict(synthetic=load_tasks(*TEST)[2]) | {name: load(name) for name in names}


def linear():
    (T, ber, _), (T_val, ber_val, _) = load_tasks(*TRAINING), load_tasks(*VALIDATION)
    X, a, limit = inputs(T)
    X = X.replace([np.inf, -np.inf], np.nan)
    median = X.median()

    def scaled_inputs(X):
        X = X[median.index].replace([np.inf, -np.inf], np.nan).fillna(median)
        return scaler.transform(np.clip(X.to_numpy(), -1e6, 1e6))

    scaler = StandardScaler().fit(np.clip(X.fillna(median).to_numpy(), -1e6, 1e6))
    X_val, a_val, limit_val = inputs(T_val)
    second_half = slice(len(ber_val) // 2, None)

    def validation_error(model):
        estimate = np.clip(a_val + limit_val * model.predict(scaled_inputs(X_val)), 0, limit_val)
        return np.abs(estimate - ber_val)[second_half].mean()

    target = (ber - a) / limit
    ridge = min((Ridge(alpha=v).fit(scaled_inputs(X), target) for v in 10.0 ** np.arange(-2, 6)), key=validation_error)

    def loss(w):
        return np.abs(np.clip(w[0] * a + w[1], 0, limit) - ber).mean()

    w = minimize(loss, [0.95, 0.0], method="Nelder-Mead").x
    out = dict(linear_correction=[float(v) for v in w])
    for name, rows in benchmarks().items():
        X, a_new, limit_new = inputs(statistics_table(rows))
        estimates = {
            "ridge regression": np.clip(a_new + limit_new * ridge.predict(scaled_inputs(X)), 0, limit_new),
            "linear correction": np.clip(w[0] * a_new + w[1], 0, limit_new),
            "1NN Cover-Hart": a_new,
        }
        out[name] = {k: benchmark_error(name, e, rows) for k, e in estimates.items()}
    return out


def recalibrated():
    (T, ber, _), (T_val, ber_val, _) = load_tasks(*TRAINING), load_tasks(*VALIDATION)
    stop = len(ber_val) // 2
    variants = {
        "recalibrated Cover-Hart": tuple(GROUPS),
        "recalibrated Cover-Hart with geometry": tuple(g for g in GROUPS if g != "geometry"),
    }
    data = {name: (statistics_table(rows), rows) for name, rows in benchmarks().items()}
    out = {name: {} for name in data}
    for variant, without in variants.items():
        errors = {name: [] for name in data}
        for seed in range(5):
            model = BERPFN(seeds=(seed,), without=without, **ONE_MODEL).fit(T, ber, T_val[:stop], ber_val[:stop])
            for name, (S, rows) in data.items():
                errors[name].append(benchmark_error(name, model.predict(S), rows))
        for name, e in errors.items():
            out[name][variant] = e
    return out


if __name__ == "__main__":
    out = globals()[sys.argv[1]]()
    with open(os.path.join(paths.RESULTS, f"reference_{sys.argv[1]}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
