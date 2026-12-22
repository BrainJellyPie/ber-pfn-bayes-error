"""BER-PFN-base: a reduced form of BER-PFN with 23 statistics and a prior of noisy Gaussian mixtures.

The training uses 3,000 tasks with 2 to 10 classes and 2 to 20 dimensions and 4,200 tasks with 2 to 30 classes and 2
to 50 dimensions.

usage: python berpfn_base.py      writes work/models/berpfn_base.pkl
"""

import os
import pickle

import numpy as np
from lightgbm import LGBMRegressor
from scipy.special import logsumexp
from sklearn.neighbors import NearestNeighbors

import paths
from dataset_statistics import cover_hart

FILE = os.path.join(paths.MODELS, "berpfn_base.pkl")
K_ERROR = (1, 3, 5, 9, 15, 25, 51)
_model = None


def neighbor_counts(X, y, C, k_max=51):
    """Label counts among the 1 to k_max nearest neighbors, one-hot labels of the neighbors and distances."""
    k = min(k_max, len(y) - 1)
    dist, idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    labels = y[idx[:, 1:]][:, :, None] == np.arange(C)[None, None, :]
    return np.cumsum(labels, axis=1), labels, np.maximum(dist[:, 1:], 1e-12)


def knn_errors(counts, labels, y, ks):
    """Leave-one-out errors of the majority vote; ties are decided by the nearest neighbor."""
    errors = []
    for k in ks:
        votes = counts[:, min(k, counts.shape[1]) - 1, :] + 1e-3 * labels[:, 0, :]
        errors.append(float((votes.argmax(1) != y).mean()))
    return errors


def statistics(X, y, C, seed=0):
    """The 23 statistics; the last one is the Cover-Hart estimate."""
    rng = np.random.default_rng(seed)
    n = len(y)
    counts, labels, dist = neighbor_counts(X, y, C)
    k_max = counts.shape[1]
    errors = knn_errors(counts, labels, y, K_ERROR)
    share = np.bincount(y, minlength=C) / n
    present = share[share > 0]
    out = [np.log(n), C, float(-(present * np.log(present)).sum() / np.log(C)), share.max()] + errors
    for k in (10, 25, 50):  # plug-in error
        k = min(k, k_max)
        out.append(float((1 - (counts[:, k - 1, :] / k).max(1)).mean()))
    for k in (10, 25):  # disagreement
        k = min(k, k_max)
        out.append(float(1 - (counts[:, k - 1, :][np.arange(n), y] / k).mean()))
    for part in (0.5, 0.25):  # 1NN and 5NN errors on subsamples
        values = []
        for _ in range(2):
            s = rng.choice(n, int(n * part), replace=False)
            c, l, _ = neighbor_counts(X[s], y[s], C, k_max=5)
            values.append(knn_errors(c, l, y[s], (1, 5)))
        out += [float(v) for v in np.mean(values, axis=0)]
    log_dist = np.log(dist)
    for k in (8, 32):  # intrinsic dimension
        k = min(k, k_max)
        spacing = (log_dist[:, k - 1 : k] - log_dist[:, : k - 1]).mean(1).mean()
        out.append(float(np.log(1 / max(spacing, 1e-9))))
    return np.array(out + [cover_hart(errors[0], C)], dtype=float)


def inputs(F):
    """Statistics with their differences to the Cover-Hart estimate, and the Cover-Hart estimate."""
    F = np.atleast_2d(F)
    ch = F[:, 22]
    return np.c_[F, F[:, 4:14] - ch[:, None]], ch


def estimate(X, y, C, seed=0):
    """Estimate of the Bayes error of one dataset."""
    global _model
    if _model is None:
        with open(FILE, "rb") as f:
            _model = pickle.load(f)
    Z, ch = inputs(statistics(np.asarray(X, np.float64), np.asarray(y, int), C, seed=seed))
    return float(np.clip(ch + _model.predict(Z), 0, 1)[0])


def observe(rng, Z):
    """Observed inputs: scaled latent features with sine, product or noise features and a random rotation."""
    n, d = Z.shape
    blocks = [Z * np.exp(rng.uniform(-0.5, 0.5, d))]
    kind = rng.choice(["none", "sine", "product"])
    if kind == "sine":
        k = int(rng.integers(1, d + 2))
        W = rng.standard_normal((d, k)) * np.exp(rng.uniform(np.log(0.3), np.log(2.0))) / np.sqrt(min(d, 4))
        W = W * (rng.random((d, k)) < min(1.0, 4.0 / d))
        blocks.append(np.exp(rng.uniform(np.log(0.1), np.log(1.0))) * np.sin(Z @ W + rng.uniform(0, 6.28, k)))
    elif kind == "product":
        k = int(rng.integers(1, d + 2))
        i, j = rng.integers(0, d, k), rng.integers(0, d, k)
        blocks.append(rng.uniform(0.1, 0.6) * Z[:, i] * Z[:, j])
    if rng.random() < 0.3:
        blocks.append(rng.standard_normal((n, int(rng.integers(1, d + 1)))) * rng.uniform(0.1, 1.0))
    X = np.concatenate(blocks, axis=1)
    Q, _ = np.linalg.qr(rng.standard_normal((X.shape[1], X.shape[1])))
    return X @ Q


def sample_task(rng, C=None, d=None):
    """Inputs, labels, Bayes error and number of classes of a Gaussian mixture task."""
    if C is None:
        C = int(rng.integers(2, 11))
    if d is None:
        d = int(rng.integers(2, 21))
    n = int(np.exp(rng.uniform(np.log(400), np.log(3000))))
    rho = 0.0 if rng.random() < 0.5 else rng.uniform(0, 0.5)
    pri = rng.dirichlet(np.ones(C) * rng.choice([1.0, 5.0, 50.0]))
    pri = np.maximum(pri, 0.02)
    pri /= pri.sum()
    separation = np.exp(rng.uniform(np.log(0.7), np.log(10.0)))
    components = []
    for _ in range(C):
        m = int(rng.integers(1, 4))
        mu = rng.standard_normal((m, d)) * separation / np.sqrt(d)
        if rng.random() < 0.5:
            sd = np.exp(rng.uniform(-0.5, 0.5, (m, d)))
        else:
            sd = np.exp(rng.uniform(-0.5, 0.5, (m, 1))) * np.ones((m, d))
        components.append((mu, sd, rng.dirichlet(np.ones(m) * 2)))

    def sample(m):
        y = rng.choice(C, m, p=pri)
        Z = np.zeros((m, d))
        for c, (mu, sd, w) in enumerate(components):
            rows = np.where(y == c)[0]
            k = rng.choice(len(w), len(rows), p=w)
            Z[rows] = mu[k] + sd[k] * rng.standard_normal((len(rows), d))
        return Z, y

    def posterior(Z):
        L = np.zeros((len(Z), C))
        for c, (mu, sd, w) in enumerate(components):
            u = (Z[:, None, :] - mu[None]) / sd[None]
            density = (-0.5 * u**2).sum(-1) - np.log(sd).sum(-1)[None] + np.log(w)[None]
            L[:, c] = logsumexp(density, axis=1) + np.log(pri[c])
        return np.exp(L - logsumexp(L, axis=1, keepdims=True))

    def add_noise(y, P):
        """Change each label with probability rho; returns the labels and the new class probabilities."""
        if rho > 0:
            changed = rng.random(len(y)) < rho
            y = y.copy()
            y[changed] = (y[changed] + rng.integers(1, C, changed.sum())) % C
        return y, (1 - rho) * P + rho * (1 - P) / (C - 1)

    Z, y = sample(8000)
    _, P = add_noise(y, posterior(Z))
    ber = float((1 - P.max(1)).mean())
    Z, y = sample(n)
    y, _ = add_noise(y, posterior(Z))
    return observe(rng, Z), y, ber, C


def training_tasks():
    """Statistics and Bayes errors of the two sets of tasks."""
    streams = [(np.random.default_rng(7000 + i), 250, False) for i in range(12)]
    streams.append((np.random.default_rng(61000), 5000, True))
    F, B = [], []
    for rng, count, larger in streams:
        for _ in range(count):
            size = dict(C=int(rng.integers(2, 31)), d=int(rng.integers(2, 51))) if larger else {}
            X, y, ber, C = sample_task(rng, **size)
            if len(np.unique(y)) > 1:
                F.append(statistics(X, y, C, seed=int(rng.integers(1 << 30))))
                B.append(ber)
    return np.array(F)[:-800], np.array(B)[:-800]  # the last 800 tasks are not used


if __name__ == "__main__":
    F, B = training_tasks()
    Z, ch = inputs(F)
    model = LGBMRegressor(
        n_estimators=1500,
        learning_rate=0.02,
        num_leaves=15,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        min_child_samples=10,
        verbose=-1,
        n_jobs=1,
    )
    with open(FILE, "wb") as f:
        pickle.dump(model.fit(Z, B - ch), f)
    print("BER-PFN-base:", len(B), "training tasks")
