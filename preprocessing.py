"""Transformations of the inputs that keep the Bayes error: standardization, square root, projection, noise features.

usage: python preprocessing.py
"""

import numpy as np
from sklearn.decomposition import PCA

from benchmark_tools import draw_labels, evaluate, save, seed_of, with_bayes_error
from pools import REPRESENTATIONS, build_pool


def transformations(X, rng):
    D, sd = X.shape[1], X.std(0)
    yield "original", X
    yield "standardized", (X - X.mean(0)) / np.where(sd == 0, 1, sd)
    yield "square root", np.sign(X) * np.sqrt(np.abs(X))
    yield "projection", PCA(min(50, max(D // 2, 2)), random_state=0).fit_transform(X)
    for share in (0.25, 1.0):
        k = min(256, max(1, int(share * D)))
        yield f"noise {share:.0%}", np.c_[X, sd.mean() * rng.standard_normal((len(X), k))]


if __name__ == "__main__":
    rows = []
    for rep in REPRESENTATIONS:
        pool = build_pool(rep)
        C = int(pool["C"])
        for target in (0.01, 0.07, 0.25):
            seed = seed_of("preprocessing", rep, target)
            rng = np.random.default_rng(seed)
            ber, P = with_bayes_error(pool["mlp"], target)
            idx = rng.choice(len(pool["y"]), 2000, replace=False)
            y = draw_labels(rng, P[idx])
            for name, X in transformations(pool["X"][idx].astype(np.float64), rng):
                row = dict(rep=rep, target=target, ber=ber, transformation=name, n=2000, C=C, seed=seed)
                rows.append(row | evaluate(X.astype(np.float32), y, C, seed, slow=False))
    save("preprocessing", rows)
