"""Semi-synthetic datasets with 32,000 examples of MNIST, Fashion-MNIST and Covertype.

BER-PFN receives disjoint subsamples of 4,000 examples, and the 1NN error is computed for 4,000 to 32,000 examples.

usage: python larger_datasets.py
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from benchmark_tools import draw_labels, save, seed_of, with_bayes_error
from dataset_statistics import summary_statistics
from pools import covertype, hidden_layer_scores, parts


def error_1nn(X, y):
    """Leave-one-out error of the 1NN classifier."""
    n = len(y)
    model = NearestNeighbors(n_neighbors=2, algorithm="brute").fit(X)
    idx = np.concatenate([model.kneighbors(X[i : i + 4000], return_distance=False) for i in range(0, n, 4000)])
    return float((y[np.where(idx[:, 0] == np.arange(n), idx[:, 1], idx[:, 0])] != y).mean())


def large_pool(rep):
    """Teacher part and a pool with at least 60,000 examples."""
    if rep != "covtype":  # teachers on the test images, pool of the training images
        Xt, yt, X, _ = parts(rep)
        return Xt, yt, X
    _, _, Xt, yt = parts(rep)
    A = covertype()
    q = np.random.default_rng(0).permutation(len(A))
    sample = A[q[:20000], :-1].astype(np.float64)
    sd = sample.std(0)
    sd[sd == 0] = 1
    return Xt, yt, ((A[q[20000:120000], :-1] - sample.mean(0)) / sd).astype(np.float32)


if __name__ == "__main__":
    rows = []
    for rep in ("mnist", "fashion", "covtype"):
        Xt, yt, pool = large_pool(rep)
        C = int(yt.max() + 1)
        scaler = StandardScaler().fit(Xt)
        Zt, Z = scaler.transform(Xt), scaler.transform(pool)
        linear = LogisticRegression(max_iter=1000).fit(Zt, yt)
        network = MLPClassifier((256,), early_stopping=True, max_iter=200, random_state=0).fit(Zt, yt)
        for teacher, L in dict(lin=linear.decision_function(Z), mlp=hidden_layer_scores(network, Z)).items():
            for target in (0.03, 0.07, 0.25):
                seed = seed_of("larger_datasets", rep, teacher, target)
                rng = np.random.default_rng(seed)
                ber, P = with_bayes_error(L, target)
                idx = rng.choice(len(pool), 32000, replace=False)
                X, y = pool[idx], draw_labels(rng, P[idx])
                blocks = [slice(i * 4000, (i + 1) * 4000) for i in range(8)]
                statistics = [summary_statistics(X[b], y[b], C, seed=seed + i) for i, b in enumerate(blocks)]
                errors = {n: error_1nn(X[:n], y[:n]) for n in (4000, 8000, 16000, 32000)}
                row = dict(rep=rep, teacher=teacher, target=target, ber=ber, C=C)
                rows.append(row | dict(statistics=statistics, errors_1nn=errors))
    save("larger_datasets", rows)
