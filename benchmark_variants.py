"""Variants of the semi-synthetic benchmark.

  noisy_teacher   teacher with a Bayes error of 3% and label noise, Bayes error 15, 25 or 40%
  other_teachers  random forest and vote of the 50 nearest neighbors as teachers
  two_classes     classes merged into two groups with a minority share of about 50, 30 or 10%
  class_noise     real labels with class-dependent label noise; the Bayes error lies in [low, high]

usage: python benchmark_variants.py {noisy_teacher,other_teachers,two_classes,class_noise}
"""

import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier

from benchmark_tools import (
    bayes_error,
    bisect,
    draw_labels,
    evaluate,
    sample_dataset,
    save,
    seed_of,
    softmax,
    with_bayes_error,
)
from pools import REPRESENTATIONS, build_pool, parts
from real_benchmarks import TARGETS, TEACHERS
from task_prior import transition


def class_dependent(rng, C):
    """Random class-dependent transitions without the unchanged labels."""
    S = transition(rng, C, "class-dependent")[0].copy()
    np.fill_diagonal(S, 0)
    return S


def noisy_teacher(rep, pool):
    C = int(pool["C"])
    for teacher in TEACHERS:
        P0 = with_bayes_error(pool[teacher], 0.03)[1]
        for noise in ("symmetric", "class-dependent"):
            for target in (0.15, 0.25, 0.40):
                for r in range(2):
                    seed = seed_of("noisy_teacher", rep, teacher, noise, target, r)
                    rng = np.random.default_rng(seed)
                    if noise == "symmetric":
                        S = np.full((C, C), 1 / (C - 1))
                        np.fill_diagonal(S, 0)
                    else:
                        S = class_dependent(rng, C)
                        S = S / S.sum(1).max()

                    def noisy(a):
                        return P0 @ ((1 - a) * np.eye(C) + a * (S + np.diag(1 - S.sum(1))))

                    # the Bayes error need not increase over the whole range of the noise strength a
                    grid = np.linspace(0, 1, 101)
                    reached = np.array([bayes_error(noisy(a)) for a in grid]) >= target
                    if not reached.any():
                        continue
                    k = int(np.argmax(reached))
                    a = bisect(lambda v: bayes_error(noisy(v)), grid[max(k - 1, 0)], grid[k], target)
                    key = dict(rep=rep, teacher=teacher, noise=noise, target=target, r=r)
                    yield sample_dataset(pool["X"], noisy(a), 2000, seed, rng=rng, **key)


def forest_and_neighbor_scores(rep, C):
    """Logarithmic class probabilities of a random forest and of the vote of 50 neighbors."""
    X, _, Xt, yt = parts(rep)
    forest = RandomForestClassifier(300, min_samples_leaf=5, random_state=0).fit(Xt, yt)
    P = np.zeros((len(X), C))
    P[:, forest.classes_] = forest.predict_proba(X)
    neighbors = NearestNeighbors(n_neighbors=50).fit(Xt)
    idx = np.concatenate([neighbors.kneighbors(X[i : i + 2000], return_distance=False) for i in range(0, len(X), 2000)])
    Q = np.stack([(yt[idx] == c).mean(1) for c in range(C)], 1)
    return dict(rf=np.log(0.99 * P + 0.01 / C), knn=np.log(0.99 * Q + 0.01 / C))


def other_teachers(rep, pool):
    for teacher, L in forest_and_neighbor_scores(rep, int(pool["C"])).items():
        for target in TARGETS:
            ber, P = with_bayes_error(L, target)
            if abs(ber - target) <= 0.02 * target:
                seed = seed_of("other_teachers", rep, teacher, target)
                yield sample_dataset(pool["X"], P, 2000, seed, rep=rep, teacher=teacher, target=target)


def group_of_classes(rep, pool, share):
    """Random group of classes whose total share is closest to the given one, and the remaining difference."""
    C = int(pool["C"])
    proportions = np.bincount(pool["y"], minlength=C) / len(pool["y"])
    rng = np.random.default_rng(seed_of("class_groups", rep, share))
    best = None
    for _ in range(4000):
        S = rng.random(C) < rng.uniform(0.02, 0.6)
        if 0 < S.sum() < C and (best is None or abs(proportions[S].sum() - share) < best[1]):
            best = S, abs(proportions[S].sum() - share)
    return best


def two_classes(rep, pool):
    for share in (0.5, 0.3, 0.1):
        S, difference = group_of_classes(rep, pool, share)
        if difference > 0.05:
            continue
        for teacher in TEACHERS:

            def merged(t):
                p = softmax(pool[teacher] / t)[:, S].sum(1)
                return np.c_[1 - p, p]

            for target in (0.01, 0.03, 0.07, 0.15):
                if target >= share:
                    continue
                P = merged(np.exp(bisect(lambda u: bayes_error(merged(np.exp(u))), -9, 9, target)))
                if abs(bayes_error(P) - target) <= 0.02 * target:
                    seed = seed_of("two_classes", rep, share, teacher, target)
                    key = dict(rep=rep, share=share, teacher=teacher, target=target)
                    yield sample_dataset(pool["X"], P, 2000, seed, **key)


def class_noise(rep, pool):
    if rep == "optdigits":  # the pool is too small
        return
    C, y0 = int(pool["C"]), pool["y"]
    proportions = np.bincount(y0, minlength=C) / len(y0)
    if "error_larger" in pool:
        X, _, Xt, yt = parts(rep)
        classifier = MLPClassifier((512,), early_stopping=True, max_iter=200, random_state=0).fit(Xt, yt)
        predicted = classifier.predict(X)
    else:
        predicted = pool["lin" if pool["error_lin"] <= pool["error_mlp"] else "mlp"].argmax(1)
    for rho in (0.1, 0.2, 0.3, 0.4):
        for r in range(2):
            seed = seed_of("class_noise", rep, rho, r)
            rng = np.random.default_rng(seed)
            S = class_dependent(rng, C)
            S = S * (rho / S.sum(1).mean())
            S = S * np.minimum(1, 0.9 / np.maximum(S.sum(1), 1e-9))[:, None]
            T = S + np.diag(1 - S.sum(1))
            idx = rng.choice(len(y0), 2500, replace=False)
            y = draw_labels(rng, T[y0[idx]])
            low, high = float((proportions * (1 - T.max(1))).sum()), float((1 - T[y0, predicted]).mean())
            row = dict(rep=rep, rho=rho, r=r, low=low, high=high, n=2500, C=C, D=pool["X"].shape[1], seed=seed)
            yield row | evaluate(pool["X"][idx], y, C, seed)


if __name__ == "__main__":
    variant = globals()[sys.argv[1]]
    save(sys.argv[1], [row for rep in REPRESENTATIONS for row in variant(rep, build_pool(rep))])
