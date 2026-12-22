"""Main benchmarks with real inputs.

  semi_synthetic      labels drawn from the class probabilities of a teacher whose temperature sets the Bayes error
  label_noise         real labels with symmetric label noise of rate rho; the Bayes error lies in [low, high]
  cifar10h            CIFAR-10 test images with labels drawn from the human label distributions of CIFAR-10H
  real_labels         real labels of the image and text datasets at several sample sizes
  real_labels_tables  real labels of the tables

usage: python real_benchmarks.py {semi_synthetic,label_noise,cifar10h,real_labels,real_labels_tables}
"""

import sys

import numpy as np

from benchmark_tools import bayes_error, evaluate, sample_dataset, save, seed_of, with_bayes_error
from pools import REPRESENTATIONS, build_pool, classifier_error

TARGETS = (0.01, 0.03, 0.07, 0.15, 0.25, 0.40)
SIZES = (800, 2000, 4000)
TEACHERS = ("lin", "mlp")
IMAGES_AND_TEXT = ("mnist", "fashion", "c10_clip", "c10_rn18", "c100_clip", "agnews")
TABLES = dict(letter=4000, covtype=4000, pendigits=4000, satimage=2000, optdigits=2000)


def possible(n, pool):
    """Datasets use at most 60% of the pool and have at least 15 examples per class on average."""
    return n <= 0.6 * len(pool["y"]) and n >= 15 * int(pool["C"])


def dataset_seed(benchmark, rep, n, r, teacher=None, target=None, rho=None):
    """Random seed of the r-th dataset of a condition."""
    return seed_of(benchmark, rep, teacher, target, rho, n, r)


def semi_synthetic_conditions(rep, pool):
    """Descriptions of the semi-synthetic datasets of one representation."""
    for teacher in TEACHERS:
        for target in TARGETS:
            for n in SIZES:
                for r in range(2):
                    if possible(n, pool):
                        seed = dataset_seed("semi_synthetic", rep, n, r, teacher=teacher, target=target)
                        yield dict(rep=rep, teacher=teacher, target=target, n=n, r=r, seed=seed)


def semi_synthetic(rep, pool):
    for c in semi_synthetic_conditions(rep, pool):
        _, P = with_bayes_error(pool[c["teacher"]], c["target"], steps=60)
        yield sample_dataset(pool["X"], P, **c)


def label_noise(rep, pool):
    C, error = int(pool["C"]), classifier_error(pool)
    for rho in (0.0, 0.1, 0.2, 0.3, 0.4):
        for r in range(2):
            if not possible(2500, pool):
                continue
            seed = dataset_seed("label_noise", rep, 2500, r, rho=rho)
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(pool["y"]), 2500, replace=False)
            y = pool["y"][idx].copy()
            changed = rng.random(len(y)) < rho
            y[changed] = (y[changed] + rng.integers(1, C, changed.sum())) % C
            row = dict(rep=rep, rho=rho, r=r, n=2500, C=C, D=pool["X"].shape[1], seed=seed)
            row.update(low=rho, high=rho + error * (1 - rho * C / (C - 1)))
            yield row | evaluate(pool["X"][idx], y, C, seed)


def cifar10h(rep, pool):
    if rep not in ("c10_clip", "c10_rn18"):
        return
    P = pool["human"]
    for n in (1000, 2000, 4000):
        for r in range(4):
            yield sample_dataset(pool["X"], P, n, dataset_seed("cifar10h", rep, n, r), rep=rep, r=r, ber=bayes_error(P))


def datasets_with_real_labels(rep, pool, sizes):
    C = int(pool["C"])
    for n in sizes:
        for r in range(3):
            if not possible(n, pool):
                continue
            seed = dataset_seed("real_labels", rep, n, r)
            idx = np.random.default_rng(seed).choice(len(pool["y"]), n, replace=False)
            row = dict(rep=rep, n=n, r=r, C=C, D=pool["X"].shape[1], seed=seed, classifier_error=classifier_error(pool))
            yield row | evaluate(pool["X"][idx], pool["y"][idx], C, seed, slow=n <= 2000)


def real_labels(rep, pool):
    if rep in IMAGES_AND_TEXT:
        yield from datasets_with_real_labels(rep, pool, (500, 1000, 2000, 4000))


def real_labels_tables(rep, pool):
    if rep in TABLES:
        yield from datasets_with_real_labels(rep, pool, (TABLES[rep],))


if __name__ == "__main__":
    benchmark = globals()[sys.argv[1]]
    save(sys.argv[1], [row for rep in REPRESENTATIONS for row in benchmark(rep, build_pool(rep))])
