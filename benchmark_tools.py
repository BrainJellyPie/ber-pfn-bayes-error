"""Functions shared by the benchmarks: random seeds, class probabilities with a chosen Bayes error, stored datasets."""

import os
import pickle
import zlib

import numpy as np

import berpfn_base
import paths
from baselines import estimates_from_data
from dataset_statistics import summary_statistics
from task_prior import posterior_roughness

SEEDS = {  # one seed per benchmark
    "annotated_images": 3477820322,
    "annotated_images_dino": 4250918941,
    "at_classifier": 531195282,
    "below_classifier": 335391824,
    "cifar10h": 956670275,
    "cifar10h_pools": 273832432,
    "class_groups": 3040536983,
    "class_noise": 272805483,
    "further_representations": 4013077673,
    "image_pools": 1486392992,
    "label_noise": 3018766394,
    "large_tables": 2907188536,
    "large_tables_at_classifier": 1800528610,
    "larger_datasets": 2835269902,
    "many_classes": 297452878,
    "noisy_teacher": 664559193,
    "other_teachers": 2669689148,
    "photon_counts": 1395028452,
    "preprocessing": 2826488811,
    "random_targets": 3425528105,
    "real_labels": 527088593,
    "recurring_inputs": 338767501,
    "recurring_variants": 2370460308,
    "semi_synthetic": 3457736823,
    "small_errors": 1089038949,
    "stations": 4137262612,
    "two_classes": 49742213,
}


def seed_of(benchmark, *key):
    """Random seed of a dataset from the seed of its benchmark and the description of the dataset."""
    description = ", ".join(map(repr, key)) + ")"
    return zlib.crc32(description.encode(), SEEDS[benchmark]) % (1 << 31)


def unit_length(X):
    return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)


def softmax(L):
    P = np.exp(L - L.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def bayes_error(P):
    """Bayes error of a pool of examples with the class probabilities P."""
    return float((1 - P.max(1)).mean())


def bisect(f, lo, hi, target, steps=50):
    """Argument at which an increasing function reaches the target."""
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if f(mid) > target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def with_bayes_error(L, target, steps=50):
    """Class probabilities softmax(L / t) with the temperature t at which the Bayes error reaches the target."""
    t = np.exp(bisect(lambda u: bayes_error(softmax(L / np.exp(u))), -9, 9, target, steps))
    P = softmax(L / t)
    return bayes_error(P), P


def draw_labels(rng, P):
    return np.minimum((P.cumsum(1) < rng.random((len(P), 1))).sum(1), P.shape[1] - 1)


def evaluate(X, y, C, seed, P=None, slow=True):
    """Statistics and baseline estimates of one dataset; P are the class probabilities, if known."""
    out = dict(statistics=summary_statistics(X, y, C, seed=seed), berpfn_base=berpfn_base.estimate(X, y, C, seed=seed))
    if slow:
        out["baselines"] = estimates_from_data(X, y, C, seed=seed)
    if P is not None:
        out["roughness"] = posterior_roughness(X, P, np.random.default_rng(seed))
    return out


def sample_dataset(X, P, n, seed, rng=None, slow=True, **description):
    """Draw n examples from a pool without replacement and their labels from the class probabilities P."""
    rng = np.random.default_rng(seed) if rng is None else rng
    idx = rng.choice(len(X), n, replace=False)
    y = draw_labels(rng, P[idx])
    C = P.shape[1]
    row = dict(description, n=n, C=C, D=X.shape[1], seed=seed)
    row.setdefault("ber", bayes_error(P))
    row.update(evaluate(X[idx], y, C, seed, P=P[idx], slow=slow))
    return row


def save(name, rows):
    with open(os.path.join(paths.DATASETS, name + ".pkl"), "wb") as f:
        pickle.dump(rows, f)
    print(name, len(rows) if isinstance(rows, list) else "")


def load(*names, folder=paths.DATASETS):
    """Stored datasets or simulated tasks of one or more files."""
    rows = []
    for name in names:
        with open(os.path.join(folder, name + ".pkl"), "rb") as f:
            rows += pickle.load(f)
    return rows


def load_tasks(*names):
    """Statistics table and Bayes errors of simulated tasks, with the stored rows."""
    from berpfn import statistics_table

    rows = load(*names, folder=paths.TASKS)
    return statistics_table(rows), np.array([r["ber"] for r in rows]), rows


TRAINING, VALIDATION = ("train_404", "train_414"), ("validation_505",)
CALIBRATION, TEST = ("calibration_707", "calibration_717"), ("test_606",)
