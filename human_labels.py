"""Datasets whose class probabilities are the label shares of human annotators.

  cifar10h_pools    pools of 3,000 CIFAR-10 test images with different shares of ambiguous images, three encoders
  annotated_images  images of plankton, seafloor animals, turkeys and bone tissue with several annotators, CLIP features
  annotated_images_dino  the same images with DINOv2 features

usage: python human_labels.py {cifar10h_pools,annotated_images,annotated_images_dino}
"""

import os
import sys

import numpy as np

import paths
from benchmark_tools import bayes_error, sample_dataset, save, seed_of, unit_length
from pools import build_pool

IMAGE_TARGETS = (0.01, 0.02, 0.045, 0.08, 0.11, 0.14)
COLLECTIONS = ("plankton", "benthic", "turkey", "micebone")


def image_pool(ambiguity, target, rng, size=3000):
    """Indices of ambiguous and unambiguous images, mixed so that the mean ambiguity is close to the target."""
    ambiguous = rng.permutation(np.flatnonzero(ambiguity >= 0.1))
    clear = rng.permutation(np.flatnonzero(ambiguity < 0.1))
    lo, hi = 0, min(size, len(ambiguous))
    while hi - lo > 1:
        k = (lo + hi) // 2
        if ambiguity[np.r_[ambiguous[:k], clear[: size - k]]].mean() < target:
            lo = k
        else:
            hi = k
    return np.r_[ambiguous[:hi], clear[: size - hi]]


def cifar10h_pools():
    for rep in ("c10_clip", "c10_rn18", "c10_dino"):
        pool = build_pool(rep)
        for target in IMAGE_TARGETS:
            images = image_pool(1 - pool["human"].max(1), target, np.random.default_rng(seed_of("image_pools", target)))
            X, P = pool["X"][images], pool["human"][images]
            for n in (1000, 1800):
                for r in range(3):
                    yield sample_dataset(
                        X, P, n, seed_of("cifar10h_pools", rep, target, n, r), rep=rep, target=target, r=r
                    )


def annotated_images(name="annotated_images", suffix=""):
    for rep in COLLECTIONS:
        d = np.load(os.path.join(paths.FEATURES, rep + suffix + ".npz"))
        votes = d["votes"][:, d["votes"].sum(0) > 0].astype(float)
        X, P = unit_length(d["X"]), votes / votes.sum(1, keepdims=True)
        print(rep, len(X), "images", P.shape[1], "classes, Bayes error", round(bayes_error(P), 4))
        for n in (1000, 2400):
            for r in range(4):
                yield sample_dataset(X, P, n, seed_of(name, rep, n, r), rep=rep, r=r)


def annotated_images_dino():
    return annotated_images("annotated_images_dino", "_dino")


if __name__ == "__main__":
    save(sys.argv[1], list(globals()[sys.argv[1]]()))
