"""Semi-synthetic datasets with chosen Bayes errors.

  further_representations  13 further representations, Bayes errors from a log-uniform distribution on 0.5% to 40%
  small                    Bayes errors from 0.5% to 10% on the representations not used to choose the statistics
  below_classifier         Bayes errors of 20% to 80% of the error of the best classifier
  at_classifier            Bayes error equal to the error of the best classifier, four teachers
  large_tables             large tables with a Bayes error equal to the classifier error at 4,000 examples
  many_classes             two representations with 100 classes (CIFAR-100 with DINOv2 features and Helena)

usage: python chosen_bayes_errors.py NAME
"""

import json
import os
import pickle
import sys

import numpy as np

import paths
from benchmark_tools import sample_dataset, save, seed_of, with_bayes_error
from benchmark_variants import forest_and_neighbor_scores
from pools import FURTHER, REPRESENTATIONS, SELECTION, build_pool, largest_share
from real_benchmarks import TEACHERS

COMPARED = ("c10_clip", "c10_rn18", "c100_clip", "agnews")
LARGE_TABLES = ("miniboone", "susy", "higgs", "jets", "crop", "sensorless", "shuttle")


def best_classifier_error(rep):
    with open(os.path.join(paths.CLASSIFIERS, rep + ".json")) as f:
        return json.load(f)["error"]


def random_targets(rep, teacher, pool):
    rng = np.random.default_rng(seed_of("random_targets", rep, teacher))
    return np.exp(rng.uniform(np.log(0.005), np.log(min(0.40, 0.9 * (1 - largest_share(pool)))), 6))


def further_representations():
    for rep in FURTHER:
        pool = build_pool(rep)
        for teacher in TEACHERS:
            for j, target in enumerate(random_targets(rep, teacher, pool)):
                _, P = with_bayes_error(pool[teacher], target)
                key = dict(rep=rep, teacher=teacher, target=float(target))
                yield sample_dataset(pool["X"], P, 2000, seed_of("further_representations", rep, teacher, j), **key)


def small():
    for rep in REPRESENTATIONS:
        if rep in SELECTION:
            continue
        pool = build_pool(rep)
        for teacher in TEACHERS:
            for target in (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10):
                _, P = with_bayes_error(pool[teacher], target)
                for r in range(2):
                    seed = seed_of("small_errors", rep, teacher, target, r)
                    key = dict(rep=rep, teacher=teacher, target=target, r=r)
                    yield sample_dataset(pool["X"], P, 2000, seed, slow=False, **key)


def below_classifier():
    for rep in COMPARED:
        pool, error = build_pool(rep), best_classifier_error(rep)
        for teacher in TEACHERS:
            for share in (0.2, 0.35, 0.5, 0.65, 0.8):
                _, P = with_bayes_error(pool[teacher], share * error)
                for r in range(5):
                    seed = seed_of("below_classifier", rep, teacher, share, r)
                    key = dict(rep=rep, teacher=teacher, share=share, r=r)
                    yield sample_dataset(pool["X"], P, 4000, seed, slow=False, **key)


def at_classifier():
    for rep in COMPARED:
        pool, error = build_pool(rep), best_classifier_error(rep)
        scores = {t: pool[t] for t in TEACHERS} | forest_and_neighbor_scores(rep, int(pool["C"]))
        for teacher, L in scores.items():
            ber, P = with_bayes_error(L, error)
            if abs(ber - error) > 0.02 * error:
                continue
            for r in range(10):
                seed = seed_of("at_classifier", rep, teacher, r)
                yield sample_dataset(pool["X"], P, 4000, seed, slow=False, rep=rep, teacher=teacher, r=r)


def large_tables():
    for rep in LARGE_TABLES:
        with open(os.path.join(paths.CLASSIFIERS, f"large_{rep}.pkl"), "rb") as f:
            error = float(np.mean([s["error_4000"] for s in pickle.load(f)["samples"]]))
        pool = build_pool(rep)
        for teacher in TEACHERS:
            ber, P = with_bayes_error(pool[teacher], error)
            if abs(ber - error) > 0.05 * error:
                continue
            for r in range(5):
                seed = seed_of("large_tables_at_classifier", rep, teacher, r)
                yield sample_dataset(pool["X"], P, 4000, seed, slow=False, rep=rep, teacher=teacher, r=r)


def many_classes():
    for rep in ("c100_dino", "helena"):
        pool = build_pool(rep)
        for teacher in TEACHERS:
            for j, target in enumerate(random_targets(rep, teacher, pool)):
                _, P = with_bayes_error(pool[teacher], target)
                for n in (2000, 4000):
                    key = dict(rep=rep, teacher=teacher, target=float(target))
                    yield sample_dataset(pool["X"], P, n, seed_of("many_classes", rep, teacher, j, n), **key)


FILES = dict(small="small_errors", large_tables="large_tables_at_classifier")

if __name__ == "__main__":
    save(FILES.get(sys.argv[1], sys.argv[1]), list(globals()[sys.argv[1]]()))
