"""Number of statistics, breadth of the task prior and kind of label noise at equal numbers of training tasks.

  statistics and prior  23 or 86 statistics, trained on Gaussian mixtures with no or symmetric label noise or on the
                        full prior
  label noise           full prior without symmetric noise, without class-dependent noise, or with as many tasks left out
                        at random

usage: python prior_and_statistics.py SEED[,SEED,...]      writes results/prior_and_statistics/seed_<seed>.json
"""

import json
import os
import sys

import numpy as np

import paths
from benchmark_tools import TEST, TRAINING, VALIDATION, load, load_tasks
from berpfn import BERPFN, ONE_MODEL, statistics_table

BENCHMARKS = (
    "semi_synthetic",
    "further_representations",
    "noisy_teacher",
    "recurring_inputs",
    "cifar10h",
    "cifar10h_pools",
    "annotated_images",
)
REDUCED = ["logn", "C", "prior_ent", "prior_max", "err_1", "err_3", "err_5", "err_11", "err_15", "err_21", "err_45"]
REDUCED += ["plug_10", "plug_20", "plug_40", "dis_10", "dis_20", "lc500_err_1", "lc500_err_5", "lc250_err_1"]
REDUCED += ["lc250_err_5", "id_mle_10", "id_mle_20", "ch_1nn", "emax"]  # emax only limits the estimate


def benchmark_tables():
    """Statistics and Bayes errors of the benchmarks."""
    tables = dict(synthetic=load_tasks(*TEST)[:2])
    for name in BENCHMARKS:
        rows = load(name)
        tables[name] = statistics_table(rows), np.array([r["ber"] for r in rows])
    return tables


if __name__ == "__main__":
    T, ber, rows = load_tasks(*TRAINING)
    T_val, ber_val, rows_val = load_tasks(*VALIDATION)
    stop = len(ber_val) // 2
    T_val, ber_val, rows_val = T_val[:stop], ber_val[:stop], rows_val[:stop]
    tables = benchmark_tables()
    targets = np.array([r["target"] for r in load("semi_synthetic")])

    def tasks(condition):
        """Masks of the training and validation tasks that meet a condition on the family and the noise."""
        return [np.array([condition(r["family"], r["noise"]) for r in q]) for q in (rows, rows_val)]

    everything = tasks(lambda family, noise: True)
    narrow = tasks(lambda family, noise: family == "gaussian" and noise in ("none", "symmetric"))
    without_symmetric = tasks(lambda family, noise: noise != "symmetric")
    without_dependent = tasks(lambda family, noise: noise != "class-dependent")

    def errors(seed, statistics, masks, count):
        """Errors of a model trained on `count` random tasks of a subset."""
        train = np.random.default_rng(100 + seed).permutation(np.flatnonzero(masks[0]))[:count]
        columns = statistics or list(T.columns)
        model = BERPFN(seeds=(seed,), distance_resolved=statistics is None, **ONE_MODEL)
        model.fit(T[columns].iloc[train], ber[train], T_val[columns][masks[1]], ber_val[masks[1]])
        e = {name: 100 * np.abs(model.predict(S[columns]) - b) for name, (S, b) in tables.items()}
        out = dict(tasks=len(train), **{name: float(v.mean()) for name, v in e.items()})
        by_target = {str(t): float(e["semi_synthetic"][targets == t].mean()) for t in np.unique(targets)}
        return out | dict(semi_synthetic_targets=by_target)

    few = int(narrow[0].sum())
    fewer = int(min(without_symmetric[0].sum(), without_dependent[0].sum()))
    folder = os.path.join(paths.RESULTS, "prior_and_statistics")
    os.makedirs(folder, exist_ok=True)
    for seed in map(int, sys.argv[1].split(",")):
        out = {
            "23 statistics, Gaussian mixtures": errors(seed, REDUCED, narrow, few),
            "23 statistics, full prior": errors(seed, REDUCED, everything, few),
            "86 statistics, Gaussian mixtures": errors(seed, None, narrow, few),
            "86 statistics, full prior": errors(seed, None, everything, few),
            "without symmetric noise": errors(seed, None, without_symmetric, fewer),
            "without class-dependent noise": errors(seed, None, without_dependent, fewer),
            "random tasks left out": errors(seed, None, everything, fewer),
        }
        with open(os.path.join(folder, f"seed_{seed}.json"), "w") as f:
            json.dump(out, f, indent=1)
        print("seed", seed, {k: round(v["semi_synthetic"], 2) for k, v in out.items()})
