"""Extension of the task prior by tasks with many features that do not depend on the label.

  tasks    1,500 tasks with 1 to 16 times as many noise features as other features (at most 256 features), whose standard
           deviation is 0.3 to 1 times the median of the other features
  compare  models trained with and without the further tasks, evaluated on the benchmarks with five seeds

usage: python irrelevant_features.py {tasks,compare}      writes results/irrelevant_features.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd

import paths
from benchmark_tools import TRAINING, VALIDATION, load, load_tasks
from berpfn import BERPFN, ONE_MODEL, statistics_table
from prior_and_statistics import benchmark_tables
from simulate_tasks import save_tasks, simulate
from task_prior import observe

NOISE_TASKS = ("noise_features_808", "noise_features_818")


def with_noise_features(rng, Z, max_features=256):
    """Observed inputs with at most 128 features and additional noise features."""
    X, name = observe(rng, Z, 128)
    D = X.shape[1]
    k = int(np.clip(round(D * np.exp(rng.uniform(0, np.log(16)))), 1, max_features - D))
    sd = float(np.median(X.std(0)) * np.exp(rng.uniform(np.log(0.3), 0)))
    noise = sd * rng.standard_normal((len(X), k)).astype(np.float32)
    return np.concatenate([X, noise], axis=1), name


def tasks():
    for name in NOISE_TASKS:
        seed = int(name.split("_")[-1])
        save_tasks(name, [task for _, _, task in simulate(seed, 750, observation=with_noise_features)])


def compare():
    (T, ber, _), (T_val, ber_val, _), (T_more, ber_more, _) = map(
        lambda names: load_tasks(*names), (TRAINING, VALIDATION, NOISE_TASKS)
    )
    stop = len(ber_val) // 2
    tables = benchmark_tables()
    benchmarks = {name: load(name) for name in ("other_teachers", "two_classes", "photon_counts")}
    for added in (8, 32):
        benchmarks[f"recurring_inputs_{added}"] = [r for r in load("recurring_variants") if r["added"] == added]
    for name, rows in benchmarks.items():
        tables[name] = statistics_table(rows), np.array([r["ber"] for r in rows])
    out = {}
    for prior, S, b in (
        ("task prior", T, ber),
        ("extended task prior", pd.concat([T, T_more], ignore_index=True), np.r_[ber, ber_more]),
    ):
        models = [BERPFN(seeds=(seed,), **ONE_MODEL).fit(S, b, T_val[:stop], ber_val[:stop]) for seed in range(5)]
        out[prior] = {}
        for name, (S_new, b_new) in tables.items():
            differences = [100 * (m.predict(S_new) - b_new) for m in models]
            errors = [float(np.abs(d).mean()) for d in differences]
            out[prior][name] = dict(error=float(np.mean(errors)), sd=float(np.std(errors, ddof=1)))
            out[prior][name]["bias"] = float(np.mean(differences))
    with open(os.path.join(paths.RESULTS, "irrelevant_features.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(pd.DataFrame({p: {k: v["error"] for k, v in e.items()} for p, e in out.items()}).round(2).to_string())


if __name__ == "__main__":
    globals()[sys.argv[1]]()
