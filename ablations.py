"""Models with reduced statistics, anchors, task priors and training sets, compared with the full model.

Each variant and the full model are trained as single models with the given seeds and evaluated on the synthetic test
tasks (all tasks and groups of tasks), the semi-synthetic benchmark, the label-noise benchmark and CIFAR-10H.

usage: python ablations.py SEED[,SEED,...]      writes results/ablations/seed_<seed>.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd

import paths
from benchmark_tools import TEST, TRAINING, VALIDATION, load, load_tasks
from berpfn import BERPFN, GROUPS, ONE_MODEL, statistics_table
from task_prior import FAMILIES


def descriptions(rows):
    return pd.DataFrame([{k: r[k] for k in ("family", "noise", "superclasses", "C", "n", "d")} for r in rows])


def variants(n_train):
    """Options of the model and conditions on the training tasks (None: all tasks) of every variant."""
    v = {"full model": ({}, None)}
    for g in GROUPS:
        v[f"without {g} statistics"] = (dict(without=(g,)), None)
    v["without distance-resolved Cover-Hart statistics"] = (dict(distance_resolved=False), None)
    for name, anchor in (("distance-resolved Cover-Hart", "ch_q1"), ("no", "none"), ("median", "median")):
        v[f"{name} anchor"] = (dict(anchor=anchor), None)
    for f in FAMILIES:
        v[f"without {f} tasks"] = ({}, lambda M, f=f: M.family != f)
    v["Gaussian mixtures only"] = ({}, lambda M: M.family == "gaussian")
    v["without label noise"] = ({}, lambda M: M.noise == "none")
    v["without superclasses"] = ({}, lambda M: ~M.superclasses)
    order = np.random.default_rng(0).permutation(n_train)
    for k in (500, 1000, 2000, 4000, 8000):
        v[f"{k} training tasks"] = ({}, order[:k])
    v["at most 20 classes"] = ({}, lambda M: M.C <= 20)
    v["at most 1,500 examples"] = ({}, lambda M: M.n <= 1500)
    v["at most 12 latent dimensions"] = ({}, lambda M: M.d <= 12)
    return v


def test_groups(M):
    """Groups of test tasks for which the error is reported separately."""
    groups = {f"family {f}": M.family == f for f in FAMILIES}
    groups |= {f"noise {k}": M.noise == k for k in ("none", "symmetric", "class-dependent")}
    return groups | {
        "superclasses": M.superclasses,
        "more than 20 classes": M.C > 20,
        "more than 1,500 examples": M.n > 1500,
        "more than 12 latent dimensions": M.d > 12,
    }


if __name__ == "__main__":
    (T, ber, rows), (T_val, ber_val, rows_val), (T_test, ber_test, rows_test) = (
        load_tasks(*names) for names in (TRAINING, VALIDATION, TEST)
    )
    M, M_val, groups = descriptions(rows), descriptions(rows_val), test_groups(descriptions(rows_test))
    stop = np.arange(len(ber_val)) < len(ber_val) // 2
    semi, noisy, human = load("semi_synthetic"), load("label_noise"), load("cifar10h")
    targets = np.array([r["target"] for r in semi])
    low, high = (np.array([r[k] for r in noisy]) for k in ("low", "high"))

    def fit(seed, options, tasks):
        train, validation = np.ones(len(ber), bool), stop
        if callable(tasks):
            train, validation = tasks(M).to_numpy(), stop & tasks(M_val).to_numpy()
        elif tasks is not None:
            train = np.isin(np.arange(len(ber)), tasks)
        model = BERPFN(seeds=(seed,), **ONE_MODEL, **options)
        return model.fit(T[train], ber[train], T_val[validation], ber_val[validation])

    def errors(model):
        e = 100 * np.abs(model.predict(T_test) - ber_test)
        s = 100 * np.abs(model.predict(statistics_table(semi)) - np.array([r["ber"] for r in semi]))
        h = 100 * np.abs(model.predict(statistics_table(human)) - np.array([r["ber"] for r in human]))
        p = model.predict(statistics_table(noisy))
        distance = 100 * np.maximum(np.maximum(low - p, p - high), 0)
        return dict(
            synthetic=float(e.mean()),
            synthetic_groups={k: float(e[m.to_numpy()].mean()) for k, m in groups.items()},
            semi_synthetic=float(s.mean()),
            semi_synthetic_targets={str(t): float(s[targets == t].mean()) for t in np.unique(targets)},
            label_noise_distance=float(distance.mean()),
            label_noise_inside=float((distance <= 1e-7).mean()),
            cifar10h=float(h.mean()),
        )

    os.makedirs(os.path.join(paths.RESULTS, "ablations"), exist_ok=True)
    for seed in map(int, sys.argv[1].split(",")):
        out = {name: errors(fit(seed, *v)) for name, v in variants(len(ber)).items()}
        with open(os.path.join(paths.RESULTS, "ablations", f"seed_{seed}.json"), "w") as f:
            json.dump(out, f, indent=1)
        print("seed", seed, {k: round(v["synthetic"], 2) for k, v in out.items()})
