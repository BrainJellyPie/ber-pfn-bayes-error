"""Distance of a dataset to the simulated training tasks, computed from its statistics alone.

Every statistic is centered by its median and divided by its interquartile range over the training tasks. The
distance is the mean Euclidean distance to the 10 nearest training tasks and is compared with the 95th percentile of
the same distance over the synthetic test tasks.

usage: python prior_distance.py      writes results/prior_distance.json
"""

import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

import evaluation as ev
import paths
from benchmark_tools import TEST, TRAINING, load, load_tasks
from berpfn import add_distance_resolved, statistics_table

KNOWN = (
    "semi_synthetic",
    "further_representations",
    "noisy_teacher",
    "other_teachers",
    "two_classes",
    "recurring_inputs",
    "cifar10h",
    "cifar10h_pools",
    "annotated_images",
    "photon_counts",
)
OTHER = ("label_noise", "real_labels", "preprocessing", "at_classifier")


@lru_cache
def reference():
    """Scaling of the statistics and the nearest-neighbor index of the training tasks."""
    T = add_distance_resolved(load_tasks(*TRAINING)[0])
    spread = T.quantile(0.75) - T.quantile(0.25)
    spread[spread <= 0] = 1.0
    index = NearestNeighbors(n_neighbors=10).fit(((T - T.median()) / spread).to_numpy(float))
    return T.median(), spread, index


def distance(rows):
    """Distance of each dataset to the training tasks."""
    median, spread, index = reference()
    T = add_distance_resolved(statistics_table(rows))[median.index]
    return index.kneighbors(((T - median) / spread).to_numpy(float))[0].mean(1)


def compare_with_error(limit):
    """How well the distance, the width of the interval and the estimate indicate large errors."""
    parts = []
    for name in KNOWN:
        parts.append(ev.table(name).assign(distance=distance(load(name)), benchmark=name))
    D = pd.concat(parts, ignore_index=True)
    error, width = 100 * (D[ev.BERPFN] - D.ber).abs(), D.upper - D.lower
    large = error > 5
    out = dict(
        n=len(D),
        auc_error_above_5=dict(
            distance=float(roc_auc_score(large, D.distance)),
            width=float(roc_auc_score(large, width)),
            estimate=float(roc_auc_score(large, D[ev.BERPFN])),
        ),
    )
    for name, g in (("near", D[D.distance <= limit]), ("far", D[D.distance > limit])):
        errors = dict(ber_pfn=ev.mean_error(g, ev.BERPFN), cover_hart=ev.mean_error(g, ev.COVER_HART))
        out[name] = dict(share=len(g) / len(D), **errors, coverage=float(ev.covered(g).mean()))
    quarter = np.searchsorted(np.quantile(width, [0.25, 0.5, 0.75]), width)
    out["quarters_of_the_width"] = [
        dict(
            n=int((quarter == i).sum()),
            width=float(100 * width[quarter == i].mean()),
            error=float(error[quarter == i].mean()),
            error_above_5=float(large[quarter == i].mean()),
        )
        for i in range(4)
    ]
    out["benchmarks"] = {
        name: dict(
            n=len(g),
            ber_pfn=ev.mean_error(g, ev.BERPFN),
            cover_hart=ev.mean_error(g, ev.COVER_HART),
            error_above_5=float(large[g.index].mean()),
            width=float(100 * width[g.index].mean()),
        )
        for name, g in D.groupby("benchmark", sort=False)
    }
    return out


if __name__ == "__main__":
    test = distance(load_tasks(*TEST)[2])
    limit = float(np.quantile(test, 0.95))
    out = dict(limit=limit, median=float(np.median(test)), benchmarks={})
    for name in KNOWN + OTHER:
        rows = load(name)
        d = distance(rows)
        group = [str(r["target"] if name == "photon_counts" else r["rep"]) for r in rows]
        share = pd.Series(d > limit).groupby(group).mean()
        out["benchmarks"][name] = dict(
            n=len(d),
            median=float(np.median(d)),
            maximum=float(d.max()),
            share_above_limit=float((d > limit).mean()),
            groups_above_limit={k: float(v) for k, v in share.items() if v > 0},
        )
        print(name, round(float((d > limit).mean()), 3))
    out["comparison_with_the_error"] = compare_with_error(limit)
    with open(os.path.join(paths.RESULTS, "prior_distance.json"), "w") as f:
        json.dump(out, f, indent=1)
