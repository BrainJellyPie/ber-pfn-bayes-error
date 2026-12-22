"""Errors, ranks and intervals of all methods on every benchmark.

Writes results/benchmarks.json, results/estimates/*.csv and results/paper_tables.txt.

usage: python benchmark_summary.py
"""

import json
import os

import numpy as np
from scipy.stats import wilcoxon

import evaluation as ev
import paths
from benchmark_tools import TEST, load, load_tasks
from dataset_statistics import cover_hart
from evaluation import BASE, BERPFN, COVER_HART, METHODS
from task_prior import FAMILIES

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
    "preprocessing",
    "at_classifier",
)
RANGES = ("label_noise", "class_noise")  # benchmarks with a range for the Bayes error
GROUPS = dict(
    semi_synthetic="target",
    preprocessing="transformation",
    other_teachers="teacher",
    two_classes="share",
    noisy_teacher="noise",
    class_noise="rho",
)


def synthetic():
    """Synthetic test tasks: all tasks, the 400 tasks with the slower baselines and groups of tasks."""
    rows = load_tasks(*TEST)[2]
    D = ev.with_interval(ev.dataset_table([dict(r, rep="synthetic") for r in rows]))
    slow = D[D[ev.FROM_DATA[0]].notna()]
    fast = [m for m in METHODS if D[m].notna().all()]
    error = 100 * D[fast].sub(D.ber, axis=0).abs()

    def group_errors(mask):
        return dict(n=int(mask.sum()), **{m: float(error[m][mask].mean()) for m in fast})

    def binned(values, edges):
        return {f"{lo} to {hi}": group_errors((values >= lo) & (values < hi)) for lo, hi in zip(edges[:-1], edges[1:])}

    return dict(
        ev.summary(D),
        slower_baselines=ranks(slow),
        families={f: group_errors(D.family == f) for f in FAMILIES},
        by_bayes_error=binned(D.ber, [0, 0.01, 0.03, 0.07, 0.15, 0.3, 0.5, 1.0]),
        by_dimension=binned(D.d, [1, 2, 4, 8, 16, 32, 49]),
        by_examples=binned(D.n, [300, 600, 1200, 2400, 5001]),
        by_classes=binned(D.C, [2, 4, 11, 31, 101]),
    )


def ranks(D):
    """Mean error and mean rank of every method and the comparison with the best baseline."""
    error = 100 * D[METHODS].sub(D.ber, axis=0).abs()
    best = error.drop(columns=[BERPFN, BASE]).mean().idxmin()
    return dict(
        n=len(D),
        error=error.mean().to_dict(),
        rank=error.rank(axis=1).mean().to_dict(),
        best_baseline=best,
        lower_error_than_best=float((error[BERPFN] < error[best]).mean()),
        p_value=float(wilcoxon(error[BERPFN], error[best]).pvalue),
    )


def range_summary(D):
    """Distance to the Bayes-error range and share of estimates inside the range."""
    distance = {m: ev.range_distance(D, m) for m in METHODS}
    difference = distance[BERPFN] - distance[COVER_HART]
    return dict(
        n=len(D),
        distance={m: float(d.mean()) for m, d in distance.items()},
        inside={m: float((d < 1e-7).mean()) for m, d in distance.items()},
        below={m: float((D[m] < D.low - 1e-9).mean()) for m in METHODS},
        difference_to_cover_hart=ev.bootstrap(difference, np.ones(len(D)), D.rep),
    )


def larger_datasets():
    """Mean error of BER-PFN averaged over subsamples of 4,000 examples and of Cover-Hart on all examples."""
    out = {}
    for r in load("larger_datasets"):
        estimate = ev.trained_model().predict(ev.statistics_table([dict(statistics=s) for s in r["statistics"]]))
        for q in (1, 2, 4, 8):
            e = [abs(estimate[i : i + q].mean() - r["ber"]) for i in range(0, 8, q)]
            out.setdefault(f"BER-PFN, {4000 * q} examples", []).append(100 * np.mean(e))
        for n, e in r["errors_1nn"].items():
            error = 100 * abs(float(cover_hart(e, r["C"])) - r["ber"])
            out.setdefault(f"Cover-Hart, {n} examples", []).append(error)
    return {k: float(np.mean(v)) for k, v in out.items()}


def by_group(D, key, f):
    return {str(k): f(g.reset_index(drop=True)) for k, g in D.groupby(key)}


if __name__ == "__main__":
    folder = os.path.join(paths.RESULTS, "estimates")
    os.makedirs(folder, exist_ok=True)
    out = dict(synthetic=synthetic())
    for name in KNOWN:
        D = ev.table(name)
        D.to_csv(os.path.join(folder, name + ".csv"), index=False)
        out[name] = ev.summary(D)
        out[name]["representations"] = by_group(D, "rep", ev.summary)
        if name in GROUPS:
            out[name]["groups"] = by_group(D, GROUPS[name], ev.summary)
        for label, g in (("at most 10%", D[D.ber <= 0.10]), ("above 10%", D[D.ber > 0.10])):
            if len(g):
                out[name][label] = ev.summary(g)
        if D[METHODS].notna().all(axis=None):
            out[name]["ranks"] = ranks(D)
    for name in RANGES:
        D = ev.dataset_table(load(name))
        D.to_csv(os.path.join(folder, name + ".csv"), index=False)
        out[name] = range_summary(D) | dict(representations=by_group(D, "rep", range_summary))
        out[name]["groups"] = by_group(D, "rho", range_summary)
    out["larger_datasets"] = larger_datasets()
    with open(os.path.join(paths.RESULTS, "benchmarks.json"), "w") as f:
        json.dump(out, f, indent=1)

    lines = ["Mean absolute error in percentage points (label_noise, class_noise: distance to the Bayes-error range)"]
    for name in ("synthetic", *KNOWN, *RANGES):
        values = out[name].get("error") or out[name]["distance"]
        lines += ["", f"{name}, {out[name]['n']} datasets"]
        lines += [f"  {m:32s} {values[m]:6.2f}" for m in sorted(values, key=values.get)]
        if "interval_combined" in out[name]:
            interval = out[name]["interval_combined"]
            lines.append(f"  90% interval: coverage {interval['coverage']:.3f}, width {interval['width']:.1f}")
    with open(os.path.join(paths.RESULTS, "paper_tables.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
