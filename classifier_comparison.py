"""Comparison of the 90% interval with the errors of trained classifiers on real labels.

The comparison covers the 11 representations of the main benchmark and seven large tables. For the large tables, the
estimate from 4,000 examples is also compared with the error at the largest training set and with the limit of the
learning curve.

usage: python classifier_comparison.py      writes results/classifier_comparison.json
"""

import glob
import json
import os
import pickle

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import evaluation as ev
import paths
from benchmark_tools import load
from evaluation import BERPFN, COVER_HART


def read_json(name):
    with open(os.path.join(paths.CLASSIFIERS, name + ".json")) as f:
        return json.load(f)


def percent(x):
    return float(100 * np.mean(x))


def representations():
    """Mean estimates and intervals of the largest datasets with real labels and the errors of the best classifiers."""
    rows = [r for r in load("real_labels") if r["n"] == 4000] + load("real_labels_tables")
    D = ev.with_interval(ev.dataset_table(rows))
    at_error = ev.table("at_classifier")
    out = {}
    for rep, g in D.groupby("rep"):
        q = read_json(rep)
        out[rep] = dict(
            estimate=percent(g[BERPFN]),
            lower=percent(g.lower),
            upper=percent(g.upper),
            cover_hart=percent(g[COVER_HART]),
            classifier=100 * q["error"],
            n_train=q["n_train"],
            best=[f["best"] for f in q["folds"]],
        )
        # share of the datasets at the classifier error whose estimate is as low as the estimate on the real labels
        same = at_error[at_error.rep == rep]
        if len(same):
            low = same[BERPFN] <= g[BERPFN].mean()
            out[rep]["as_low"] = {str(t): float(v) for t, v in low.groupby(same.teacher).mean().items()}
            out[rep]["interval_below_bayes_error"] = float((same.upper < same.ber).mean())
    return out


def learning_curve(r):
    """Classifier errors by the number of training examples."""
    curve = {4000: float(np.mean([s["error_4000"] for s in r["samples"]]))}
    curve |= {int(n): v["error"] for n, v in r["curve"].items()}
    if r["rep"] == "higgs":  # training sets of 256,000 and more examples from the complete file
        curve = {n: e for n, e in curve.items() if n < 78000}
        curve |= {int(n): e for n, e in read_json("higgs_complete").items()}
    return dict(sorted(curve.items()))


def large_tables():
    out, samples = {}, []
    for file in sorted(glob.glob(os.path.join(paths.CLASSIFIERS, "large_*.pkl"))):
        with open(file, "rb") as f:
            r = pickle.load(f)
        D, curve = ev.with_interval(ev.dataset_table(r["samples"])), learning_curve(r)
        *_, before, last = curve.values()
        lowest = min(curve.values())
        out[r["rep"]] = dict(
            classes=r["C"],
            rows=r["N"],
            estimate=percent(D[BERPFN]),
            lower=percent(D.lower),
            upper=percent(D.upper),
            cover_hart=percent(D[COVER_HART]),
            learning_curve_limit=percent(D["limit"]),
            curve={n: 100 * e for n, e in curve.items()},
            largest=100 * last,
            lowest=100 * lowest,
            still_decreasing=bool(100 * (before - last) >= 0.3),
            below_interval=[bool(last < v) for v in D.lower],
            above_interval=[bool(last > v) for v in D.upper],
            above_interval_4000=[bool(e > u) for e, u in zip(D.error_4000, D.upper)],
        )
        decrease = pd.DataFrame(dict(rep=r["rep"], observed=D.error_4000 - lowest))
        for name, column in (("BER-PFN", BERPFN), ("Cover-Hart", COVER_HART), ("learning curve", "limit")):
            decrease[name] = D.error_4000 - D[column]
        samples.append(decrease)
    m = pd.concat(samples).groupby("rep").mean()
    predictions = [c for c in m if c != "observed"]
    decrease = dict(
        rank_correlation={k: float(spearmanr(m[k], m.observed)[0]) for k in predictions},
        mean_error={k: percent((m[k] - m.observed).abs()) for k in predictions},
    )
    return out, decrease


if __name__ == "__main__":
    tables, decrease = large_tables()
    out = dict(representations=representations(), tables=tables, decrease_of_the_error=decrease)
    with open(os.path.join(paths.RESULTS, "classifier_comparison.json"), "w") as f:
        json.dump(out, f, indent=1)
    for group in ("representations", "tables"):
        columns = [
            "estimate",
            "lower",
            "upper",
            "cover_hart",
            "classifier" if group == "representations" else "largest",
        ]
        print(pd.DataFrame(out[group]).T[columns].astype(float).round(1).to_string())
