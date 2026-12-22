"""Intervals of simpler estimators, calibrated in the same way as the 90% interval of BER-PFN.

  1NN Cover-Hart  both ends equal to the estimate before the calibration
  BER-PFN-base    both ends equal to the estimate; the simulated calibration uses the 400 test tasks with this estimate
  recalibrated    quantile models that receive only the Cover-Hart estimate and the size and class statistics

usage: python interval_baselines.py      writes results/interval_baselines.json
"""

import json
import os
import pickle

import numpy as np
import pandas as pd

import evaluation as ev
import paths
from benchmark_tools import CALIBRATION, TEST, TRAINING, VALIDATION, load, load_tasks
from berpfn import BERPFN, GROUPS, statistics_table
from chosen_bayes_errors import LARGE_TABLES
from evaluation import BASE, COVER_HART, EndCalibration, conformal_quantile

RECALIBRATED = "recalibrated Cover-Hart"
BENCHMARKS = (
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
    "below_classifier",
)


class SimpleIntervals:
    """Calibration of the three simpler intervals on simulated tasks and on the semi-synthetic benchmark."""

    def __init__(self):
        T, ber, _ = load_tasks(*TRAINING)
        T_val, ber_val, _ = load_tasks(*VALIDATION)
        T_cal, ber_cal, _ = load_tasks(*CALIBRATION)
        stop = len(ber_val) // 2
        self.model = BERPFN(seeds=(0,), without=tuple(GROUPS)).fit(T, ber, T_val[:stop], ber_val[:stop])
        self.model.calibrate(T_cal, ber_cal)
        base = [r for r in load_tasks(*TEST)[2] if "berpfn_base" in r]
        self.widening = {
            COVER_HART: conformal_quantile(np.abs(T_cal["ch_1nn"].to_numpy() - ber_cal), 0.1),
            BASE: conformal_quantile(np.array([abs(r["berpfn_base"] - r["ber"]) for r in base]), 0.1),
            RECALIBRATED: self.model.widening,
        }
        rows, D = load("semi_synthetic"), ev.semi_synthetic()
        self.reference = {m: self.ends(rows, D, m).assign(rep=D.rep, ber=D.ber) for m in self.widening}

    def ends(self, rows, D, method):
        """Estimate and both ends before the calibration."""
        if method != RECALIBRATED:
            return pd.DataFrame(dict(estimate=D[method], lo=D[method], hi=D[method]))
        T = statistics_table(rows)
        lo, hi = self.model.quantile_range(T)
        return pd.DataFrame(dict(estimate=self.model.predict(T), lo=lo, hi=hi))

    def interval(self, rows, D, method):
        """Calibrated lower and upper ends."""
        E, q, reference = self.ends(rows, D, method), self.widening[method], self.reference[method]
        lower = np.clip(E.lo - q, 0, None)
        upper = np.clip(np.minimum(E.hi + q, D.highest), 0, None)
        for rep in D.rep.unique():
            m, other = D.rep == rep, reference[reference.rep != rep]
            calibration = EndCalibration().fit(other.estimate, other.lo, other.hi, other.ber)
            lo, hi = calibration.apply(E.estimate[m], E.lo[m], E.hi[m], D.highest[m])
            lower[m], upper[m] = np.minimum(lower[m], lo), np.maximum(upper[m], hi)
        return lower, upper


def properties(ber, lower, upper, rep):
    """Coverage, width and how often errors 5 and 10 percentage points above the Bayes error lie above the interval."""
    inside = (lower <= ber + 1e-12) & (ber <= upper + 1e-12)
    return dict(
        n=len(ber),
        coverage=float(inside.mean()),
        lowest_coverage=float(inside.groupby(rep).mean().min()),
        width=float(100 * (upper - lower).mean()),
        above_5=float((ber + 0.05 > upper).mean()),
        above_10=float((ber + 0.10 > upper).mean()),
    )


if __name__ == "__main__":
    simple = SimpleIntervals()
    out = {}
    synthetic = [dict(r, rep="synthetic") for r in load_tasks(*TEST)[2] if "berpfn_base" in r]
    for name in ("synthetic", *BENCHMARKS):
        rows = synthetic if name == "synthetic" else load(name)
        D = ev.with_interval(ev.dataset_table(rows))
        out[name] = {ev.BERPFN: properties(D.ber, D.lower, D.upper, D.rep)}
        for m in simple.widening:
            out[name][m] = properties(D.ber, *simple.interval(rows, D, m), D.rep)
        print(name, {m: (round(v["coverage"], 3), round(v["width"], 1)) for m, v in out[name].items()})
    out["large_tables"] = {}
    for name in LARGE_TABLES:
        with open(os.path.join(paths.CLASSIFIERS, f"large_{name}.pkl"), "rb") as f:
            rows = pickle.load(f)["samples"]
        D = ev.with_interval(ev.dataset_table(rows))
        ends = {ev.BERPFN: (D.lower, D.upper)} | {m: simple.interval(rows, D, m) for m in (COVER_HART, RECALIBRATED)}
        out["large_tables"][name] = {m: [float(100 * v.mean()) for v in e] for m, e in ends.items()}
    with open(os.path.join(paths.RESULTS, "interval_baselines.json"), "w") as f:
        json.dump(out, f, indent=1)
