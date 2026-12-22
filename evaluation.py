"""Estimates of all methods, the 90% interval of BER-PFN and error measures.

The interval reaches from the smaller lower end to the larger upper end of two calibrations of the predicted
quantiles. The first uses simulated tasks. The second uses the semi-synthetic benchmark without the evaluated
representation, treats estimates of at most 10% and above 10% separately and widens both ends independently (5%
each). The upper end is at most the upper 95% confidence limit of one minus the largest class share.
"""

import os
import pickle
from functools import lru_cache

import numpy as np
import pandas as pd

import paths
from baselines import FROM_DATA, FROM_STATISTICS
from benchmark_tools import load
from berpfn import statistics_table
from classical_estimators import from_statistics

BERPFN, BASE, COVER_HART = "BER-PFN", "BER-PFN-base", "1NN Cover-Hart"
METHODS = [BERPFN, BASE, *FROM_STATISTICS, *FROM_DATA]
FURTHER_ESTIMATORS = [
    "Cover-Hart, closest quarter",
    "Cover-Hart, closest half",
    *(f"Cover-Hart of the {k}NN error" for k in (3, 5, 7, 11, 15, 21)),
    "dimension-based limit",
    "plug-in ensemble",
]
GROUP_LIMIT = 0.10  # estimates of at most 10% and above 10% are calibrated separately


@lru_cache
def trained_model():
    with open(os.path.join(paths.MODELS, "berpfn.pkl"), "rb") as f:
        return pickle.load(f)


def estimates(rows, model=None):
    """Estimates of all methods for a list of datasets (one row per dataset)."""
    T = statistics_table(rows)
    E = pd.DataFrame({BERPFN: (model or trained_model()).predict(T)})
    E[BASE] = [r.get("berpfn_base", np.nan) for r in rows]
    for name, statistic in FROM_STATISTICS.items():
        E[name] = T[statistic].to_numpy()
    for name in FROM_DATA:
        E[name] = [r["baselines"][name] if "baselines" in r else np.nan for r in rows]
    return E.join(from_statistics(T))


def conformal_quantile(scores, alpha):
    scores = np.sort(scores)
    n = len(scores)
    return float(scores[min(int(np.ceil((n + 1) * (1 - alpha))), n) - 1])


class EndCalibration:
    """Calibration of the lower and the upper end of an interval for small and large estimates."""

    def fit(self, estimate, lo, hi, ber):
        estimate, lo, hi, ber = map(np.asarray, (estimate, lo, hi, ber))
        self.widening = {}
        for small in (True, False):
            m = (estimate <= GROUP_LIMIT) == small
            self.widening[small] = conformal_quantile((lo - ber)[m], 0.05), conformal_quantile((ber - hi)[m], 0.05)
        return self

    def apply(self, estimate, lo, hi, limit):
        estimate = np.asarray(estimate)
        low, high = np.array([self.widening[bool(e <= GROUP_LIMIT)] for e in estimate]).T
        lower = np.clip(np.minimum(lo - low, estimate), 0, None)
        return lower, np.clip(np.maximum(hi + high, estimate), 0, limit)


def dataset_table(rows):
    """Descriptions, estimates and predicted quantiles of datasets, with the interval calibrated on simulated tasks."""
    T, model = statistics_table(rows), trained_model()
    D = pd.DataFrame([{k: v for k, v in r.items() if np.isscalar(v)} for r in rows]).join(estimates(rows))
    share = T["emax"].to_numpy()  # one minus the largest class share
    D["largest_error"] = share
    D["highest"] = share + 1.645 * np.sqrt(share * (1 - share) / np.exp(T["logn"].to_numpy()))
    D["q05"], D["q95"] = model.quantile_range(T)
    D["simulated_lower"] = model.interval(T)[0]
    D["simulated_upper"] = np.clip(np.minimum(D.q95 + model.widening, D.highest), 0, None)
    return D


def with_interval(D, reference=None):
    """Add the calibration on real inputs and the combined 90% interval (columns lower and upper)."""
    reference = semi_synthetic() if reference is None else reference
    D[["real_lower", "real_upper"]] = 0.0
    for rep in D.rep.unique():
        m, other = D.rep == rep, reference[reference.rep != rep]
        calibration = EndCalibration().fit(other[BERPFN], other.q05, other.q95, other.ber)
        ends = calibration.apply(D[BERPFN][m], D.q05[m], D.q95[m], D.highest[m])
        D.loc[m, "real_lower"], D.loc[m, "real_upper"] = ends
    D["lower"] = np.minimum(D.simulated_lower, D.real_lower)
    D["upper"] = np.maximum(D.simulated_upper, D.real_upper)
    return D


@lru_cache
def semi_synthetic():
    """Table of the semi-synthetic benchmark, which also calibrates the interval on real inputs."""
    D = dataset_table(load("semi_synthetic"))
    return with_interval(D, reference=D)


def table(name):
    """Table of a stored benchmark with estimates and intervals."""
    return semi_synthetic().copy() if name == "semi_synthetic" else with_interval(dataset_table(load(name)))


def mean_error(D, method):
    """Mean absolute error in percentage points."""
    return float(100 * (D[method] - D.ber).abs().mean())


def covered(D, prefix=""):
    """Whether the interval contains the Bayes error."""
    return (D[prefix + "lower"] <= D.ber + 1e-12) & (D.ber <= D[prefix + "upper"] + 1e-12)


def bootstrap(numerator, denominator, units, resamples=4000, seed=0):
    """Ratio of two sums with a 95% interval from resampled units."""
    units = pd.Series(units).astype(str).to_numpy()
    a, b = (pd.Series(np.asarray(v, float)).groupby(units).sum().to_numpy() for v in (numerator, denominator))
    idx = np.random.default_rng(seed).integers(0, len(a), (resamples, len(a)))
    ratios = a[idx].sum(1) / np.maximum(b[idx].sum(1), 1e-12)
    return [float(a.sum() / b.sum()), *map(float, np.quantile(ratios, [0.025, 0.975]))]


def error_ratio(D, units, a=BERPFN, b=COVER_HART):
    """Ratio of the mean absolute errors of two methods with a 95% bootstrap interval."""
    return bootstrap((D[a] - D.ber).abs(), (D[b] - D.ber).abs(), units)


def range_distance(D, method):
    """Distance of the estimates to the Bayes-error range [low, high] in percentage points."""
    return 100 * np.maximum(np.maximum(D.low - D[method], D[method] - D.high), 0)


def summary(D):
    """Errors of all methods and the coverage and width of the intervals."""
    methods = [m for m in METHODS + FURTHER_ESTIMATORS if m in D and D[m].notna().all()]
    out = dict(n=len(D), bayes_error=[float(100 * D.ber.min()), float(100 * D.ber.max())])
    out["error"] = {m: mean_error(D, m) for m in methods}
    out["ratio"] = error_ratio(D, D.rep) if D.rep.nunique() > 1 else None
    out["bias"] = {m: float(100 * (D[m] - D.ber).mean()) for m in (BERPFN, COVER_HART)}
    for name, prefix in (("combined", ""), ("simulated", "simulated_"), ("real", "real_")):
        lo, hi = D[prefix + "lower"], D[prefix + "upper"]
        out[f"interval_{name}"] = dict(
            coverage=float(covered(D, prefix).mean()),
            width=float(100 * (hi - lo).mean()),
            entirely_below=float((hi < D.ber - 1e-12).mean()),
        )
    return out
