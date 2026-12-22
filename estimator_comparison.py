"""Comparison of all estimators on the main benchmarks.

Reports the errors by the size of the Bayes error and of the estimate, the errors after an affine correction fitted
on the other representations, constant estimates, rank correlations, interval scores and the errors on real and
human labels.

usage: python estimator_comparison.py      writes results/estimator_comparison.json
"""

import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

import evaluation as ev
import paths
from benchmark_tools import TEST, load, load_tasks
from evaluation import BERPFN, COVER_HART, FURTHER_ESTIMATORS, METHODS, mean_error
from pools import SELECTION

ALL = METHODS + FURTHER_ESTIMATORS
REAL = ("recurring_inputs", "cifar10h", "cifar10h_pools", "annotated_images")


def by_target(error, D):
    """Mean error on all datasets, for Bayes errors of at most 7% and of at least 15%."""
    small, large = error[D.target <= 0.07], error[D.target >= 0.15]
    return dict(all=float(error.mean()), small=float(small.mean()), large=float(large.mean()))


def absolute_error(D, values):
    return 100 * (values - D.ber).abs()


def corrected(D, method):
    """Affine correction of an estimator, fitted by least absolute error on the other representations."""
    out = pd.Series(0.0, index=D.index)
    for rep in D.rep.unique():
        m = D.rep == rep
        x, b = D[method][~m].to_numpy(), D.ber[~m].to_numpy()
        w = minimize(
            lambda w: np.abs(w[0] + w[1] * x - b).mean(),
            [0, 1],
            method="Nelder-Mead",
            options=dict(xatol=1e-5, fatol=1e-8, maxiter=4000),
        ).x
        out[m] = np.clip(w[0] + w[1] * D[method][m], 0, 1)
    return out


def by_estimate(D):
    """Errors for groups of datasets formed by the size of the estimate."""
    out = {}
    for name, lo, hi in (
        ("at most 5%", -1, 0.05),
        ("5 to 10%", 0.05, 0.10),
        ("10 to 20%", 0.10, 0.20),
        ("above 20%", 0.20, 1),
    ):
        g, h = (D[(D[m] > lo) & (D[m] <= hi)] for m in (BERPFN, COVER_HART))
        out[name] = dict(n=len(g), ber_pfn=mean_error(g, BERPFN), cover_hart_same_datasets=mean_error(g, COVER_HART))
        out[name] |= dict(n_cover_hart=len(h), cover_hart=mean_error(h, COVER_HART))
    return out


def best_constant(D):
    """Constant estimate in whole percentage points with the lowest mean error."""
    errors = {round(c, 2): float(absolute_error(D, c).mean()) for c in np.arange(0.01, 0.41, 0.01)}
    best = min(errors, key=errors.get)
    return dict(constant=best, error=errors[best])


def interval_score(D, lo, hi):
    """Score of a 90% interval: width plus a penalty for Bayes errors outside the interval."""
    outside = np.maximum(lo - D.ber, 0) + np.maximum(D.ber - hi, 0)
    return float((100 * (hi - lo) + 2000 * outside).mean())


def residual_interval(D, method):
    """Interval from the residual quantiles of an estimator on the other representations."""
    lo, hi = pd.Series(0.0, index=D.index), pd.Series(0.0, index=D.index)
    for rep in D.rep.unique():
        m = D.rep == rep
        a, b = np.quantile((D.ber - D[method])[~m], [0.05, 0.95])
        lo[m], hi[m] = np.clip(D[method][m] + a, 0, 1), np.clip(D[method][m] + b, 0, 1)
    return lo, hi


def interval_scores(D):
    zero = pd.Series(0.0, index=D.index)
    out = {
        "simulated calibration": interval_score(D, D.simulated_lower, D.simulated_upper),
        "real calibration": interval_score(D, D.real_lower, D.real_upper),
        "zero to Cover-Hart": interval_score(D, zero, D[COVER_HART]),
        "zero to classifier error": interval_score(D, zero, D["LR error"]),
    }
    for m in (BERPFN, COVER_HART):
        out[f"{m} with residual quantiles"] = interval_score(D, *residual_interval(D, m))
    return out


def estimators_from_inputs(semi, human):
    """Errors of the estimators that need the inputs (semi-synthetic datasets with 2,000 examples and CIFAR-10H)."""
    rows = load("classical_estimators")
    names = list(rows[0]["estimates"])
    E = pd.DataFrame([{k: v for k, v in r.items() if k != "estimates"} | r["estimates"] for r in rows])
    key = ["rep", "teacher", "target", "r"]
    S = E[E.group == "semi-synthetic"].drop(columns=["ber", "n"])
    S = S.merge(semi[semi.n == 2000][[*key, "ber", BERPFN, COVER_HART]], on=key).reset_index(drop=True)
    H = E[E.group == "CIFAR-10H"]
    out = {}
    for m in [BERPFN, COVER_HART, *names]:
        out[m] = by_target(absolute_error(S, S[m]), S)
        out[m]["corrected"] = by_target(absolute_error(S, corrected(S, m)), S)
        out[m]["cifar10h"] = mean_error(H if m in names else human, m)
    return out


def real_and_human_labels():
    """Mean error and mean rank of every method on datasets with real or human labels."""
    errors = {}
    for name in REAL:
        D = ev.table(name)
        errors[name] = 100 * D[METHODS].sub(D.ber, axis=0).abs()
    errors["all"] = pd.concat(errors.values())
    return {
        k: dict(n=len(e), error=e.mean().to_dict(), rank=e.rank(axis=1).mean().to_dict()) for k, e in errors.items()
    }


if __name__ == "__main__":
    semi, human = ev.semi_synthetic(), ev.table("cifar10h")
    synthetic = ev.dataset_table(load_tasks(*TEST)[2])
    noisy = ev.dataset_table(load("label_noise"))
    out = dict(estimators={})
    for m in ALL:
        distance = ev.range_distance(noisy, m)
        other = ~noisy.rep.isin(SELECTION)
        out["estimators"][m] = dict(
            synthetic=mean_error(synthetic.dropna(subset=[m]), m),
            semi_synthetic=by_target(absolute_error(semi, semi[m]), semi),
            corrected=by_target(absolute_error(semi, corrected(semi, m)), semi),
            rank_correlation=float(np.mean([spearmanr(g[m], g.ber)[0] for _, g in semi.groupby("rep")])),
            cifar10h=mean_error(human, m),
            label_noise_distance=float(distance.mean()),
            label_noise_inside=float((distance < 1e-9).mean()),
            label_noise_distance_other_representations=float(distance[other].mean()),
            label_noise_inside_other_representations=float((distance[other] < 1e-9).mean()),
        )
    out["by_estimate"] = by_estimate(semi)
    out["best_constant"] = dict(all=best_constant(semi), small=best_constant(semi[semi.target <= 0.07]))
    out["interval_score"] = interval_scores(semi)
    out["estimators_from_inputs"] = estimators_from_inputs(semi, human)
    out["real_and_human_labels"] = real_and_human_labels()
    with open(os.path.join(paths.RESULTS, "estimator_comparison.json"), "w") as f:
        json.dump(out, f, indent=1)
    columns = ["synthetic", "cifar10h", "rank_correlation", "label_noise_distance", "label_noise_inside"]
    print(pd.DataFrame(out["estimators"]).T[columns].astype(float).round(2).to_string())
