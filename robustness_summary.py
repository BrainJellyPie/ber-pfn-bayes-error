"""Summary of the benchmarks with chosen Bayes errors and of the variants of the recurring inputs.

usage: python robustness_summary.py      writes results/robustness.json
"""

import json
import os

import numpy as np
import pandas as pd

import evaluation as ev
import paths
from evaluation import BASE, BERPFN, COVER_HART, mean_error
from pools import SELECTION

QUARTER, HALF, DIMENSION = "Cover-Hart, closest quarter", "Cover-Hart, closest half", "dimension-based limit"
RATIO_UNITS = dict(
    semi_synthetic="rep",
    further_representations="rep",
    recurring_inputs="rep",
    noisy_teacher="rep",
    other_teachers="rep",
    two_classes="rep",
    annotated_images="rep",
    photon_counts="target",
)


def read_results(name):
    with open(os.path.join(paths.RESULTS, name + ".json")) as f:
        return json.load(f)


def table(name):
    """Table of a benchmark in which one minus the largest class share serves as a further estimate."""
    return ev.table(name).rename(columns=dict(largest_error="class share"))


def coverage(D):
    return float(ev.covered(D).mean())


def best_constant(D):
    """Constant estimate with the lowest mean error."""
    grid = np.arange(0.0025, 0.5, 0.0025)
    errors = [100 * np.abs(D.ber - c).mean() for c in grid]
    i = int(np.argmin(errors))
    return dict(constant=float(100 * grid[i]), error=float(errors[i]))


def same_order(D, keys, method, ratio=1.9):
    """Share of pairs of datasets in a group with clearly different Bayes errors that the estimates order correctly."""
    correct = []
    for _, g in D.groupby(keys) if keys else [("all", D)]:
        b, v = g.ber.to_numpy(), g[method].to_numpy()
        i, j = np.triu_indices(len(g), 1)
        different = np.maximum(b[i], b[j]) >= ratio * np.minimum(b[i], b[j])
        i, j = i[different], j[different]
        correct.append(np.where(v[i] == v[j], 0.5, (v[i] < v[j]) == (b[i] < b[j])))
    correct = np.concatenate(correct)
    return dict(share=float(correct.mean()), pairs=len(correct))


def small_errors():
    D = table("small_errors")
    methods = (BERPFN, BASE, COVER_HART, QUARTER, HALF, DIMENSION)
    means = 100 * D.groupby("target")[["ber", *methods]].mean()
    return dict(
        n=len(D),
        error={m: mean_error(D, m) for m in methods},
        error_by_target={str(t): {m: mean_error(g, m) for m in methods} for t, g in D.groupby("target")},
        mean_estimate={str(t): r.to_dict() for t, r in means.iterrows()},
        slope={m: float(np.polyfit(means.ber, means[m], 1)[0]) for m in methods},
        best_constant=best_constant(D),
        coverage=coverage(D),
        same_order={
            m: dict(all=same_order(D, None, m), same_inputs=same_order(D, ["rep", "teacher"], m)) for m in methods
        },
    )


def recurring_variants():
    D = table("recurring_variants")
    out = {}
    for (shares, added), g in D.groupby(["shares", "added"]):
        s = ev.summary(g)
        s["error"]["class share"] = mean_error(g, "class share")
        s["roughness"] = float(g.roughness.mean())
        out[f"{shares}, {added} added features"] = s
    return out


def stations():
    out = {}
    for k, g in ev.table("stations").groupby("stations"):
        out[str(k)] = dict(
            n=len(g),
            ber=float(100 * g.ber.mean()),
            sample_ber=float(100 * g.sample_ber.mean()),
            sample_ber_sd=float(100 * g.sample_ber.std()),
            estimate=float(100 * g[BERPFN].mean()),
            estimate_sd=float(100 * g[BERPFN].std()),
            error=mean_error(g, BERPFN),
            cover_hart=mean_error(g, COVER_HART),
            error_to_sample=float(100 * (g[BERPFN] - g.sample_ber).abs().mean()),
            coverage=coverage(g),
        )
    return out


def large_tables_at_classifier():
    """Estimates at a Bayes error equal to the classifier error, compared with the estimates on the real labels."""
    real = read_results("classifier_comparison")["tables"]
    out = {}
    for name, g in ev.table("large_tables_at_classifier").groupby("rep"):
        estimate = 100 * g[BERPFN]
        out[name] = dict(
            n=len(g),
            ber=float(100 * g.ber.mean()),
            real_labels=real[name]["estimate"],
            median=float(estimate.median()),
            minimum=float(estimate.min()),
            as_low_as_real_labels=float((estimate <= real[name]["estimate"]).mean()),
        )
    return out


def crossing(x, estimates, errors):
    """Bayes error at which an increasing curve of estimates reaches x."""
    return float(np.interp(x, np.maximum.accumulate(estimates), errors)) if estimates[-1] > x else None


def below_classifier():
    """Estimates at several Bayes errors below the classifier error and the Bayes errors that fit the real labels."""
    real = read_results("classifier_comparison")["representations"]
    D, equal = ev.table("below_classifier"), ev.table("at_classifier")
    equal = equal[equal.teacher.isin(("lin", "mlp"))].assign(share=1.0)
    out = dict(n=len(D), error=mean_error(D, BERPFN), cover_hart=mean_error(D, COVER_HART), coverage=coverage(D))
    for rep, g in pd.concat([D, equal]).groupby("rep"):
        if rep not in set(D.rep):
            continue
        x = real[rep]["estimate"]
        shares = {}
        for share, h in g.groupby("share"):
            e = 100 * h[BERPFN]
            shares[str(share)] = dict(
                n=len(h),
                ber=float(100 * h.ber.mean()),
                median=float(e.median()),
                quantiles=[float(e.quantile(q)) for q in (0.05, 0.95)],
                as_low_as_real_labels=float((e <= x).mean()),
                error=mean_error(h, BERPFN),
                cover_hart=mean_error(h, COVER_HART),
            )
        ber = [s["ber"] for s in shares.values()]
        out[rep] = dict(
            real_labels=x,
            classifier=real[rep]["classifier"],
            shares=shares,
            matching_bayes_error=crossing(x, [s["median"] for s in shares.values()], ber),
            largest_compatible_bayes_error=crossing(x, [s["quantiles"][0] for s in shares.values()], ber),
        )
    return out


def error_ratios():
    """Ratios of the mean errors of BER-PFN and Cover-Hart with 95% bootstrap intervals."""
    out = {}
    for name, unit in RATIO_UNITS.items():
        D = ev.table(name)
        out[name] = ev.error_ratio(D, D[unit])
        if name == "semi_synthetic":
            other = D[~D.rep.isin(SELECTION)]
            out["semi_synthetic, other representations"] = ev.error_ratio(other, other.rep)
            for label, g in (("at most 7%", D[D.target <= 0.07]), ("at least 15%", D[D.target >= 0.15])):
                out[f"semi_synthetic, {label}"] = ev.error_ratio(g, g.rep)
    D = ev.table("cifar10h")
    out["cifar10h"] = ev.error_ratio(D, D.rep + " " + D.n.astype(str))
    D = ev.table("cifar10h_pools")
    out["cifar10h_pools"] = ev.error_ratio(D, D.rep + " " + D.target.astype(str))
    return out


def shifts():
    """Changes of the estimates under transformations that keep the Bayes error."""
    D = ev.table("preprocessing")
    key = ["rep", "target"]
    original = D[D.transformation == "original"].set_index(key)
    out = {}
    for name, g in D.groupby("transformation"):
        change = 100 * (g.set_index(key).loc[original.index, [BERPFN, COVER_HART]] - original[[BERPFN, COVER_HART]])
        out[name] = {m: dict(mean=float(change[m].mean()), absolute=float(change[m].abs().mean())) for m in change}
    return out


if __name__ == "__main__":
    out = dict(
        small_errors=small_errors(),
        recurring_variants=recurring_variants(),
        stations=stations(),
        large_tables_at_classifier=large_tables_at_classifier(),
        below_classifier=below_classifier(),
        transformations=shifts(),
        error_ratios=error_ratios(),
    )
    for name in ("many_classes", "annotated_images_dino"):
        D = ev.table(name)
        out[name] = {rep: ev.summary(g) for rep, g in D.groupby("rep")} | dict(all=ev.summary(D))
    R = table("recurring_inputs")
    out["class_share"] = {
        rep: {m: mean_error(g, m) for m in (BERPFN, BASE, "class share")} for rep, g in [*R.groupby("rep"), ("all", R)]
    }
    with open(os.path.join(paths.RESULTS, "robustness.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["error_ratios"], indent=1))
