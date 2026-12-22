"""BER-PFN: a gradient-boosted corrector of the Cover-Hart estimate with a calibrated interval."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from dataset_statistics import cover_hart

GROUPS = {
    "multi-k": lambda c: c.startswith(("err_", "plug_", "dis_", "pd_")) and c != "err_1",
    "agreement": lambda c: c.startswith(("agq", "ag0_", "ag1_", "aglt_")),
    "learning-curve": lambda c: c.startswith(("lc", "inf_")) or c == "ch_inf",
    "geometry": lambda c: c.startswith(("id_", "mlr")),
    "spanning-tree": lambda c: c in ("mst_cross", "ghp_knn"),
    "linear-model": lambda c: c.startswith("lda_"),
    "distance-resolved": lambda c: c.startswith(("e1q", "d10q", "e1_dcorr", "ch_q")),
}
ERROR_RATES = ("err_", "plug_", "dis_", "pd_", "lc", "inf_", "ch_", "lda_", "e1q", "d10q", "ghp_knn", "mst_cross")
ONE_MODEL = dict(quantiles=False, params=dict(learning_rate=0.06))  # single models of the comparisons


def is_error_rate(name):
    return name.startswith(ERROR_RATES) and name not in ("lc_exp", "lc_slope")


def statistics_table(rows):
    """Table with the summary statistics of a list of datasets."""
    return pd.DataFrame([r["statistics"] for r in rows])


def add_distance_resolved(T):
    """Cover-Hart estimates from the 1NN error of the examples with the closest quarter and half of the neighbors."""
    if "ch_q1" in T:
        return T
    C = T["C"].to_numpy(float)
    e1, e2 = T["e1q1"].to_numpy(), T["e1q2"].to_numpy()
    return T.assign(ch_q1=cover_hart(e1, C), ch_q12=cover_hart((e1 + e2) / 2, C))


def anchor_values(T, anchor):
    if anchor == "none":
        return np.zeros(len(T))
    if anchor == "median":
        return np.median(T[["ch_1nn", "ch_inf", "plug_sqrt", "lda_plug"]].to_numpy(), axis=1)
    return T[anchor].to_numpy()


def inputs(T, anchor="ch_1nn", without=(), distance_resolved=True):
    """Inputs of the corrector, the anchor and the largest possible Bayes error 1 - 1/C.

    Each error rate also enters after division by 1 - 1/C and as the scaled difference to the anchor."""
    T = add_distance_resolved(T) if distance_resolved else T.copy()
    names = [c for c in T.columns if not any(GROUPS[g](c) for g in without)]
    limit = 1 - 1 / T["C"].to_numpy()
    a = anchor_values(T, anchor)
    relative = {}
    for c in filter(is_error_rate, names):
        relative[c + "_scaled"] = T[c] / limit
        if anchor != "none":
            relative[c + "_difference"] = (T[c] - a) / limit
    return pd.concat([T[names], pd.DataFrame(relative)], axis=1), a, limit


class BERPFN:
    """Estimator of the Bayes error from the summary statistics of a dataset.

    anchor             statistic that the corrector starts from ("ch_1nn", "ch_q1", "median" or "none")
    without            groups of statistics that are left out
    distance_resolved  whether the distance-resolved Cover-Hart estimates are added
    seeds              random seeds of the correctors whose mean is the estimate
    quantiles          whether the models of the 5% and 95% quantiles are fitted"""

    def __init__(
        self, anchor="ch_1nn", without=(), distance_resolved=True, seeds=(0, 1, 2, 3, 4), quantiles=True, params=None
    ):
        self.anchor, self.without, self.distance_resolved = anchor, tuple(without), distance_resolved
        self.seeds, self.quantiles = seeds, quantiles
        self.params = dict(
            n_estimators=4000,
            learning_rate=0.03,
            num_leaves=63,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=1.0,
            verbose=-1,
            n_jobs=1,
        )
        self.params.update(params or {})

    def _inputs(self, T):
        X, a, limit = inputs(T, self.anchor, self.without, self.distance_resolved)
        return X, np.asarray(a), limit

    def fit(self, T, ber, T_stop, ber_stop):
        """Fit on simulated tasks; the second set of tasks decides when the training stops."""
        X, a, limit = self._inputs(T)
        X_stop, a_stop, limit_stop = self._inputs(T_stop)
        y, y_stop = (np.asarray(ber) - a) / limit, (np.asarray(ber_stop) - a_stop) / limit_stop
        self.names = list(X.columns)

        def model(seed, metric=None, **objective):
            m = lgb.LGBMRegressor(random_state=seed, **objective, **self.params)
            stop = lgb.early_stopping(150, verbose=False)
            return m.fit(X, y, eval_X=X_stop, eval_y=y_stop, eval_metric=metric, callbacks=[stop])

        self.models = [model(s, objective="huber", alpha=0.02) for s in self.seeds]
        if self.quantiles:
            self.quantile_models = {q: model(0, "quantile", objective="quantile", alpha=q) for q in (0.05, 0.95)}
        return self

    def predict(self, T):
        """Estimates between zero and one minus the largest class share."""
        X, a, limit = self._inputs(T)
        correction = np.mean([m.predict(X[self.names]) for m in self.models], axis=0)
        return np.clip(a + limit * correction, 0, T["emax"].to_numpy())

    def quantile_range(self, T):
        """Predicted 5% and 95% quantiles before the calibration."""
        X, a, limit = self._inputs(T)
        ends = [a + limit * self.quantile_models[q].predict(X[self.names]) for q in (0.05, 0.95)]
        return np.minimum(*ends), np.maximum(*ends)

    def calibrate(self, T, ber, level=0.9):
        """Conformal widening of the quantile range on separate simulated tasks."""
        lo, hi = self.quantile_range(T)
        scores = np.maximum(lo - ber, ber - hi)
        n = len(scores)
        self.widening = float(np.quantile(scores, min(1.0, np.ceil((n + 1) * level) / n)))

    def interval(self, T):
        """90% interval calibrated on simulated tasks."""
        lo, hi = self.quantile_range(T)
        return np.clip(lo - self.widening, 0, None), np.clip(hi + self.widening, 0, T["emax"].to_numpy())
