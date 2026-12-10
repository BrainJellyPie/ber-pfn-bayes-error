"""BER-PFN corrector: design matrix, LightGBM residual model, quantile heads, conformal calibration."""
import numpy as np, pandas as pd
import lightgbm as lgb

META = ["logn", "C", "logC", "lognpc", "prior_ent", "prior_max", "prior_min", "emax"]
GROUPS = {
    "multi-k": lambda c: (c.startswith(("err_", "plug_", "dis_", "pd_")) and c not in ("err_1",)),
    "agreement": lambda c: c.startswith(("agq", "ag0_", "ag1_", "aglt_")),
    "learning-curve": lambda c: c.startswith(("lc", "inf_")) or c in ("ch_inf",),
    "geometry": lambda c: c.startswith(("id_", "mlr")),
    "mst": lambda c: c in ("mst_cross", "ghp_knn"),
    "lda": lambda c: c.startswith("lda_"),
    "distance": lambda c: c.startswith(("e1q", "d10q", "e1_dcorr", "ch_q")),
}
ERRLIKE = lambda c: c.startswith(("err_", "plug_", "dis_", "pd_", "lc", "inf_", "ch_", "lda_", "e1q", "d10q")) and c not in ("lc_exp", "lc_slope") or c in ("ghp_knn", "mst_cross")


def tok_frame(rows):
    return pd.DataFrame([r["tok"] for r in rows])


def _ch(e, C):
    """Vectorised Cover-Hart lower bound (C - 1)/C * (1 - sqrt(1 - C/(C - 1) e))."""
    e = np.minimum(np.asarray(e, float), (C - 1) / C)
    return (C - 1) / C * (1 - np.sqrt(np.maximum(0.0, 1 - C / (C - 1) * e)))


def add_derived(T):
    """Distance-resolved Cover-Hart: CH applied to the 1NN error of the closest quarter (and half) of nearest-neighbour pairs,
    which sit nearest the asymptotic regime where the Cover-Hart relation holds."""
    if "e1q1" in T and "ch_q1" not in T:
        C = T["C"].to_numpy().astype(float)
        T = T.assign(ch_q1=_ch(T["e1q1"].to_numpy(), C), ch_q12=_ch((T["e1q1"].to_numpy() + T["e1q2"].to_numpy()) / 2, C))
    return T


def anchor_of(T, kind):
    if kind == "ch_1nn":
        return T["ch_1nn"].to_numpy()
    if kind == "ch_q1":
        return T["ch_q1"].to_numpy()
    if kind == "median4":
        return np.median(T[["ch_1nn", "ch_inf", "plug_sqrt", "lda_plug"]].to_numpy(), axis=1)
    if kind == "none":
        return np.zeros(len(T))
    raise ValueError(kind)


def design(T, anchor="ch_1nn", drop=(), derived=True):
    T = add_derived(T) if derived else T.copy()
    if anchor == "ch_q1" and "distance" in drop:
        anchor = "ch_1nn"   # without distance tokens the distance-resolved anchor is unavailable
    cols = [c for c in T.columns if not any(GROUPS[g](c) for g in drop)]
    emax0 = 1 - 1 / T["C"].to_numpy()
    a = anchor_of(T, anchor)
    X = T[cols].copy()
    for c in cols:
        if ERRLIKE(c):
            X[c + "~n"] = T[c] / emax0
            if anchor != "none":
                X[c + "~d"] = (T[c] - a) / emax0
    return X, a, emax0


class BERPFN:
    def __init__(self, anchor="ch_1nn", drop=(), objective="huber", seeds=(0, 1, 2), n_estimators=4000, quantiles=True, params=None, derived=True):
        self.anchor, self.drop, self.objective, self.seeds, self.derived = anchor, tuple(drop), objective, seeds, derived
        self.n_estimators, self.quantiles = n_estimators, quantiles
        self.params = dict(learning_rate=0.03, num_leaves=63, min_child_samples=30, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.7, reg_lambda=1.0, verbose=-1, n_jobs=1)
        if params:
            self.params.update(params)

    def _xy(self, T, ber=None):
        X, a, e = design(T, self.anchor, self.drop, self.derived)
        y = None if ber is None else (np.asarray(ber) - a) / e
        return X, y, a, e

    def fit(self, Ttr, btr, Tva, bva):
        Xtr, ytr, _, _ = self._xy(Ttr, btr); Xva, yva, _, _ = self._xy(Tva, bva)
        self.cols = list(Xtr.columns)
        self.models = []
        for s in self.seeds:
            kw = dict(objective=self.objective, n_estimators=self.n_estimators, random_state=s, **self.params)
            if self.objective == "huber":
                kw["alpha"] = 0.02
            m = lgb.LGBMRegressor(**kw)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(150, verbose=False)])
            self.models.append(m)
        if self.quantiles:
            self.q = {}
            for q in (0.05, 0.95):
                m = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=self.n_estimators, random_state=0, **self.params)
                m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="quantile", callbacks=[lgb.early_stopping(150, verbose=False)])
                self.q[q] = m
        return self

    def predict(self, T, clip=True):
        X, _, a, e = self._xy(T)
        X = X[self.cols]
        r = np.mean([m.predict(X) for m in self.models], axis=0)
        p = a + e * r
        if clip:
            p = np.clip(p, 0, T["emax"].to_numpy())
        return p

    def predict_interval(self, T):
        X, _, a, e = self._xy(T); X = X[self.cols]
        lo = a + e * self.q[0.05].predict(X); hi = a + e * self.q[0.95].predict(X)
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        return lo, hi

    def calibrate(self, Tcal, bcal, alpha=0.1):
        """Split-conformal (CQR) widening of the quantile interval on held-out synthetic tasks."""
        lo, hi = self.predict_interval(Tcal); b = np.asarray(bcal)
        s = np.maximum(lo - b, b - hi); n = len(s)
        self.cq = float(np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)))
        return self.cq

    def conformal(self, T):
        lo, hi = self.predict_interval(T)
        return np.clip(lo - self.cq, 0, None), np.clip(hi + self.cq, 0, T["emax"].to_numpy())

    def importance(self):
        g = np.mean([m.booster_.feature_importance("gain") for m in self.models], axis=0)
        return pd.Series(g, index=self.cols)
