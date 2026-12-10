"""Assemble estimates from evaluation rows and compute metrics (MAE, interval distance, ranks, bootstrap ratios)."""
import numpy as np, pandas as pd
import berlib as bl
import train_models as tm

HEAVY = ["GHP lower (MST)", "KDE plug-in", "Classifier CV error (LR)", "Classifier soft labels (LR)"]
BASELINES = list(bl.CHEAP.keys()) + HEAVY
METHODS = ["BER-PFN", "BER-PFN-base"] + BASELINES


def estimates(rows, model, extra_models=None):
    T = tm.tok_frame(rows)
    E = pd.DataFrame(index=range(len(rows)))
    E["BER-PFN"] = model.predict(T)
    E["BER-PFN-base"] = [r.get("berpfn_base", np.nan) for r in rows]
    for k, v in bl.CHEAP.items():
        E[k] = T[v].to_numpy()
    for k in HEAVY:
        E[k] = [r["heavy"][k] if "heavy" in r else np.nan for r in rows]
    if extra_models:
        for name, m in extra_models.items():
            E[name] = m.predict(T)
    return E, T


def errors(E, rows, kind="exact"):
    """Absolute error to the exact BER, or distance to the interval [lo, hi] that contains it."""
    if kind == "exact":
        b = np.array([r["ber"] for r in rows])
        return (E.sub(b, axis=0)).abs()
    lo = np.array([r["lo"] for r in rows]); hi = np.array([r["hi"] for r in rows])
    return E.apply(lambda c: np.maximum(lo - c, 0) + np.maximum(c - hi, 0))


def best_baseline(err, pool=BASELINES):
    m = err[[c for c in pool if c in err and err[c].notna().all()]].mean()
    return m.idxmin()


def cluster_boot_ratio(err, a, b, clusters, B=4000, seed=0):
    rng = np.random.default_rng(seed)
    cl = pd.Series(clusters).astype(str).to_numpy(); u = np.unique(cl)
    sa = pd.Series(err[a].to_numpy()).groupby(cl).sum(); sb = pd.Series(err[b].to_numpy()).groupby(cl).sum()
    A = sa.reindex(u).to_numpy(); Bv = sb.reindex(u).to_numpy()
    idx = rng.integers(0, len(u), (B, len(u)))
    r = A[idx].sum(1) / np.maximum(Bv[idx].sum(1), 1e-12)
    return float(A.sum() / Bv.sum()), float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def cluster_boot_diff(err, a, b, clusters, B=4000, seed=0):
    """Mean error difference a - b (x100) with a cluster bootstrap 95% CI (for interval suites, where a ratio is undefined at 0)."""
    rng = np.random.default_rng(seed)
    cl = pd.Series(clusters).astype(str).to_numpy(); u = np.unique(cl)
    d = pd.Series((err[a] - err[b]).to_numpy()).groupby(cl); S = d.sum().reindex(u).to_numpy(); N = d.size().reindex(u).to_numpy()
    idx = rng.integers(0, len(u), (B, len(u)))
    r = S[idx].sum(1) / N[idx].sum(1) * 100
    return float(S.sum() / N.sum() * 100), float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def mean_rank(err, cols):
    return err[cols].rank(axis=1, method="average").mean()
