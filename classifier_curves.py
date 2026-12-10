"""Learning curves of reference classifiers on real labels.

For each representation, the labeled examples outside the pool (teacher part) plus one half of the pool form the
training candidates, and the other half of the pool is the test set; the halves are then swapped (two folds).
Classifiers: logistic regression with the inverse regularization chosen on a 20% hold-out of the training set, and a
one-hidden-layer network with 512 units and early stopping. For each training size m, the lower test error of the two
is recorded, averaged over the two folds. A power law e(m) = e_inf + b m^(-g) is fitted to these errors.
Writes results_fullval/classifier_curves.json.
"""
import os, sys, json, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import curve_fit
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
import real_suites as rs_

RES = paths.RESULTS
REPS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["c10_clip", "c10_rn18", "c100_clip", "agnews"]
SIZES = [1000, 2000, 4000, 8000]


def fit_lr(X, y, rs):
    idx = rs.permutation(len(y)); k = len(y) // 5; va, tr = idx[:k], idx[k:]
    best = None
    for C in (0.3, 3.0, 30.0):
        m = LogisticRegression(C=C, max_iter=500).fit(X[tr], y[tr]); e = (m.predict(X[va]) != y[va]).mean()
        if best is None or e < best[0]:
            best = (e, C)
    return LogisticRegression(C=best[1], max_iter=500).fit(X, y)


def errors(Xa, ya, Xb, yb, m, rs):
    sel = rs.permutation(len(ya))[:m]
    sc = StandardScaler().fit(Xa[sel]); Xs, Xt = sc.transform(Xa[sel]), sc.transform(Xb)
    e_lr = (fit_lr(Xs, ya[sel], rs).predict(Xt) != yb).mean()
    e_mlp = (MLPClassifier((512,), early_stopping=True, max_iter=200, random_state=0).fit(Xs, ya[sel]).predict(Xt) != yb).mean()
    return float(e_lr), float(e_mlp)


out = json.load(open(RES + "/classifier_curves.json")) if os.path.exists(RES + "/classifier_curves.json") else {}
for rep in REPS:
    Xp, yp, Xt, yt = rs_.load_raw(rep)[:4]
    rs = np.random.default_rng(0); half = rs.permutation(len(yp)); A, B = half[: len(yp) // 2], half[len(yp) // 2:]
    nmax = len(yt) + len(A)
    sizes = [m for m in SIZES if m < nmax] + [nmax]
    res = {m: [] for m in sizes}
    for fa, fb in ((A, B), (B, A)):
        Xa = np.vstack([Xt, Xp[fa]]); ya = np.concatenate([yt, yp[fa]])
        for m in sizes:
            res[m].append(errors(Xa, ya, Xp[fb], yp[fb], m, np.random.default_rng(m)))
    lr = np.array([np.mean([r[0] for r in res[m]]) for m in sizes]); mlp = np.array([np.mean([r[1] for r in res[m]]) for m in sizes])
    best = np.minimum(lr, mlp)
    f = lambda m, e, b, g: e + b * np.power(m, -g)
    try:
        p, _ = curve_fit(f, np.array(sizes, float), best, p0=[best[-1] * 0.8, 1.0, 0.5], bounds=([0, 0, 0.05], [1, 1e4, 2]), maxfev=20000)
        e_inf = float(p[0])
    except Exception:
        e_inf = None
    out[rep] = {"sizes": sizes, "lr": lr.tolist(), "mlp": mlp.tolist(), "best": best.tolist(), "e_inf": e_inf, "n_test": int(len(B))}
    print(rep, sizes, np.round(100 * best, 2), "e_inf", None if e_inf is None else round(100 * e_inf, 2), flush=True)
    json.dump(out, open(RES + "/classifier_curves.json", "w"), indent=1)
