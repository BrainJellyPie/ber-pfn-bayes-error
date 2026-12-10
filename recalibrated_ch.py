"""Recalibrated Cover-Hart baselines trained on the same simulated tasks.

Each baseline is a corrector with the same settings as the ablations (one seed each, five seeds, learning rate 0.06) that sees only
the Cover-Hart anchor and the size/class statistics (plus the geometry statistics for the second variant).
Writes results_fullval/recalibrated_ch.json.
"""
import os, sys, json, pickle, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
import train_models as tm, analysis as an

CACHE = paths.WORK
RES = paths.RESULTS


def load_bank(names):
    rows = []
    for n in names:
        rows += pickle.load(open(f"{CACHE}/bank/{n}.pkl", "rb"))
    return rows, tm.tok_frame(rows), np.array([r["ber"] for r in rows])


tr_rows, Ttr, btr = load_bank(["train_s404", "train_s414"])
va_rows, Tva, bva = load_bank(["val_s505"])
te_rows, Tte, bte = load_bank(["test_s606"])
ES = np.arange(len(bva)) < len(bva) // 2
groups = list(tm.GROUPS)
SEEDS = (0, 1, 2, 3, 4)
mk = lambda sd, drop: tm.BERPFN(seeds=(sd,), quantiles=False, params={"learning_rate": 0.06}, drop=drop).fit(Ttr, btr, Tva[ES], bva[ES])
models = {}
for sd in SEEDS:
    models[("recalibrated CH", sd)] = mk(sd, tuple(groups))
    models[("recalibrated CH + geometry", sd)] = mk(sd, tuple(g for g in groups if g != "geometry"))
pickle.dump(models, open(CACHE + "/models/recalibrated_ch.pkl", "wb"))


def load_suite(name):
    rows = []
    for fn in sorted(os.listdir(CACHE + "/evals")):
        if fn.startswith(name + "_") and fn.endswith(".pkl"):
            rows += pickle.load(open(CACHE + "/evals/" + fn, "rb"))
    return rows


names = ("recalibrated CH", "recalibrated CH + geometry")
out = {"seeds": list(SEEDS), "synthetic": {k: [float(np.abs(models[(k, sd)].predict(Tte) - bte).mean() * 100) for sd in SEEDS] for k in names}}
out["synthetic"]["1NN Cover-Hart"] = float(np.abs(Tte["ch_1nn"].to_numpy() - bte).mean() * 100)
for suite, kind in (("teacher", "exact"), ("feebee", "interval"), ("c10h", "exact")):
    rows = load_suite(suite)
    T = tm.tok_frame(rows)
    out[suite] = {}
    for k in names:
        vals = []
        for sd in SEEDS:
            E = pd.DataFrame({k: models[(k, sd)].predict(T)}); vals.append(float(an.errors(E, rows, kind)[k].mean() * 100))
        out[suite][k] = vals
    E = pd.DataFrame({"ch": T["ch_1nn"].to_numpy()}); out[suite]["1NN Cover-Hart"] = float(an.errors(E, rows, kind)["ch"].mean() * 100)
json.dump(out, open(RES + "/recalibrated_ch.json", "w"), indent=1)
print(json.dumps({s: {k: (np.round(np.mean(v), 2) if isinstance(v, list) else round(v, 2)) for k, v in d.items()} for s, d in out.items() if isinstance(d, dict)}, indent=1, default=float))
