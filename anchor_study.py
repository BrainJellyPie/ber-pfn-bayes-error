"""Choice of the anchor and of the distance-resolved Cover-Hart statistics.

Compares single-seed correctors (same schedule as the ablations) that differ only in the anchor and in whether the
distance-resolved Cover-Hart statistics are added. The comparison uses the second half of the simulated validation
tasks (not used for early stopping) and the three development representations (MNIST, Fashion-MNIST, Letter).  Writes results_fullval/anchor_study.json.
"""
import os, sys, json, pickle, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
import train_models as tm

CACHE = paths.WORK
RES = paths.RESULTS
DEV = ("mnist", "fashion", "letter")


def bank(names):
    rows = sum((pickle.load(open(f"{CACHE}/bank/{n}.pkl", "rb")) for n in names), [])
    return tm.tok_frame(rows), np.array([r["ber"] for r in rows]), rows


Ttr, btr, _ = bank(["train_s404", "train_s414"])
Tva, bva, _ = bank(["val_s505"])
ES = np.arange(len(bva)) < len(bva) // 2; SEL = ~ES
tt = [r for r in pickle.load(open(CACHE + "/evals/teacher_tab.pkl", "rb")) if r["rep"] in DEV]
fb = [r for r in pickle.load(open(CACHE + "/evals/feebee_tab.pkl", "rb")) if r["rep"] in DEV]
Tt, bt = tm.tok_frame(tt), np.array([r["ber"] for r in tt])
Tf, lo, hi = tm.tok_frame(fb), np.array([r["lo"] for r in fb]), np.array([r["hi"] for r in fb])

variants = {"CH(e1) anchor": dict(anchor="ch_1nn", derived=False),
            "CH(e1) anchor + distance-CH tokens": dict(anchor="ch_1nn", derived=True),
            "distance-resolved CH anchor": dict(anchor="ch_q1", derived=True)}
out = {}
for name, kw in variants.items():
    m = tm.BERPFN(seeds=(0,), quantiles=False, params={"learning_rate": 0.06}, **kw).fit(Ttr, btr, Tva[ES], bva[ES])
    pv, pt, pf = m.predict(Tva[SEL]), m.predict(Tt), m.predict(Tf)
    d = np.maximum(lo - pf, 0) + np.maximum(pf - hi, 0)
    out[name] = {"val_mae": float(np.abs(pv - bva[SEL]).mean() * 100), "val_bias": float((pv - bva[SEL]).mean() * 100),
                 "dev_teacher_mae": float(np.abs(pt - bt).mean() * 100), "dev_teacher_bias": float((pt - bt).mean() * 100),
                 "dev_feebee_dist": float(d.mean() * 100), "dev_feebee_inside": float((d <= 1e-9).mean()),
                 "dev_feebee_below": float((pf < lo - 1e-9).mean()), "iters": int(m.models[0].best_iteration_)}
    print(name, {k: round(v, 3) for k, v in out[name].items()}, flush=True)
for name, col in (("raw CH(e1)", "ch_1nn"), ("raw distance-resolved CH", "ch_q1")):
    a_v, a_t, a_f = (tm.add_derived(T)[col].to_numpy() for T in (Tva[SEL], Tt, Tf))
    d = np.maximum(lo - a_f, 0) + np.maximum(a_f - hi, 0)
    out[name] = {"val_mae": float(np.abs(a_v - bva[SEL]).mean() * 100), "val_bias": float((a_v - bva[SEL]).mean() * 100),
                 "dev_teacher_mae": float(np.abs(a_t - bt).mean() * 100), "dev_teacher_bias": float((a_t - bt).mean() * 100),
                 "dev_feebee_dist": float(d.mean() * 100), "dev_feebee_inside": float((d <= 1e-9).mean()), "dev_feebee_below": float((a_f < lo - 1e-9).mean())}
    print(name, {k: round(v, 3) for k, v in out[name].items()}, flush=True)
os.makedirs(RES, exist_ok=True)
json.dump(out, open(RES + "/anchor_study.json", "w"), indent=1)
