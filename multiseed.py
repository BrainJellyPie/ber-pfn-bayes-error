"""Repeat every ablation of make_results.py with several seeds.

Seed 0 is the ablation set written by make_results.py (models/ablations.pkl); this script trains seeds given on the command line with the same
settings (single model, learning rate 0.06, no quantiles) and evaluates each model on the synthetic test tasks (overall,
per left-out family and regime), the semi-synthetic benchmark, the label-noise benchmark and CIFAR-10H.
It also evaluates the seed-0 models, so that all seeds are summarized the same way.
Writes results_fullval/multiseed/seed<k>.json.
"""
import os, sys, json, pickle, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
import berlib as bl, train_models as tm, analysis as an

CACHE = paths.WORK
OUT = os.path.join(paths.RESULTS, "multiseed")
os.makedirs(OUT, exist_ok=True)
SEEDS = [int(s) for s in sys.argv[1].split(",")]


def load_bank(names):
    rows = []
    for n in names:
        rows += pickle.load(open(f"{CACHE}/bank/{n}.pkl", "rb"))
    T = tm.tok_frame(rows); b = np.array([r["ber"] for r in rows])
    meta = pd.DataFrame([{k: v for k, v in r.items() if k not in ("tok", "heavy")} for r in rows])
    return rows, T, b, meta


tr_rows, Ttr, btr, Mtr = load_bank(["train_s404", "train_s414"])
va_rows, Tva, bva, Mva = load_bank(["val_s505"])
te_rows, Tte, bte, Mte = load_bank(["test_s606"])
ES = np.arange(len(bva)) < len(bva) // 2


def variants():
    v = {"full (1 seed)": {}}
    for g in tm.GROUPS:
        v[f"drop:{g}"] = dict(drop=(g,))
    v["no distance-CH tokens"] = dict(derived=False)
    v["anchor:distance-CH"] = dict(anchor="ch_q1"); v["anchor:none"] = dict(anchor="none"); v["anchor:median4"] = dict(anchor="median4")
    fam, vfam = Mtr.family.to_numpy(), Mva.family.to_numpy()
    for f in bl.FAMILIES:
        v[f"lofo:{f}"] = dict(mask=fam != f, vmask=vfam != f)
    v["prior:gmm-only"] = dict(mask=fam == "gmm", vmask=vfam == "gmm")
    v["prior:no-teacher"] = dict(mask=fam != "teacher", vmask=vfam != "teacher")
    v["prior:no-noise"] = dict(mask=Mtr.noise.to_numpy() == "none", vmask=Mva.noise.to_numpy() == "none")
    h_tr = Mtr["sub"].astype(str).str.contains("hier").to_numpy(); h_va = Mva["sub"].astype(str).str.contains("hier").to_numpy()
    v["prior:no-superclass"] = dict(mask=~h_tr, vmask=~h_va)
    perm = np.random.default_rng(0).permutation(len(btr))
    for k in (500, 1000, 2000, 4000, 8000):
        m = np.zeros(len(btr), bool); m[perm[:k]] = True; v[f"size:{k}"] = dict(mask=m)
    v["regime:C<=20"] = dict(mask=Mtr.C.to_numpy() <= 20, vmask=Mva.C.to_numpy() <= 20)
    v["regime:n<=1500"] = dict(mask=Mtr.n.to_numpy() <= 1500, vmask=Mva.n.to_numpy() <= 1500)
    v["regime:d<=12"] = dict(mask=Mtr.d.to_numpy() <= 12, vmask=Mva.d.to_numpy() <= 12)
    return v


def fit(seed, mask=None, vmask=None, **kw):
    m = mask if mask is not None else np.ones(len(btr), bool)
    vm = ES if vmask is None else (ES & vmask)
    return tm.BERPFN(seeds=(seed,), quantiles=False, params={"learning_rate": 0.06}, **kw).fit(Ttr[m], btr[m], Tva[vm], bva[vm])


def load_suite(name):
    rows = []
    for fn in sorted(os.listdir(CACHE + "/evals")):
        if fn.startswith(name + "_") and fn.endswith(".pkl"):
            rows += pickle.load(open(CACHE + "/evals/" + fn, "rb"))
    return rows


SUITES = {s: load_suite(s) for s in ("teacher", "feebee", "c10h")}
STOK = {s: tm.tok_frame(r) for s, r in SUITES.items()}
SUBSETS = {**{f"family:{f}": (Mte.family == f).to_numpy() for f in bl.FAMILIES},
           "regime:C>20": (Mte.C > 20).to_numpy(), "regime:n>1500": (Mte.n > 1500).to_numpy(), "regime:d>12": (Mte.d > 12).to_numpy()}


def evaluate(models):
    res = {}
    for k, m in models.items():
        p = m.predict(Tte); e = np.abs(p - bte)
        r = {"synthetic": float(e.mean() * 100)}
        if k in ("full (1 seed)",) or k.startswith("lofo:") or k.startswith("regime:"):
            r["subsets"] = {s: float(e[msk].mean() * 100) for s, msk in SUBSETS.items()}
        for s, rows in SUITES.items():
            E = pd.DataFrame({k: m.predict(STOK[s])})
            err = an.errors(E, rows, "interval" if s == "feebee" else "exact")[k]
            r[s] = float(err.mean() * 100)
            if s == "feebee":
                r["feebee_inside"] = float((err <= 1e-9).mean())
        res[k] = r
    return res


for seed in SEEDS:
    t0 = time.time()
    if seed == 0:
        models = pickle.load(open(CACHE + "/models/ablations.pkl", "rb"))
    else:
        models = {k: fit(seed, **kw) for k, kw in variants().items()}
    json.dump(evaluate(models), open(f"{OUT}/seed{seed}.json", "w"), indent=1)
    print("seed", seed, f"{time.time()-t0:.0f}s", flush=True)
