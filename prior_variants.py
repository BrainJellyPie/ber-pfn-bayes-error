"""Prior variants broken down by kind of task, for several seeds.

For each seed, the full prior and four reduced priors (Gaussian mixtures only, without teacher tasks, without label noise,
without superclass structure) are trained as in multiseed.py (single model, learning rate 0.06, no quantiles); seed 0 uses the
models written by make_results.py (models/ablations.pkl). Each model is evaluated on the synthetic test tasks by family, noise type and
superclass structure, and on the semi-synthetic benchmark by target Bayes error.
usage: python prior_variants.py 0,1,2,3,4      writes results_fullval/prior_variants/seed<k>.json
"""
import os, sys, json, pickle, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
import berlib as bl, train_models as tm, analysis as an

CACHE = paths.WORK
OUT = os.path.join(paths.RESULTS, "prior_variants")
os.makedirs(OUT, exist_ok=True)
SEEDS = [int(s) for s in sys.argv[1].split(",")]


def load_bank(names):
    rows = []
    for n in names:
        rows += pickle.load(open(f"{CACHE}/bank/{n}.pkl", "rb"))
    T = tm.tok_frame(rows); b = np.array([r["ber"] for r in rows])
    meta = pd.DataFrame([{k: v for k, v in r.items() if k not in ("tok", "heavy")} for r in rows])
    return rows, T, b, meta


_, Ttr, btr, Mtr = load_bank(["train_s404", "train_s414"])
_, Tva, bva, Mva = load_bank(["val_s505"])
_, Tte, bte, Mte = load_bank(["test_s606"])
ES = np.arange(len(bva)) < len(bva) // 2
fam, vfam = Mtr.family.to_numpy(), Mva.family.to_numpy()
h_tr = Mtr["sub"].astype(str).str.contains("hier").to_numpy(); h_va = Mva["sub"].astype(str).str.contains("hier").to_numpy()
VARIANTS = {"full (1 seed)": {}, "prior:gmm-only": dict(mask=fam == "gmm", vmask=vfam == "gmm"),
            "prior:no-teacher": dict(mask=fam != "teacher", vmask=vfam != "teacher"),
            "prior:no-noise": dict(mask=Mtr.noise.to_numpy() == "none", vmask=Mva.noise.to_numpy() == "none"),
            "prior:no-superclass": dict(mask=~h_tr, vmask=~h_va)}


def fit(seed, mask=None, vmask=None):
    m = mask if mask is not None else np.ones(len(btr), bool)
    vm = ES if vmask is None else (ES & vmask)
    return tm.BERPFN(seeds=(seed,), quantiles=False, params={"learning_rate": 0.06}).fit(Ttr[m], btr[m], Tva[vm], bva[vm])


ts = []
for fn in sorted(os.listdir(CACHE + "/evals")):
    if fn.startswith("teacher_") and fn.endswith(".pkl"):
        ts += pickle.load(open(CACHE + "/evals/" + fn, "rb"))
Tts = tm.tok_frame(ts); beta = np.array([r["beta"] for r in ts])
hier = Mte["sub"].astype(str).str.contains("hier").to_numpy()

for seed in SEEDS:
    t0 = time.time()
    if seed == 0:
        stored = pickle.load(open(CACHE + "/models/ablations.pkl", "rb")); models = {k: stored[k] for k in VARIANTS}
    else:
        models = {k: fit(seed, **kw) for k, kw in VARIANTS.items()}
    res = {}
    for k, mdl in models.items():
        e = np.abs(mdl.predict(Tte) - bte) * 100
        r = {f"family:{f}": float(e[(Mte.family == f).to_numpy()].mean()) for f in bl.FAMILIES}
        r.update({f"noise:{z}": float(e[(Mte.noise == z).to_numpy()].mean()) for z in sorted(Mte.noise.unique())})
        r["superclass"] = float(e[hier].mean()); r["all"] = float(e.mean())
        err = an.errors(pd.DataFrame({k: mdl.predict(Tts)}), ts, "exact")[k] * 100
        r["semi"] = {f"{b:.2f}": float(v) for b, v in err.groupby(beta).mean().items()}
        r["semi_all"] = float(err.mean())
        res[k] = r
    json.dump(res, open(f"{OUT}/seed{seed}.json", "w"), indent=1)
    print("seed", seed, f"{time.time()-t0:.0f}s", flush=True)
