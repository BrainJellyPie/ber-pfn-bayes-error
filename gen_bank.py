"""Generate a bank of synthetic classification tasks with exact Bayes error and their BER-PFN tokens.

usage: python gen_bank.py OUT.pkl SEED NTASKS M [HEAVY_EVERY] [MAX_ROUGH]
  M            Monte Carlo size for the exact Bayes error
  HEAVY_EVERY  if > 0, also compute the slower classical baselines (GHP exact, KDE, LR) and
               BER-PFN-base on every HEAVY_EVERY-th task
  MAX_ROUGH    identifiability filter on the nearest-neighbour posterior TV ratio ("none" = off)
"""
import os, sys, time, pickle, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import berlib as bl

out, seed, N, M = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
heavy_every = int(sys.argv[5]) if len(sys.argv) > 5 else 0
mr = sys.argv[6] if len(sys.argv) > 6 else "0.8"
max_rough = None if mr == "none" else float(mr)
if heavy_every > 0:
    import base_estimator
rng = np.random.default_rng(seed)
rows = []
if os.path.exists(out):
    rows = pickle.load(open(out, "rb"))
    rng = np.random.default_rng(seed + 7919 * len(rows))      # resume an interrupted bank with a new stream
t0 = time.time()
while len(rows) < N:
    i = len(rows)
    X, y, ber, meta = bl.sample_task(rng, M=M, max_rough=max_rough)
    if len(np.unique(y)) < 2:
        continue
    T = bl.tokens(X, y, meta["C"], seed=int(rng.integers(1 << 30)))
    r = dict(meta); r["ber"] = ber; r["tok"] = T
    if heavy_every > 0 and i % heavy_every == 0:
        th = time.time()
        r["heavy"] = bl.heavy_baselines(X, y, meta["C"], seed=i)
        r["berpfn_base"] = base_estimator.predict(X, y, meta["C"], seed=i)
        r["t_heavy"] = time.time() - th
    rows.append(r)
    if len(rows) % 250 == 0 or len(rows) == N:
        pickle.dump(rows, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
        print(f"{len(rows)}/{N} {time.time()-t0:.0f}s", flush=True)
