"""BER-PFN-base: training and prediction.

The training tasks are 3,000 tasks of the base prior (2 to 10 classes, 2 to 20 dimensions) and 4,200 tasks with
2 to 30 classes and 2 to 50 dimensions; 800 further tasks of the second set are held out. The corrector is a LightGBM
model of the difference between the Bayes error and the Cover-Hart estimate.

usage: python base_estimator.py            trains the model and writes <work>/models/berpfn_base.pkl
"""
import os, sys, time, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
import base_lib

MODEL = os.path.join(paths.WORK, "models", "berpfn_base.pkl")
_model = None


def design(F):
    """Statistics plus their differences to the Cover-Hart estimate (column 22)."""
    F = np.atleast_2d(F); ch = F[:, 22]
    return np.c_[F, F[:, 4:14] - ch[:, None]], ch


def predict(X, y, C, seed=0):
    global _model
    if _model is None:
        _model = pickle.load(open(MODEL, "rb"))
    f, _ = base_lib.features(np.asarray(X, np.float64), np.asarray(y, int), C, seed=seed)
    Xa, ch = design(f)
    return float(np.clip(ch + _model.predict(Xa), 0, 1)[0])


def simulate():
    t0 = time.time()
    F1, B1 = [], []
    for c in range(12):
        F, B, _ = base_lib.make_batch(7000 + c, 250); F1.append(F); B1.append(B)
        print("set 1", c + 1, "/ 12", f"{time.time()-t0:.0f}s", flush=True)
    F2, B2 = [], []
    rng = np.random.default_rng(61000)
    for i in range(5000):
        C = int(rng.integers(2, 31)); d = int(rng.integers(2, 51))
        X, y, ber, C = base_lib.sample_task(rng, C=C, d=d)
        if len(np.unique(y)) < 2:
            continue
        f, _ = base_lib.features(X, y, C, seed=int(rng.integers(1 << 30))); F2.append(f); B2.append(ber)
        if (i + 1) % 500 == 0:
            print("set 2", i + 1, "/ 5000", f"{time.time()-t0:.0f}s", flush=True)
    return np.concatenate(F1), np.concatenate(B1), np.array(F2), np.array(B2)


def train():
    from lightgbm import LGBMRegressor
    F1, B1, F2, B2 = simulate()
    tr2 = np.arange(len(B2) - 800)
    F = np.vstack([F1, F2[tr2]]); B = np.r_[B1, B2[tr2]]
    Xa, ch = design(F)
    model = LGBMRegressor(n_estimators=1500, learning_rate=0.02, num_leaves=15, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.7, min_child_samples=10, verbose=-1, n_jobs=1).fit(Xa, B - ch)
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    pickle.dump(model, open(MODEL, "wb"))
    print("BER-PFN-base trained on", len(B), "tasks", flush=True)


if __name__ == "__main__":
    train()
