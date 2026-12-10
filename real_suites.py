"""Evaluation suites with real inputs.

Representation pools (population / teacher split), preprocessing:
  images (MNIST, Fashion-MNIST): raw pixels / 255;  deep features (CLIP, ResNet-18, MiniLM): L2-normalised;
  tabular (letter, covtype, pendigits, satimage, optdigits): z-scored.

Suites
  teacher  : real covariates, labels drawn from a trained teacher's tempered posterior -> exact BER
  feebee   : real labels with injected symmetric label noise rho -> BER in [rho, rho + s(1 - rho C/(C-1))]
  c10h     : CIFAR-10 test images, labels drawn from CIFAR-10H human label distributions
  ladder   : real labels, no noise, sample-size sweep

usage: python real_suites.py SUITE SHARD NSHARDS OUT.pkl [REPS]
"""
import os, sys, io, gzip, time, pickle, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
import berlib as bl

CACHE = paths.WORK
PD, EMB, RP = paths.DATA, CACHE + "/emb", CACHE + "/real"
os.makedirs(RP, exist_ok=True)

REPS = ["mnist", "fashion", "c10_clip", "c10_rn18", "c100_clip", "agnews", "letter", "covtype", "pendigits", "satimage", "optdigits"]
LABEL = {"mnist": "MNIST (pixels)", "fashion": "Fashion-MNIST (pixels)", "c10_clip": "CIFAR-10 (CLIP ViT-B/32)",
         "c10_rn18": "CIFAR-10 (ResNet-18 logits)", "c100_clip": "CIFAR-100 (CLIP ViT-B/32)", "agnews": "AG News (MiniLM)",
         "letter": "Letter (tabular)", "covtype": "Covertype (tabular)", "pendigits": "Pendigits (tabular)",
         "satimage": "Satimage (tabular)", "optdigits": "Optdigits (tabular)"}


def _l2(X):
    return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)


def _z(X):
    X = X.astype(np.float64); s = X.std(0); s[s == 0] = 1
    return ((X - X.mean(0)) / s).astype(np.float32)


def _parquet_images(fn):
    import pyarrow.parquet as pq
    from PIL import Image
    t = pq.read_table(fn).to_pandas()
    ic = [c for c in t.columns if "im" in c][0]
    X = np.stack([np.asarray(Image.open(io.BytesIO(d["bytes"])), np.float32).ravel() / 255.0 for d in t[ic]])
    return X.astype(np.float32), t["label"].to_numpy().astype(int)


def load_raw(rep):
    """Return (Xpop, ypop, Xtch, ytch[, extra]) after preprocessing."""
    rs = np.random.default_rng(0)
    if rep == "mnist":
        d = np.load(PD + "/mnist.npz")
        Xtr = d["x_train"].reshape(-1, 784).astype(np.float32) / 255; Xte = d["x_test"].reshape(-1, 784).astype(np.float32) / 255
        return Xte, d["y_test"].astype(int), Xtr, d["y_train"].astype(int)
    if rep == "fashion":
        Xtr, ytr = _parquet_images(PD + "/fashion_train.parquet"); Xte, yte = _parquet_images(PD + "/fashion_test.parquet")
        return Xte, yte, Xtr, ytr
    if rep in ("c10_clip", "c10_rn18", "c100_clip"):
        d = np.load(EMB + f"/{rep}.npz")
        return _l2(d["Xte"]), d["yte"].astype(int), _l2(d["Xtr"]), d["ytr"].astype(int)
    if rep == "agnews":
        d = np.load(EMB + "/agnews.npz"); X = _l2(d["X"]); y = d["y"].astype(int)
        return X[8000:], y[8000:], X[:8000], y[:8000]
    if rep == "letter":
        rows = [l.split(",") for l in open(PD + "/letter.data").read().strip().split("\n")]
        y = np.array([ord(r[0]) - 65 for r in rows]); X = _z(np.array([[float(v) for v in r[1:]] for r in rows]))
    elif rep == "covtype":
        A = np.loadtxt(gzip.open(PD + "/covtype.data.gz"), delimiter=",")
        A = A[rs.permutation(len(A))[:20000]]; X = _z(A[:, :-1]); y = A[:, -1].astype(int) - 1
    else:
        fs = {"pendigits": ("pendigits.tra", "pendigits.tes", ","), "optdigits": ("optdigits.tra", "optdigits.tes", ","), "satimage": ("sat.trn", "sat.tst", None)}[rep]
        rows = []
        for f in fs[:2]:
            for l in open(PD + "/" + f).read().strip().split("\n"):
                if l.strip():
                    rows.append([float(v) for v in (l.split(fs[2]) if fs[2] else l.split())])
        A = np.array(rows); X = _z(A[:, :-1]); y = np.unique(A[:, -1], return_inverse=True)[1]
    p = rs.permutation(len(y)); ntch = {"letter": 8000, "covtype": 8000, "pendigits": 4000, "satimage": 2000, "optdigits": 2000}[rep]
    return X[p[ntch:]], y[p[ntch:]], X[p[:ntch]], y[p[:ntch]]


def softmax_ber(L, tau):
    Z = L / tau; Z = Z - Z.max(1, keepdims=True); P = np.exp(Z); P /= P.sum(1, keepdims=True)
    return float((1 - P.max(1)).mean()), P


def tau_for(L, beta):
    lo, hi = -9.0, 9.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if softmax_ber(L, np.exp(mid))[0] > beta:
            hi = mid
        else:
            lo = mid
    return float(np.exp(0.5 * (lo + hi)))


def build_pool(rep):
    fn = RP + f"/{rep}.npz"
    if os.path.exists(fn):
        return dict(np.load(fn))
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    Xp, yp, Xt, yt = load_raw(rep)
    sc = StandardScaler().fit(Xt); Zt, Zp = sc.transform(Xt), sc.transform(Xp)
    lr = LogisticRegression(max_iter=1000, C=1.0).fit(Zt, yt)
    Llin = lr.decision_function(Zp)
    mlp = MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True, max_iter=200, random_state=0).fit(Zt, yt)
    H = np.maximum(Zp @ mlp.coefs_[0] + mlp.intercepts_[0], 0); Lmlp = H @ mlp.coefs_[1] + mlp.intercepts_[1]
    C = int(max(yp.max(), yt.max()) + 1)
    out = dict(Xpop=Xp, ypop=yp, C=C, Llin=Llin - Llin.mean(1, keepdims=True), Lmlp=Lmlp - Lmlp.mean(1, keepdims=True),
               s_lin=float((lr.classes_[Llin.argmax(1)] != yp).mean()), s_mlp=float((mlp.classes_[Lmlp.argmax(1)] != yp).mean()))
    if rep in ("mnist", "fashion"):          # tighter clean upper bound: MLP trained on the full 60k training set
        mlp2 = MLPClassifier(hidden_layer_sizes=(512,), early_stopping=True, max_iter=200, random_state=0).fit(Xt, yt)
        out["s_full"] = float((mlp2.predict(Xp) != yp).mean())
    if rep.startswith("c10_"):
        out["ph"] = np.load(PD + "/cifar10h-probs.npy").astype(np.float64)
    np.savez(fn, **out)
    return out


def eval_dataset(X, y, C, seed, P=None, heavy=True):
    import base_estimator
    out = {}; t = time.time()
    out["tok"] = bl.tokens(X, y, C, seed=seed); out["t_tok"] = time.time() - t
    if heavy:
        t = time.time(); out["heavy"] = bl.heavy_baselines(X, y, C, seed=seed); out["t_heavy"] = time.time() - t
    t = time.time(); out["berpfn_base"] = base_estimator.predict(X, y, C, seed=seed); out["t_base"] = time.time() - t
    if P is not None:
        out["nn_tv_ratio"] = bl.posterior_roughness(X, P, np.random.default_rng(seed))
    return out


BETAS = (0.01, 0.03, 0.07, 0.15, 0.25, 0.40)
NS = (800, 2000, 4000)


def conditions(suite):
    """Enumerate the sampling conditions of a suite (deterministic order)."""
    out = []
    for rep in REPS:
        if suite == "teacher":
            for teacher in ("lin", "mlp"):
                for beta in BETAS:
                    for n in NS:
                        for r in range(2):
                            out.append(dict(suite=suite, rep=rep, teacher=teacher, beta=beta, n=n, r=r))
        elif suite == "feebee":
            for rho in (0.0, 0.1, 0.2, 0.3, 0.4):
                for r in range(2):
                    out.append(dict(suite=suite, rep=rep, rho=rho, n=2500, r=r))
        elif suite == "c10h" and rep.startswith("c10_"):
            for n in (1000, 2000, 4000):
                for r in range(4):
                    out.append(dict(suite=suite, rep=rep, n=n, r=r))
        elif suite == "ladder" and rep in ("mnist", "fashion", "c10_clip", "c10_rn18", "c100_clip", "agnews"):
            for n in (500, 1000, 2000, 4000):
                for r in range(3):
                    out.append(dict(suite=suite, rep=rep, n=n, r=r))
    return out


def run_one(c, pool):
    C = int(pool["C"]); N = len(pool["ypop"])
    n = c["n"]
    if n > 0.6 * N or n < 15 * C:
        return None
    import zlib
    seed = zlib.crc32(repr((c["suite"], c["rep"], c.get("teacher"), c.get("beta"), c.get("rho"), n, c["r"])).encode()) % (1 << 31)
    rng = np.random.default_rng(seed)
    idx = rng.choice(N, n, replace=False); X = pool["Xpop"][idx]
    row = dict(c); row["C"] = C; row["D"] = X.shape[1]; row["seed"] = seed
    if c["suite"] == "teacher":
        L = pool["Llin" if c["teacher"] == "lin" else "Lmlp"]
        tau = tau_for(L, c["beta"]); ber, Pall = softmax_ber(L, tau)
        P = Pall[idx]; y = np.minimum((P.cumsum(1) < rng.random((n, 1))).sum(1), C - 1)
        row.update(tau=tau, ber=ber, ber_sample=float((1 - P.max(1)).mean()))
        row.update(eval_dataset(X, y, C, seed, P=P))
    elif c["suite"] == "feebee":
        y = pool["ypop"][idx].copy(); rho = c["rho"]
        fl = rng.random(n) < rho; y[fl] = (y[fl] + rng.integers(1, C, fl.sum())) % C
        s = float(pool["s_full"]) if "s_full" in pool else float(min(pool["s_lin"], pool["s_mlp"]))
        row.update(lo=rho, hi=rho + s * (1 - rho * C / (C - 1)), s=s)
        row.update(eval_dataset(X, y, C, seed))
    elif c["suite"] == "c10h":
        Pall = pool["ph"]; P = Pall[idx]
        y = np.minimum((P.cumsum(1) < rng.random((n, 1))).sum(1), C - 1)
        row.update(ber=float((1 - Pall.max(1)).mean()), ber_sample=float((1 - P.max(1)).mean()))
        row.update(eval_dataset(X, y, C, seed, P=P))
    elif c["suite"] == "ladder":
        y = pool["ypop"][idx]
        s = float(pool["s_full"]) if "s_full" in pool else float(min(pool["s_lin"], pool["s_mlp"]))
        row.update(s=s, s_lin=float(pool["s_lin"]), s_mlp=float(pool["s_mlp"]))
        row.update(eval_dataset(X, y, C, seed, heavy=(n <= 2000)))
    return row


if __name__ == "__main__":
    suite, shard, nsh, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    only = sys.argv[5].split(",") if len(sys.argv) > 5 else None
    pending = [c for i, c in enumerate(conditions(suite)) if i % nsh == shard and (only is None or c["rep"] in only)]
    rows = pickle.load(open(out, "rb")) if os.path.exists(out) else []
    done = {(r["rep"], r.get("teacher"), r.get("beta"), r.get("rho"), r["n"], r["r"]) for r in rows}
    pools = {}; t0 = time.time()
    for k, c in enumerate(pending):
        key = (c["rep"], c.get("teacher"), c.get("beta"), c.get("rho"), c["n"], c["r"])
        if key in done:
            continue
        if c["rep"] not in pools:
            pools = {c["rep"]: build_pool(c["rep"])}
        r = run_one(c, pools[c["rep"]])
        if r is not None:
            rows.append(r)
        if (k + 1) % 10 == 0 or k == len(pending) - 1:
            pickle.dump(rows, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
            print(f"{suite} shard {shard}: {k+1}/{len(pending)} {time.time()-t0:.0f}s", flush=True)
    pickle.dump(rows, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
