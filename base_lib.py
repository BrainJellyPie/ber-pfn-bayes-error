"""Statistics and task prior of BER-PFN-base, the reduced estimator with 23 nearest-neighbor statistics
and a prior of Gaussian mixtures with symmetric label noise."""
import numpy as np
from scipy.special import logsumexp
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform
from sklearn.neighbors import NearestNeighbors

KS = [1, 3, 5, 9, 15, 25, 51]

def knn_table(X, y, C, kmax=51):
    n = len(y); K = min(kmax, n - 1)
    dist, idx = NearestNeighbors(n_neighbors=K + 1).fit(X).kneighbors(X)
    dist, idx = dist[:, 1:], idx[:, 1:]
    oh = (y[idx][:, :, None] == np.arange(C)[None, None, :])
    return np.cumsum(oh, axis=1), oh, np.maximum(dist, 1e-12)

def knn_errs(cum, oh, y, ks=KS):
    out = {}
    for k in ks:
        kk = min(k, cum.shape[1])
        out[k] = float(((cum[:, kk - 1, :] + 1e-3 * oh[:, 0, :]).argmax(1) != y).mean())   # leave-one-out majority vote, ties to the nearest
    return out

def cover_hart_lower(r1, C):
    return float((C - 1) / C * (1 - np.sqrt(max(0.0, 1 - C / (C - 1) * r1))))

def features(X, y, C, seed=0):
    rng = np.random.default_rng(seed); n = len(y)
    cum, oh, dist = knn_table(X, y, C)
    e = knn_errs(cum, oh, y)
    pri = np.bincount(y, minlength=C) / n; pe = pri[pri > 0]
    f = [np.log(n), C, float(-(pe * np.log(pe)).sum() / np.log(C)), pri.max()] + [e[k] for k in KS]
    K = cum.shape[1]
    for k in (10, 25, 50):
        kk = min(k, K); f.append(float((1 - (cum[:, kk - 1, :] / kk).max(1)).mean()))       # plug-in posterior
    for k in (10, 25):
        kk = min(k, K); f.append(float(1 - (cum[:, kk - 1, :][np.arange(n), y] / kk).mean()))  # disagreement with own label
    for frac in (0.5, 0.25):                                                               # how the kNN error moves with sample size
        e1, e5 = [], []
        for r in range(2):
            s = rng.choice(n, int(n * frac), replace=False)
            c2, o2, _ = knn_table(X[s], y[s], C, kmax=5); ee = knn_errs(c2, o2, y[s], ks=[1, 5]); e1.append(ee[1]); e5.append(ee[5])
        f += [float(np.mean(e1)), float(np.mean(e5))]
    logr = np.log(dist)
    for k in (8, 32):                                                                      # intrinsic dimension proxies
        kk = min(k, K); m = (logr[:, kk - 1:kk] - logr[:, :kk - 1]).mean(1).mean(); f.append(float(np.log(1 / max(m, 1e-9))))
    f.append(cover_hart_lower(e[1], C))
    return np.array(f, dtype=float), e

def _embed(rng, Z):
    n, d = Z.shape; blocks = [Z * np.exp(rng.uniform(-0.5, 0.5, d))]
    emb = rng.choice(["none", "rff", "poly"])
    if emb == "rff":
        ne = int(rng.integers(1, d + 2)); W = rng.standard_normal((d, ne)) * np.exp(rng.uniform(np.log(0.3), np.log(2.0))) / np.sqrt(min(d, 4))
        W = W * (rng.random((d, ne)) < min(1.0, 4.0 / d)); blocks.append(np.exp(rng.uniform(np.log(0.1), np.log(1.0))) * np.sin(Z @ W + rng.uniform(0, 6.28, ne)))
    elif emb == "poly":
        ne = int(rng.integers(1, d + 2)); i = rng.integers(0, d, ne); j = rng.integers(0, d, ne); blocks.append(rng.uniform(0.1, 0.6) * Z[:, i] * Z[:, j])
    if rng.random() < 0.3:                                                                 # irrelevant noise coordinates leave the Bayes error unchanged
        blocks.append(rng.standard_normal((n, int(rng.integers(1, d + 1)))) * rng.uniform(0.1, 1.0))
    X = np.concatenate(blocks, axis=1); D = X.shape[1]
    Q, _ = np.linalg.qr(rng.standard_normal((D, D))); return X @ Q

def _noisy(rng, y, P, C, rho):
    """Replace a label by another class with probability rho; return labels and the exact Bayes error."""
    Pn = (1 - rho) * P + rho * (1 - P) / (C - 1)
    if rho > 0:
        flip = rng.random(len(y)) < rho; y = y.copy(); y[flip] = (y[flip] + rng.integers(1, C, flip.sum())) % C
    return y, Pn

def sample_task(rng, n=None, family="gmm", C=None, d=None, rho=None):
    """Classification sample whose Bayes error is known exactly up to Monte Carlo error (invariant under the injective embedding)."""
    if C is None: C = int(rng.integers(2, 11))
    if d is None: d = int(rng.integers(2, 21))
    if n is None: n = int(np.exp(rng.uniform(np.log(400), np.log(3000))))
    if rho is None: rho = 0.0 if rng.random() < 0.5 else rng.uniform(0, 0.5)
    pri = rng.dirichlet(np.ones(C) * rng.choice([1.0, 5.0, 50.0])); pri = np.maximum(pri, 0.02); pri /= pri.sum()
    sep = np.exp(rng.uniform(np.log(0.7), np.log(10.0)))
    if family in ("gmm", "student"):
        comps = []
        for k in range(C):
            m = int(rng.integers(1, 4)); mu = rng.standard_normal((m, d)) * sep / np.sqrt(d)
            sg = np.exp(rng.uniform(-0.5, 0.5, (m, d))) if rng.random() < 0.5 else np.exp(rng.uniform(-0.5, 0.5, (m, 1))) * np.ones((m, d))
            comps.append((mu, sg, rng.dirichlet(np.ones(m) * 2)))
        nu = 3.0
        def sample(m_):
            y = rng.choice(C, m_, p=pri); Z = np.zeros((m_, d))
            for k in range(C):
                ii = np.where(y == k)[0]; mu, sg, w = comps[k]; cc = rng.choice(len(w), len(ii), p=w)
                eps = rng.standard_normal((len(ii), d))
                if family == "student": eps = eps / np.sqrt(rng.chisquare(nu, (len(ii), d)) / nu)      # independent t_3 coordinates
                Z[ii] = mu[cc] + sg[cc] * eps
            return Z, y
        def post(Z):
            lp = np.zeros((len(Z), C))
            for k in range(C):
                mu, sg, w = comps[k]; u = (Z[:, None, :] - mu[None]) / sg[None]
                ll = (-0.5 * u ** 2).sum(-1) if family == "gmm" else (-(nu + 1) / 2 * np.log1p(u ** 2 / nu)).sum(-1)
                lp[:, k] = logsumexp(ll - np.log(sg).sum(-1)[None] + np.log(w)[None], axis=1) + np.log(pri[k])
            return np.exp(lp - logsumexp(lp, axis=1, keepdims=True))
    else:                                                                                  # "shell": classes are concentric shells
        rk = np.sort(rng.uniform(1.0, 1.0 + 0.6 * C, C)); wd = np.exp(rng.uniform(np.log(0.05), np.log(0.6)))
        def sample(m_):
            y = rng.choice(C, m_, p=pri); G = rng.standard_normal((m_, d)); G /= np.linalg.norm(G, axis=1, keepdims=True)
            return G * np.abs(rk[y] + wd * rng.standard_normal(m_))[:, None], y
        def post(Z):
            r = np.linalg.norm(Z, axis=1)[:, None]
            lp = np.logaddexp(-0.5 * ((r - rk[None]) / wd) ** 2, -0.5 * ((-r - rk[None]) / wd) ** 2) + np.log(pri)[None]
            return np.exp(lp - logsumexp(lp, axis=1, keepdims=True))
    Zm, _ = sample(8000); _, Pn = _noisy(rng, np.zeros(8000, int), post(Zm), C, rho)
    ber = float((1 - Pn.max(1)).mean())
    Z, y = sample(n); y, _ = _noisy(rng, y, post(Z), C, rho)
    return _embed(rng, Z), y, ber, C

def ghp_lower(X, y, C):
    """Henze-Penrose bound from the Euclidean minimum spanning tree (Sekeh, Oselio & Hero 2020)."""
    T = minimum_spanning_tree(squareform(pdist(X))).tocoo()
    cross = (y[T.row] != y[T.col]).sum() / (2 * len(y))
    return float((C - 1) / C * (1 - np.sqrt(max(0.0, 1 - 2 * C / (C - 1) * cross)))), float(2 * cross)

def make_batch(seed, m):
    rng = np.random.default_rng(seed); F, B, E = [], [], []
    for _ in range(m):
        X, y, ber, C = sample_task(rng)
        if len(np.unique(y)) < 2: continue
        f, e = features(X, y, C, seed=int(rng.integers(1 << 30))); F.append(f); B.append(ber); E.append([e[1], e[5], C])
    return np.array(F), np.array(B), np.array(E)
