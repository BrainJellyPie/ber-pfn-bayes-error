"""BER-PFN: amortized Bayes-error estimation.

Three parts:
  1. a prior over classification tasks whose Bayes error rate (BER) is known exactly
     (up to Monte Carlo error): class-conditional Gaussian / Student-t mixtures, posterior-first
     ("teacher") tasks, concentric shells; label noise; injective embeddings into ambient space;
  2. a tokenizer that turns one labelled sample (X, y) into a vector of invariant kNN statistics
     (the "kNN response surface" over k and n, agreement quantiles, intrinsic-dimension and margin
     proxies, classical bounds);
  3. a classical baseline bank (Cover-Hart, kNN, DE-kNN, 1NN-extrapolate, GHP, KDE, LDA, classifiers).
"""
import numpy as np
from scipy.special import logsumexp, gammaln
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components
from sklearn.neighbors import NearestNeighbors

FAMILIES = ("gmm", "student", "teacher", "shell")
STRUCTURED = True       # task prior with superclass structure, class-specific separability and class-dependent label noise
KMAX = 72
K_ERR = (1, 3, 5, 7, 11, 15, 21, 31, 45, 63)
K_PLUG = (5, 10, 20, 40, 63)
K_DIS = (3, 10, 20, 40, 63)
QS = (0.05, 0.1, 0.25, 0.5)


# ----------------------------------------------------------------------------- helpers
def orth(rng, d):
    Q, R = np.linalg.qr(rng.standard_normal((d, d)))
    return Q * np.sign(np.diag(R))[None]


def cover_hart(e1, C):
    """Cover-Hart lower bound on the BER from the asymptotic 1NN error."""
    return float((C - 1) / C * (1 - np.sqrt(max(0.0, 1 - C / (C - 1) * min(e1, (C - 1) / C)))))


def noisy_posterior(P, T):
    return P @ T


def transition(rng, C, kind):
    """Label-noise transition matrix T[c, c'] = P(observed c' | clean c)."""
    if kind == "none":
        return np.eye(C), 0.0
    if kind == "sym":
        rho = float(rng.uniform(0.02, 0.4))
        T = np.full((C, C), rho / (C - 1)); np.fill_diagonal(T, 1 - rho)
        return T, rho
    # class-dependent: each class leaks to a few confusable classes
    T = np.zeros((C, C)); rhos = rng.uniform(0.02, 0.4, C)
    for c in range(C):
        others = np.delete(np.arange(C), c)
        m = int(min(len(others), rng.integers(1, 4)))
        tgt = rng.choice(others, m, replace=False)
        T[c, tgt] = rhos[c] * rng.dirichlet(np.ones(m))
        T[c, c] = 1 - rhos[c]
    return T, float(rhos.mean())


# ----------------------------------------------------------------------------- latent models
class MixtureModel:
    """Class-conditional mixture: Gaussian or multivariate Student-t components."""

    def __init__(self, rng, C, d, pri, family):
        self.C, self.d, self.pri, self.family = C, d, pri, family
        mper = rng.integers(1, 4, C) if rng.random() < 0.8 else rng.integers(3, 9, C)
        mper = np.maximum(1, np.minimum(mper, max(1, 300 // C)))
        self.R = [orth(rng, d) for _ in range(int(rng.integers(1, 5)))]
        dsig = d if rng.random() < 0.5 else int(rng.integers(1, d + 1))     # directions that carry class information
        omega = float(np.exp(rng.uniform(np.log(0.15), np.log(1.2))))
        aniso = float(rng.uniform(0.0, 1.2))
        mu, sc, rot, cls, logw, nu = [], [], [], [], [], []
        # hierarchical class centres (superclasses): confusions concentrate on a few related classes
        hier = STRUCTURED and C > 2 and rng.random() < 0.5
        self.kind = f"{family}-hier" if hier else family
        if hier:
            G = int(rng.integers(2, max(3, C // 2) + 1)); grp = rng.integers(0, G, C)
            lam = float(np.exp(rng.uniform(np.log(1.5), np.log(5.0))))
            sup = rng.standard_normal((G, dsig)) * lam
        for c in range(C):
            center = np.zeros(d); center[:dsig] = rng.standard_normal(dsig) + (sup[grp[c]] if hier else 0.0)
            w = rng.dirichlet(np.ones(mper[c]) * 2.0)
            for j in range(mper[c]):
                off = np.zeros(d); off[:dsig] = omega * rng.standard_normal(dsig)
                mu.append(center + off)
                sc.append(np.exp(rng.uniform(-aniso, aniso, d) + rng.uniform(-0.4, 0.4)))
                rot.append(int(rng.integers(len(self.R)))); cls.append(c); logw.append(np.log(w[j]))
                nu.append(float(np.exp(rng.uniform(np.log(1.5), np.log(8.0)))))
        self.mu, self.sc = np.array(mu), np.array(sc)
        self.rot, self.cls, self.logw, self.nu = np.array(rot), np.array(cls), np.array(logw), np.array(nu)
        self.mu /= np.sqrt(max(dsig, 1)) ** 0.5

    def sample(self, rng, m, scale):
        y = rng.choice(self.C, m, p=self.pri)
        Z = np.empty((m, self.d))
        for c in range(self.C):
            ii = np.where(y == c)[0]
            if len(ii) == 0:
                continue
            ks = np.where(self.cls == c)[0]
            kk = ks[rng.choice(len(ks), len(ii), p=np.exp(self.logw[ks]))]
            eps = rng.standard_normal((len(ii), self.d))
            if self.family == "student":
                eps = eps / np.sqrt(rng.chisquare(self.nu[kk]) / self.nu[kk])[:, None]
            for r in np.unique(self.rot[kk]):
                jj = self.rot[kk] == r
                Z[ii[jj]] = self.mu[kk[jj]] * scale + (eps[jj] * self.sc[kk[jj]]) @ self.R[r].T
        return Z, y

    def logpost(self, Z, scale):
        ZR = [Z @ Q for Q in self.R]
        lc = np.full((len(Z), self.C), -np.inf)
        d = self.d
        for k in range(len(self.mu)):
            Q = self.R[self.rot[k]]
            u = (ZR[self.rot[k]] - (self.mu[k] * scale) @ Q) / self.sc[k]
            q = (u * u).sum(1)
            if self.family == "student":
                nu = self.nu[k]
                ll = gammaln((nu + d) / 2) - gammaln(nu / 2) - d / 2 * np.log(nu) - (nu + d) / 2 * np.log1p(q / nu)
            else:
                ll = -0.5 * q
            ll = ll - np.log(self.sc[k]).sum() + self.logw[k]
            c = self.cls[k]
            lc[:, c] = np.logaddexp(lc[:, c], ll)
        lc += np.log(self.pri)[None]
        return lc - logsumexp(lc, axis=1, keepdims=True)


class TeacherModel:
    """Posterior-first task: x from an unlabeled mixture, p(c|x) = softmax(f(x)/tau)."""

    def __init__(self, rng, C, d, pri):
        self.C, self.d = C, d
        K = int(rng.integers(1, 13))
        self.Q = orth(rng, d)
        self.mx = rng.standard_normal((K, d)) * float(np.exp(rng.uniform(np.log(0.3), np.log(3.0))))
        aniso = float(rng.uniform(0.0, 1.2))
        self.sx = np.exp(rng.uniform(-aniso, aniso, (K, d)))
        self.wx = rng.dirichlet(np.ones(K) * 2.0)
        self.kind = str(rng.choice(["linear", "mlp", "proto", "rff", "hier"] if STRUCTURED else ["linear", "mlp", "proto", "rff"],
                                   p=[0.2, 0.2, 0.2, 0.15, 0.25] if STRUCTURED else None))
        if self.kind == "linear":
            self.W = rng.standard_normal((d, C)) / np.sqrt(d)
            if STRUCTURED:
                self.W = self.W * np.exp(rng.uniform(-1.0, 1.0, C))[None]      # classes differ in separability
        elif self.kind == "hier":
            # superclass scores dominate; tempering leaves confusion mostly inside a superclass
            G = int(rng.integers(2, max(3, C // 2) + 1)); self.grp = rng.integers(0, G, C)
            self.lam = float(np.exp(rng.uniform(np.log(1.5), np.log(8.0))))
            self.Wg = rng.standard_normal((d, G)) / np.sqrt(d); self.W = rng.standard_normal((d, C)) / np.sqrt(d)
            if rng.random() < 0.5:
                H = int(rng.integers(16, 65)); self.W1 = rng.standard_normal((d, H)) / np.sqrt(d) * 1.5; self.b1 = rng.standard_normal(H)
                self.Wg = rng.standard_normal((H, G)) / np.sqrt(H)
            else:
                self.W1 = None
        elif self.kind == "mlp":
            H = int(rng.integers(16, 129)); self.act = str(rng.choice(["tanh", "relu", "sin"]))
            self.W1 = rng.standard_normal((d, H)) / np.sqrt(d) * float(np.exp(rng.uniform(-0.5, 1.0)))
            self.b1 = rng.standard_normal(H) * float(rng.uniform(0.0, 1.5))
            self.W2 = rng.standard_normal((H, C)) / np.sqrt(H)
        elif self.kind == "proto":
            mp = int(rng.integers(1, 5)); P, _ = self._marg(rng, C * mp)
            self.P, self.pc = P, np.repeat(np.arange(C), mp)
            dd = ((P[:, None] - P[None]) ** 2).sum(-1); np.fill_diagonal(dd, np.inf)
            self.h2 = float(np.median(dd.min(1)))
        else:
            ell = float(np.sqrt(d) * np.exp(rng.uniform(np.log(0.6), np.log(3.0)))); F = int(rng.integers(32, 257))
            self.Om = rng.standard_normal((d, F)) / ell; self.ph = rng.uniform(0, 2 * np.pi, F)
            self.W = rng.standard_normal((F, C)) / np.sqrt(F)
        self.bias = np.log(pri)

    def _marg(self, rng, m):
        k = rng.choice(len(self.wx), m, p=self.wx)
        Z = self.mx[k] + (rng.standard_normal((m, self.d)) * self.sx[k]) @ self.Q.T
        return Z, k

    def logits(self, Z):
        if self.kind == "linear":
            f = Z @ self.W
        elif self.kind == "hier":
            h = np.tanh(Z @ self.W1 + self.b1) if self.W1 is not None else Z
            g = h @ self.Wg; g = g / (g.std() + 1e-12)
            f = self.lam * g[:, self.grp] + (Z @ self.W) / ((Z @ self.W).std() + 1e-12)
        elif self.kind == "mlp":
            h = Z @ self.W1 + self.b1
            h = np.tanh(h) if self.act == "tanh" else (np.maximum(h, 0) if self.act == "relu" else np.sin(h))
            f = h @ self.W2
        elif self.kind == "proto":
            dd = ((Z[:, None, :] - self.P[None]) ** 2).sum(-1) / (2 * self.h2)
            f = np.full((len(Z), self.C), -np.inf)
            for c in range(self.C):
                f[:, c] = logsumexp(-dd[:, self.pc == c], axis=1)
        else:
            f = np.cos(Z @ self.Om + self.ph) @ self.W
        f = f - f.mean(1, keepdims=True)
        return f / (f.std() + 1e-12)

    def logpost(self, Z, tau):
        lc = self.logits(Z) / tau + self.bias[None]
        return lc - logsumexp(lc, axis=1, keepdims=True)

    def sample(self, rng, m, tau):
        Z, _ = self._marg(rng, m)
        P = np.exp(self.logpost(Z, tau))
        u = rng.random((m, 1)); y = (P.cumsum(1) < u).sum(1)
        return Z, np.minimum(y, self.C - 1)


class ShellModel:
    """Concentric shells: direction uniform on the sphere, class-specific radius distribution."""

    def __init__(self, rng, C, d, pri):
        self.C, self.d, self.pri = C, d, pri
        self.rk = np.sort(rng.uniform(1.0, 1.0 + 0.5 * C, C))
        self.wk = np.exp(rng.uniform(-0.3, 0.3, C)) * 0.3

    def sample(self, rng, m, scale):
        y = rng.choice(self.C, m, p=self.pri)
        G = rng.standard_normal((m, self.d)); G /= np.linalg.norm(G, axis=1, keepdims=True)
        r = np.abs(self.rk[y] + self.wk[y] * scale * rng.standard_normal(m))
        return G * r[:, None], y

    def logpost(self, Z, scale):
        r = np.linalg.norm(Z, axis=1)[:, None]; w = self.wk[None] * scale
        lc = np.logaddexp(-0.5 * ((r - self.rk[None]) / w) ** 2, -0.5 * ((r + self.rk[None]) / w) ** 2) - np.log(w) + np.log(self.pri)[None]
        return lc - logsumexp(lc, axis=1, keepdims=True)


# ----------------------------------------------------------------------------- embeddings
def embed(rng, Z, Dmax=256):
    """Injective map from latent space to ambient space (+ optional class-independent noise coordinates)."""
    n, d = Z.shape
    Z = Z / (Z.std() + 1e-12)
    kind = str(rng.choice(["identity", "linear", "relu", "smooth"], p=[0.1, 0.3, 0.3, 0.3]))
    if kind == "identity":
        X = Z * np.exp(rng.uniform(-0.3, 0.3, d))
    elif kind == "linear":
        D = int(rng.integers(d, min(Dmax, 3 * d + 8) + 1))
        A = rng.standard_normal((d, D)) / np.sqrt(d) * np.exp(rng.uniform(-1.0, 1.0, D))
        X = Z @ A
    elif kind == "relu":
        H = int(rng.integers(max(2 * d, 8), max(2 * d, 8) + min(Dmax - 2 * d, 2 * d + 32) + 1)) if 2 * d < Dmax else Dmax
        W = rng.standard_normal((d, H)) / np.sqrt(d) * float(np.exp(rng.uniform(-0.5, 0.8)))
        b = rng.standard_normal(H) * float(rng.uniform(0.0, 1.5))
        lam = float(np.exp(rng.uniform(np.log(0.05), np.log(0.5))))
        X = np.concatenate([np.maximum(Z @ W + b, 0), lam * Z], axis=1)
    else:
        blocks = [Z * np.exp(rng.uniform(-0.5, 0.5, d))]
        ne = int(rng.integers(1, d + 2))
        Wr = rng.standard_normal((d, ne)) * float(np.exp(rng.uniform(np.log(0.3), np.log(2.0)))) / np.sqrt(min(d, 4))
        blocks.append(float(np.exp(rng.uniform(np.log(0.1), np.log(1.0)))) * np.sin(Z @ Wr + rng.uniform(0, 6.28, ne)))
        i = rng.integers(0, d, ne); j = rng.integers(0, d, ne)
        blocks.append(float(rng.uniform(0.05, 0.4)) * Z[:, i] * Z[:, j])
        X = np.concatenate(blocks, axis=1)
    if rng.random() < 0.35 and X.shape[1] < Dmax:
        k = int(rng.integers(1, max(2, min(Dmax - X.shape[1], 2 * X.shape[1])) + 1))
        s = float(np.median(X.std(0))) * float(np.exp(rng.uniform(np.log(0.05), np.log(1.0))))
        X = np.concatenate([X, s * rng.standard_normal((n, k))], axis=1)
    return X[:, :Dmax].astype(np.float32), kind


# ----------------------------------------------------------------------------- task generator
def _ber_of(model, rng, m, par, T):
    Z, _ = (model._marg(rng, m) if isinstance(model, TeacherModel) else model.sample(rng, m, par))
    P = np.exp(model.logpost(Z, par))
    return float((1 - (P @ T).max(1)).mean()), float((1 - P.max(1)).mean())


def sample_task(rng, family=None, C=None, n=None, d=None, M=15000, Dmax=256, noise=None, max_rough=0.8, tries=6):
    """Draw tasks until one is resolvable at its own sample size (nearest-neighbour posterior TV ratio < max_rough)."""
    for t in range(tries):
        out = _sample_task(rng, family, C, n, d, M, Dmax, noise)
        if max_rough is None or out[3]["nn_tv_ratio"] < max_rough:
            out[3]["tries"] = t + 1
            return out
    out[3]["tries"] = tries
    return out


def _sample_task(rng, family=None, C=None, n=None, d=None, M=15000, Dmax=256, noise=None):
    """Return X (n x D float32), y, exact BER (Monte Carlo over M fresh points), meta dict."""
    if family is None:
        family = str(rng.choice(FAMILIES, p=[0.35, 0.15, 0.35, 0.15]))
    if C is None:
        u = rng.random()
        C = int(rng.integers(2, 11)) if u < 0.5 else (int(np.exp(rng.uniform(np.log(10), np.log(40)))) if u < 0.8 else int(np.exp(rng.uniform(np.log(40), np.log(100.5)))))
    if n is None:
        n = int(np.exp(rng.uniform(np.log(300), np.log(5000))))
    n = int(min(5000, max(n, 12 * C)))
    if d is None:
        d = int(np.round(np.exp(rng.uniform(np.log(1), np.log(48)))))
        if family == "shell":
            d = max(2, min(d, 10))
    d = max(1, d)
    pri = rng.dirichlet(np.ones(C) * float(rng.choice([1.0, 5.0, 50.0])))
    pri = np.maximum(pri, 0.2 / C); pri /= pri.sum()
    if family in ("gmm", "student"):
        model = MixtureModel(rng, C, d, pri, family); lo, hi, incr = np.log(0.02), np.log(60.0), False
    elif family == "teacher":
        model = TeacherModel(rng, C, d, pri); lo, hi, incr = np.log(0.01), np.log(30.0), True
    else:
        model = ShellModel(rng, C, d, pri); lo, hi, incr = np.log(0.02), np.log(20.0), True
    emax = 1 - 1 / C
    tgt = (float(np.exp(rng.uniform(np.log(0.001), np.log(0.5)))) if rng.random() < 0.7 else float(rng.uniform(0.0, 0.9))) * emax
    I = np.eye(C)
    for _ in range(8):                       # bisection on separation / temperature to spread the BER evenly
        mid = 0.5 * (lo + hi); b, _ = _ber_of(model, rng, 1500, float(np.exp(mid)), I)
        if (b > tgt) == incr:
            hi = mid
        else:
            lo = mid
    par = float(np.exp(0.5 * (lo + hi)))
    if noise is None:
        u = rng.random()
        if STRUCTURED:
            noise = "none" if u < 0.55 else ("sym" if u < 0.75 else "cls")
        else:
            noise = "none" if u < 0.6 else ("sym" if u < 0.9 else "cls")
    T, rho = transition(rng, C, noise)
    ber, ber_clean = _ber_of(model, rng, M, par, T)
    Z, y = model.sample(rng, n, par)
    if noise != "none":
        u = rng.random((n, 1)); y = np.minimum((T[y].cumsum(1) < u).sum(1), C - 1)
    X, ekind = embed(rng, Z, Dmax)
    Ps = np.exp(model.logpost(Z, par)) @ T
    meta = dict(family=family, C=C, n=n, d=d, D=X.shape[1], emb=ekind, noise=noise, rho=rho, ber_clean=ber_clean,
                pri_max=float(pri.max()), sub=getattr(model, "kind", family), nn_tv_ratio=posterior_roughness(X, Ps, rng),
                ber_sample=float((1 - Ps.max(1)).mean()))
    return X, y.astype(int), ber, meta


def posterior_roughness(X, P, rng):
    """Mean total-variation distance between the posteriors of nearest neighbours, relative to random pairs.
    Near 1: neighbours carry no information about each other's posterior (BER not resolvable at this n)."""
    _, ii = knn_loo(X, 1)
    tv_nn = 0.5 * np.abs(P - P[ii[:, 0]]).sum(1).mean()
    tv_rd = 0.5 * np.abs(P - P[rng.permutation(len(P))]).sum(1).mean()
    return float(tv_nn / max(tv_rd, 1e-12))


# ----------------------------------------------------------------------------- tokenizer
def knn_loo(X, k):
    n = len(X); k = int(min(k, n - 1))
    dist, idx = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", n_jobs=1).fit(X).kneighbors(X)
    selfm = idx == np.arange(n)[:, None]
    nos = ~selfm.any(1); selfm[nos, -1] = True
    keep = ~selfm
    return dist[keep].reshape(n, k), idx[keep].reshape(n, k)


def _knn_stats(L, y, C, ks_err=(1, 5), ks_plug=(10,), ks_dis=(10,), ks_q=(), ks_pd=(), ks_plug_extra=()):
    n, kmax = L.shape; ar = np.arange(n)
    cnt = np.zeros((n, C), np.int32); near = np.zeros((n, C)); near[ar, L[:, 0]] = 1e-3
    out = {}
    need = set(ks_err) | set(ks_plug) | set(ks_dis) | set(ks_q) | set(ks_pd) | set(ks_plug_extra)
    for j in range(kmax):
        cnt[ar, L[:, j]] += 1; k = j + 1
        if k not in need:
            continue
        if k in ks_err:
            out[f"err_{k}"] = float(((cnt + near).argmax(1) != y).mean())
        if k in ks_plug or k in ks_plug_extra:
            out[f"plug_{k}"] = float((1 - cnt.max(1) / k).mean())
        own = cnt[ar, y] / k
        if k in ks_dis:
            out[f"dis_{k}"] = float((1 - own).mean())
        if k in ks_pd and k > 1:
            out[f"pd_{k}"] = float(1 - ((cnt * (cnt - 1.0)).sum(1) / (k * (k - 1.0))).mean())
        if k in ks_q:
            qs = np.quantile(own, QS)
            for q, v in zip(QS, qs):
                out[f"agq{int(q*100)}_{k}"] = float(v)
            out[f"ag0_{k}"] = float((own == 0).mean()); out[f"ag1_{k}"] = float((own == 1).mean())
            out[f"aglt_{k}"] = float((own < 0.5).mean())
    for k in list(ks_err):              # requested k larger than available neighbours
        if f"err_{k}" not in out:
            out[f"err_{k}"] = out.get(f"err_{kmax}", float(((cnt + near).argmax(1) != y).mean()))
    return out


def _powerfit(m, e):
    """Fit e(m) = a + b m^-c (b >= 0, a >= 0); return the asymptote a and the exponent c."""
    m = np.asarray(m, float); e = np.asarray(e, float); best = (np.inf, float(e[-1]), 0.0)
    for c in np.linspace(0.05, 2.0, 40):
        A = np.c_[np.ones_like(m), m ** -c]
        coef, *_ = np.linalg.lstsq(A, e, rcond=None)
        a, b = coef
        if b < 0:
            a, b = float(e.mean()), 0.0
        if a < 0:
            a = 0.0; b = float(max(0.0, (e @ m ** -c) / (m ** -c @ m ** -c)))
        sse = float(((a + b * m ** -c - e) ** 2).sum())
        if sse < best[0]:
            best = (sse, a, c)
    return best[1], best[2]


def tokens(X, y, C, seed=0, kmax=KMAX):
    """Invariant kNN-response tokens for one labelled sample."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, np.float32); y = np.asarray(y, int); n = len(y)
    T = {}
    pri = np.bincount(y, minlength=C) / n; pe = pri[pri > 0]
    T.update(logn=np.log(n), C=C, logC=np.log(C), lognpc=np.log(n / C), prior_ent=float(-(pe * np.log(pe)).sum() / np.log(C)),
             prior_max=float(pri.max()), prior_min=float(pri.min()), emax=float(1 - pri.max()))
    ksq = int(np.clip(np.round(np.sqrt(n)), 3, kmax))
    dist, idx = knn_loo(X, kmax); L = y[idx]
    T.update(_knn_stats(L, y, C, ks_err=K_ERR, ks_plug=K_PLUG, ks_dis=K_DIS, ks_q=(10, 40), ks_pd=(10, 40), ks_plug_extra=(ksq,)))
    T["plug_sqrt"] = T[f"plug_{ksq}"]
    if ksq not in K_PLUG:
        del T[f"plug_{ksq}"]
    # learning curve over the sample size
    lc = {}
    for frac, reps in ((0.5, 2), (0.25, 2), (0.125, 3)):
        m = int(n * frac); acc = []
        if m < 30:
            m = min(n, 30)
        for r in range(reps):
            s = rng.choice(n, m, replace=False)
            if len(np.unique(y[s])) < 2:
                continue
            _, ii = knn_loo(X[s], 10); acc.append(_knn_stats(y[s][ii], y[s], C, ks_err=(1, 5), ks_plug=(10,), ks_dis=(10,)))
        if not acc:
            acc = [{"err_1": T["err_1"], "err_5": T["err_5"], "plug_10": T["plug_10"], "dis_10": T["dis_10"]}]
        for key in ("err_1", "err_5", "plug_10", "dis_10"):
            lc[(frac, key)] = float(np.mean([a[key] for a in acc]))
            T[f"lc{int(frac*1000)}_{key}"] = lc[(frac, key)]
    ms = [n * 0.125, n * 0.25, n * 0.5, n]
    for key in ("err_1", "err_5", "plug_10", "dis_10"):
        seq = [lc[(0.125, key)], lc[(0.25, key)], lc[(0.5, key)], T[key]]
        a, c = _powerfit(ms, seq)
        T[f"inf_{key}"] = a
        if key == "err_1":
            T["lc_exp"] = c
            T["lc_slope"] = float(np.polyfit(np.log(ms), np.log(np.maximum(seq, 1e-4)), 1)[0])
    # intrinsic dimension and margin proxies
    ld = np.log(np.maximum(dist, 1e-12))
    for k in (10, 20):
        mk = (ld[:, k - 1:k] - ld[:, :k - 1]).sum(1) / (k - 1)
        T[f"id_mle_{k}"] = float(np.log(1.0 / max(np.mean(mk), 1e-9)))
    mu = ld[:, 1] - ld[:, 0]; mu = mu[np.isfinite(mu) & (mu > 0)]
    T["id_twonn"] = float(np.log(len(mu) / max(mu.sum(), 1e-9))) if len(mu) > 10 else 0.0
    same = L == y[:, None]
    big = dist[:, -1] * 1.5 + 1e-12
    ds = np.where(same.any(1), dist[np.arange(n), same.argmax(1)], big)
    do = np.where((~same).any(1), dist[np.arange(n), (~same).argmax(1)], big)
    lr = np.log(np.maximum(ds, 1e-12)) - np.log(np.maximum(do, 1e-12))
    for q in (0.25, 0.5, 0.75, 0.9):
        T[f"mlr{int(q*100)}"] = float(np.quantile(lr, q))
    # MST over the symmetrised 10-NN graph (approximate Friedman-Rafsky / GHP statistic)
    k10 = min(10, dist.shape[1])
    rows = np.repeat(np.arange(n), k10); cols = idx[:, :k10].ravel(); w = np.maximum(dist[:, :k10].ravel(), 1e-9)
    G = coo_matrix((w, (rows, cols)), shape=(n, n)).tocsr(); G = G.maximum(G.T)
    Tm = minimum_spanning_tree(G).tocoo()
    ne = max(len(Tm.row), 1)
    T["mst_cross"] = float((y[Tm.row] != y[Tm.col]).sum() / ne)
    cr = T["mst_cross"] * (n - 1) / (2 * n)
    T["ghp_knn"] = float((C - 1) / C * (1 - np.sqrt(max(0.0, 1 - 2 * C / (C - 1) * cr))))
    # parametric probe: cross-fitted shrinkage LDA (error and posterior plug-in)
    T.update(lda_probe(X, y, C, rng))
    # distance-resolved response: how the neighbour disagreement changes with the neighbour distance
    T.update(tokens_dist(dist, L, y))
    # classical bounds
    T["ch_1nn"] = cover_hart(T["err_1"], C)
    T["ch_inf"] = cover_hart(T["inf_err_1"], C)
    T["err_bestk"] = float(min(T[f"err_{k}"] for k in K_ERR))
    return T


def tokens_dist(dist, L, y):
    """1NN error and 10-NN disagreement within quartiles of the neighbour distance (closest pairs first).
    A smooth, soft posterior gives a flat profile; fine-grained structure that kNN cannot resolve gives a rising one."""
    out = {}
    e1 = (L[:, 0] != y).astype(float); r1 = dist[:, 0]
    q = np.quantile(r1, [0.25, 0.5, 0.75]); b = np.searchsorted(q, r1, side="right")
    for j in range(4):
        out[f"e1q{j+1}"] = float(e1[b == j].mean()) if (b == j).any() else float(e1.mean())
    k = min(10, L.shape[1]); d10 = 1 - (L[:, :k] == y[:, None]).mean(1); rk = dist[:, k - 1]
    qk = np.quantile(rk, [0.25, 0.75])
    out["d10q1"] = float(d10[rk <= qk[0]].mean()); out["d10q4"] = float(d10[rk >= qk[1]].mean())
    rr = np.argsort(np.argsort(r1)) / max(len(r1) - 1, 1)
    out["e1_dcorr"] = float(np.corrcoef(rr, e1)[0, 1]) if e1.std() > 0 else 0.0
    return out


def lda_probe(X, y, C, rng, maxdim=128):
    """Two-fold cross-fitted linear discriminant with Ledoit-Wolf shrinkage on at most `maxdim` principal components."""
    X = np.asarray(X, np.float64); n, D = X.shape
    X = X - X.mean(0)
    if D > maxdim:
        U, s, Vt = np.linalg.svd(X[rng.choice(n, min(n, 2000), replace=False)], full_matrices=False)
        X = X @ Vt[:maxdim].T
    sd = X.std(0); X = X[:, sd > 1e-10 * max(sd.max(), 1e-30)]
    if X.shape[1] == 0:
        return {"lda_err": float(1 - np.bincount(y).max() / n), "lda_plug": float(1 - np.bincount(y).max() / n)}
    perm = rng.permutation(n); parts = (perm[: n // 2], perm[n // 2:])
    errs, plugs = [], []
    for a, b in (parts, parts[::-1]):
        Xa, ya = X[a], y[a]; cl = np.unique(ya)
        M = np.stack([Xa[ya == c].mean(0) for c in cl])
        R = Xa - M[np.searchsorted(cl, ya)]
        S = R.T @ R / max(len(ya) - len(cl), 1); p = S.shape[0]
        mu_t = np.trace(S) / p
        # Ledoit-Wolf shrinkage intensity
        R2 = R ** 2
        b2 = ((R2.T @ R2) / len(ya) - S ** 2).sum() / len(ya)
        d2 = ((S - mu_t * np.eye(p)) ** 2).sum()
        alpha = float(np.clip(b2 / max(d2, 1e-30), 0.0, 1.0))
        Ss = (1 - alpha) * S + alpha * mu_t * np.eye(p) + 1e-9 * mu_t * np.eye(p)
        Wt = np.linalg.solve(Ss, M.T)
        pri = np.array([(ya == c).mean() for c in cl])
        lg = X[b] @ Wt - 0.5 * (M * Wt.T).sum(1)[None] + np.log(pri)[None]
        lg -= lg.max(1, keepdims=True); P = np.exp(lg); P /= P.sum(1, keepdims=True)
        errs.append((cl[P.argmax(1)] != y[b]).mean()); plugs.append((1 - P.max(1)).mean())
    return {"lda_err": float(np.mean(errs)), "lda_plug": float(np.mean(plugs))}


# ----------------------------------------------------------------------------- classical baselines
CHEAP = {"1NN Cover-Hart": "ch_1nn", "kNN-LOO (k=5)": "err_5", "kNN-LOO (best k)": "err_bestk",
         "DE-kNN plug-in (k=sqrt n)": "plug_sqrt", "1NN-extrapolate (Cover-Hart)": "ch_inf",
         "Gaussian (LDA) plug-in": "lda_plug"}


def cheap_baselines(T):
    return {k: float(T[v]) for k, v in CHEAP.items()}


def emst_edges(X):
    """Exact Euclidean minimum spanning tree (Prim's algorithm on the dense distance matrix)."""
    from sklearn.metrics import pairwise_distances
    D = pairwise_distances(np.asarray(X, np.float64), n_jobs=1)
    n = len(D); best = D[0].copy(); parent = np.zeros(n, int); intree = np.zeros(n, bool); intree[0] = True
    best[0] = np.inf; rows, cols = [], []
    for _ in range(n - 1):
        j = int(np.argmin(best)); rows.append(parent[j]); cols.append(j); intree[j] = True; best[j] = np.inf
        dj = D[j]; upd = (dj < best) & ~intree
        best[upd] = dj[upd]; parent[upd] = j
    return np.array(rows), np.array(cols)


def ghp_exact(X, y, C):
    """Generalised Henze-Penrose lower bound from the Friedman-Rafsky statistic of the Euclidean MST."""
    r, c = emst_edges(X)
    cross = (y[r] != y[c]).sum() / (2 * len(y))
    return float((C - 1) / C * (1 - np.sqrt(max(0.0, 1 - 2 * C / (C - 1) * cross))))


def heavy_baselines(X, y, C, seed=0):
    import warnings
    warnings.filterwarnings("ignore")
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import KernelDensity
    from sklearn.linear_model import LogisticRegression
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.model_selection import cross_val_predict, StratifiedKFold, KFold
    X = np.asarray(X, np.float64); n = len(y); out = {}
    out["GHP lower (MST)"] = ghp_exact(X, y, C)
    Xs = StandardScaler().fit_transform(X)
    Xs = np.nan_to_num(Xs)
    # KDE plug-in (class-conditional Gaussian KDE on 8 principal components, Scott-type bandwidth, two-fold)
    Z = PCA(min(8, X.shape[1]), random_state=0).fit_transform(Xs) if X.shape[1] > 8 else Xs
    h = n ** (-1.0 / (Z.shape[1] + 4)) * Z.std(0).mean()
    perm = np.random.default_rng(seed).permutation(n); a, b = perm[: n // 2], perm[n // 2:]
    lp = np.full((len(b), C), -np.inf)
    for k in range(C):
        ak = a[y[a] == k]
        if len(ak) > 1:
            lp[:, k] = KernelDensity(bandwidth=h).fit(Z[ak]).score_samples(Z[b]) + np.log(len(ak) / len(a))
    P = np.exp(lp - lp.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    out["KDE plug-in"] = float((1 - P.max(1)).mean())
    cls = np.unique(y)
    try:
        cv = StratifiedKFold(3, shuffle=True, random_state=seed)
        list(cv.split(Xs, y))
    except Exception:
        cv = KFold(3, shuffle=True, random_state=seed)
    # logistic-regression classifier: CV error and soft-label plug-in
    Zc = PCA(min(100, X.shape[1]), random_state=0).fit_transform(Xs) if X.shape[1] > 100 else Xs
    try:
        Pr = cross_val_predict(LogisticRegression(max_iter=300), Zc, y, cv=cv, method="predict_proba")
        out["Classifier CV error (LR)"] = float((cls[Pr.argmax(1)] != y).mean())
        out["Classifier soft labels (LR)"] = float((1 - Pr.max(1)).mean())
    except Exception:
        out["Classifier CV error (LR)"] = np.nan; out["Classifier soft labels (LR)"] = np.nan
    return out
