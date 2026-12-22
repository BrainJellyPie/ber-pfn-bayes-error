"""Prior over simulated classification tasks whose Bayes error is known.

A task is drawn in a latent space from one of four families: Gaussian mixtures, Student-t mixtures, teacher tasks,
in which a random function sets the class probabilities, and concentric shells. The separation of the classes is
adjusted to a random target for the Bayes error, label noise is added to some tasks, and a random map that keeps the
latent inputs recoverable gives the observed inputs. The Bayes error is a Monte Carlo mean over new points of the
latent distribution.
"""

import numpy as np
from scipy.special import gammaln, logsumexp

from dataset_statistics import nearest_neighbors

FAMILIES = ("gaussian", "student", "teacher", "shell")


def random_rotation(rng, d):
    """Random orthogonal matrix."""
    Q, R = np.linalg.qr(rng.standard_normal((d, d)))
    return Q * np.sign(np.diag(R))[None]


def transition(rng, C, kind):
    """Matrix T[c, c'] = P(observed label c' | original label c) and the mean noise rate."""
    if kind == "none":
        return np.eye(C), 0.0
    if kind == "symmetric":
        rho = float(rng.uniform(0.02, 0.4))
        T = np.full((C, C), rho / (C - 1))
        np.fill_diagonal(T, 1 - rho)
        return T, rho
    # class-dependent noise: the labels of each class move to one to three other classes
    T = np.zeros((C, C))
    rhos = rng.uniform(0.02, 0.4, C)
    for c in range(C):
        others = np.delete(np.arange(C), c)
        m = int(min(len(others), rng.integers(1, 4)))
        targets = rng.choice(others, m, replace=False)
        T[c, targets] = rhos[c] * rng.dirichlet(np.ones(m))
        T[c, c] = 1 - rhos[c]
    return T, float(rhos.mean())


class MixtureModel:
    """Classes that consist of one or more Gaussian or multivariate Student-t components."""

    def __init__(self, rng, C, d, pri, family):
        self.C, self.d, self.pri, self.family = C, d, pri, family
        mper = rng.integers(1, 4, C) if rng.random() < 0.8 else rng.integers(3, 9, C)
        mper = np.maximum(1, np.minimum(mper, max(1, 300 // C)))
        self.R = [random_rotation(rng, d) for _ in range(int(rng.integers(1, 5)))]
        # number of directions that carry class information
        dsig = d if rng.random() < 0.5 else int(rng.integers(1, d + 1))
        omega = float(np.exp(rng.uniform(np.log(0.15), np.log(1.2))))
        aniso = float(rng.uniform(0.0, 1.2))
        mu, sc, rot, cls, logw, nu = [], [], [], [], [], []
        # classes grouped into superclasses whose members lie near one another
        self.superclasses = C > 2 and rng.random() < 0.5
        if self.superclasses:
            G = int(rng.integers(2, max(3, C // 2) + 1))
            grp = rng.integers(0, G, C)
            lam = float(np.exp(rng.uniform(np.log(1.5), np.log(5.0))))
            sup = rng.standard_normal((G, dsig)) * lam
        for c in range(C):
            center = np.zeros(d)
            center[:dsig] = rng.standard_normal(dsig) + (sup[grp[c]] if self.superclasses else 0.0)
            w = rng.dirichlet(np.ones(mper[c]) * 2.0)
            for j in range(mper[c]):
                off = np.zeros(d)
                off[:dsig] = omega * rng.standard_normal(dsig)
                mu.append(center + off)
                sc.append(np.exp(rng.uniform(-aniso, aniso, d) + rng.uniform(-0.4, 0.4)))
                rot.append(int(rng.integers(len(self.R))))
                cls.append(c)
                logw.append(np.log(w[j]))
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

    def log_posterior(self, Z, scale):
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
    """Inputs from an unlabeled Gaussian mixture with p(c | x) = softmax(f(x) / t) for a random function f."""

    def __init__(self, rng, C, d, pri):
        self.C, self.d = C, d
        K = int(rng.integers(1, 13))
        self.Q = random_rotation(rng, d)
        self.mx = rng.standard_normal((K, d)) * float(np.exp(rng.uniform(np.log(0.3), np.log(3.0))))
        aniso = float(rng.uniform(0.0, 1.2))
        self.sx = np.exp(rng.uniform(-aniso, aniso, (K, d)))
        self.wx = rng.dirichlet(np.ones(K) * 2.0)
        self.kind = str(
            rng.choice(["linear", "network", "prototypes", "periodic", "superclass"], p=[0.2, 0.2, 0.2, 0.15, 0.25])
        )
        self.superclasses = self.kind == "superclass"
        if self.kind == "linear":
            self.W = rng.standard_normal((d, C)) / np.sqrt(d)
            self.W = self.W * np.exp(rng.uniform(-1.0, 1.0, C))[None]  # classes differ in separability
        elif self.kind == "superclass":
            # the scores of the superclasses dominate, so most confusions occur within a superclass
            G = int(rng.integers(2, max(3, C // 2) + 1))
            self.grp = rng.integers(0, G, C)
            self.lam = float(np.exp(rng.uniform(np.log(1.5), np.log(8.0))))
            self.Wg = rng.standard_normal((d, G)) / np.sqrt(d)
            self.W = rng.standard_normal((d, C)) / np.sqrt(d)
            if rng.random() < 0.5:
                H = int(rng.integers(16, 65))
                self.W1 = rng.standard_normal((d, H)) / np.sqrt(d) * 1.5
                self.b1 = rng.standard_normal(H)
                self.Wg = rng.standard_normal((H, G)) / np.sqrt(H)
            else:
                self.W1 = None
        elif self.kind == "network":
            H = int(rng.integers(16, 129))
            self.act = str(rng.choice(["tanh", "relu", "sin"]))
            self.W1 = rng.standard_normal((d, H)) / np.sqrt(d) * float(np.exp(rng.uniform(-0.5, 1.0)))
            self.b1 = rng.standard_normal(H) * float(rng.uniform(0.0, 1.5))
            self.W2 = rng.standard_normal((H, C)) / np.sqrt(H)
        elif self.kind == "prototypes":
            mp = int(rng.integers(1, 5))
            P = self.inputs(rng, C * mp)
            self.P, self.pc = P, np.repeat(np.arange(C), mp)
            dd = ((P[:, None] - P[None]) ** 2).sum(-1)
            np.fill_diagonal(dd, np.inf)
            self.h2 = float(np.median(dd.min(1)))
        else:
            ell = float(np.sqrt(d) * np.exp(rng.uniform(np.log(0.6), np.log(3.0))))
            F = int(rng.integers(32, 257))
            self.Om = rng.standard_normal((d, F)) / ell
            self.ph = rng.uniform(0, 2 * np.pi, F)
            self.W = rng.standard_normal((F, C)) / np.sqrt(F)
        self.bias = np.log(pri)

    def inputs(self, rng, m):
        k = rng.choice(len(self.wx), m, p=self.wx)
        Z = self.mx[k] + (rng.standard_normal((m, self.d)) * self.sx[k]) @ self.Q.T
        return Z

    def scores(self, Z):
        if self.kind == "linear":
            f = Z @ self.W
        elif self.kind == "superclass":
            h = np.tanh(Z @ self.W1 + self.b1) if self.W1 is not None else Z
            g = h @ self.Wg
            g = g / (g.std() + 1e-12)
            f = self.lam * g[:, self.grp] + (Z @ self.W) / ((Z @ self.W).std() + 1e-12)
        elif self.kind == "network":
            h = Z @ self.W1 + self.b1
            h = {"tanh": np.tanh, "relu": lambda v: np.maximum(v, 0), "sin": np.sin}[self.act](h)
            f = h @ self.W2
        elif self.kind == "prototypes":
            dd = ((Z[:, None, :] - self.P[None]) ** 2).sum(-1) / (2 * self.h2)
            f = np.full((len(Z), self.C), -np.inf)
            for c in range(self.C):
                f[:, c] = logsumexp(-dd[:, self.pc == c], axis=1)
        else:
            f = np.cos(Z @ self.Om + self.ph) @ self.W
        f = f - f.mean(1, keepdims=True)
        return f / (f.std() + 1e-12)

    def log_posterior(self, Z, t):
        lc = self.scores(Z) / t + self.bias[None]
        return lc - logsumexp(lc, axis=1, keepdims=True)

    def sample(self, rng, m, t):
        Z = self.inputs(rng, m)
        P = np.exp(self.log_posterior(Z, t))
        u = rng.random((m, 1))
        y = (P.cumsum(1) < u).sum(1)
        return Z, np.minimum(y, self.C - 1)


class ShellModel:
    """Concentric shells: uniform directions and a distribution of the radius for each class."""

    def __init__(self, rng, C, d, pri):
        self.C, self.d, self.pri = C, d, pri
        self.rk = np.sort(rng.uniform(1.0, 1.0 + 0.5 * C, C))
        self.wk = np.exp(rng.uniform(-0.3, 0.3, C)) * 0.3

    def sample(self, rng, m, scale):
        y = rng.choice(self.C, m, p=self.pri)
        G = rng.standard_normal((m, self.d))
        G /= np.linalg.norm(G, axis=1, keepdims=True)
        r = np.abs(self.rk[y] + self.wk[y] * scale * rng.standard_normal(m))
        return G * r[:, None], y

    def log_posterior(self, Z, scale):
        r = np.linalg.norm(Z, axis=1)[:, None]
        w = self.wk[None] * scale
        lc = (
            np.logaddexp(-0.5 * ((r - self.rk[None]) / w) ** 2, -0.5 * ((r + self.rk[None]) / w) ** 2)
            - np.log(w)
            + np.log(self.pri)[None]
        )
        return lc - logsumexp(lc, axis=1, keepdims=True)


def observe(rng, Z, Dmax=256):
    """Random map of the latent inputs to at most Dmax features; some tasks receive additional noise features."""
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
        H = (
            int(rng.integers(max(2 * d, 8), max(2 * d, 8) + min(Dmax - 2 * d, 2 * d + 32) + 1))
            if 2 * d < Dmax
            else Dmax
        )
        W = rng.standard_normal((d, H)) / np.sqrt(d) * float(np.exp(rng.uniform(-0.5, 0.8)))
        b = rng.standard_normal(H) * float(rng.uniform(0.0, 1.5))
        lam = float(np.exp(rng.uniform(np.log(0.05), np.log(0.5))))
        X = np.concatenate([np.maximum(Z @ W + b, 0), lam * Z], axis=1)
    else:
        blocks = [Z * np.exp(rng.uniform(-0.5, 0.5, d))]
        ne = int(rng.integers(1, d + 2))
        Wr = rng.standard_normal((d, ne)) * float(np.exp(rng.uniform(np.log(0.3), np.log(2.0)))) / np.sqrt(min(d, 4))
        blocks.append(float(np.exp(rng.uniform(np.log(0.1), np.log(1.0)))) * np.sin(Z @ Wr + rng.uniform(0, 6.28, ne)))
        i = rng.integers(0, d, ne)
        j = rng.integers(0, d, ne)
        blocks.append(float(rng.uniform(0.05, 0.4)) * Z[:, i] * Z[:, j])
        X = np.concatenate(blocks, axis=1)
    if rng.random() < 0.35 and X.shape[1] < Dmax:
        k = int(rng.integers(1, max(2, min(Dmax - X.shape[1], 2 * X.shape[1])) + 1))
        s = float(np.median(X.std(0))) * float(np.exp(rng.uniform(np.log(0.05), np.log(1.0))))
        X = np.concatenate([X, s * rng.standard_normal((n, k))], axis=1)
    return X[:, :Dmax].astype(np.float32), kind


def class_distribution(rng, family, C, d, pri):
    """Model of a family with the range of the logarithm of its separation parameter.

    The last value states whether the Bayes error increases with the parameter."""
    if family in ("gaussian", "student"):
        return MixtureModel(rng, C, d, pri, family), np.log(0.02), np.log(60.0), False
    if family == "teacher":
        return TeacherModel(rng, C, d, pri), np.log(0.01), np.log(30.0), True
    return ShellModel(rng, C, d, pri), np.log(0.02), np.log(20.0), True


def bayes_error(model, rng, m, parameter, T):
    """Monte Carlo estimates of the Bayes error with and without the label noise T."""
    if isinstance(model, TeacherModel):
        Z = model.inputs(rng, m)
    else:
        Z, _ = model.sample(rng, m, parameter)
    P = np.exp(model.log_posterior(Z, parameter))
    return float((1 - (P @ T).max(1)).mean()), float((1 - P.max(1)).mean())


def sample_task(rng, samples=15000, max_roughness=0.8, attempts=6, observation=observe):
    """Task whose nearest neighbors carry information about the class probabilities.

    Draws with a posterior roughness of at least max_roughness are replaced (at most `attempts` draws)."""
    for _ in range(attempts):
        X, y, ber, description = draw_task(rng, samples, observation)
        if description["roughness"] < max_roughness:
            break
    return X, y, ber, description


def number_of_classes(rng):
    """2 to 10 classes for half of the tasks, 10 to 40 for 30% and 40 to 100 for 20%."""
    u = rng.random()
    if u < 0.5:
        return int(rng.integers(2, 11))
    low, high = (10, 40) if u < 0.8 else (40, 100.5)
    return int(np.exp(rng.uniform(np.log(low), np.log(high))))


def draw_task(rng, samples, observation):
    """Inputs X (n x D), labels y, Bayes error from `samples` Monte Carlo points and a description of the task."""
    family = str(rng.choice(FAMILIES, p=[0.35, 0.15, 0.35, 0.15]))
    C = number_of_classes(rng)
    n = int(np.exp(rng.uniform(np.log(300), np.log(5000))))
    n = int(min(5000, max(n, 12 * C)))
    d = int(np.round(np.exp(rng.uniform(np.log(1), np.log(48)))))
    if family == "shell":
        d = max(2, min(d, 10))
    d = max(1, d)
    pri = rng.dirichlet(np.ones(C) * float(rng.choice([1.0, 5.0, 50.0])))
    pri = np.maximum(pri, 0.2 / C)
    pri /= pri.sum()
    model, lo, hi, increasing = class_distribution(rng, family, C, d, pri)

    # target for the Bayes error without label noise, reached by bisection
    if rng.random() < 0.7:
        target = float(np.exp(rng.uniform(np.log(0.001), np.log(0.5))))
    else:
        target = float(rng.uniform(0.0, 0.9))
    target *= 1 - 1 / C
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        b, _ = bayes_error(model, rng, 1500, float(np.exp(mid)), np.eye(C))
        if (b > target) == increasing:
            hi = mid
        else:
            lo = mid
    parameter = float(np.exp(0.5 * (lo + hi)))

    u = rng.random()
    noise = "none" if u < 0.55 else ("symmetric" if u < 0.75 else "class-dependent")
    T, rate = transition(rng, C, noise)
    ber, ber_without_noise = bayes_error(model, rng, samples, parameter, T)
    Z, y = model.sample(rng, n, parameter)
    if noise != "none":
        u = rng.random((n, 1))
        y = np.minimum((T[y].cumsum(1) < u).sum(1), C - 1)
    X, map_name = observation(rng, Z)
    P = np.exp(model.log_posterior(Z, parameter)) @ T
    description = dict(
        family=family,
        C=C,
        n=n,
        d=d,
        D=X.shape[1],
        map=map_name,
        noise=noise,
        noise_rate=rate,
        ber_without_noise=ber_without_noise,
        superclasses=bool(getattr(model, "superclasses", False)),
        roughness=posterior_roughness(X, P, rng),
    )
    return X, y.astype(int), ber, description


def posterior_roughness(X, P, rng):
    """Mean total-variation distance between the class probabilities P of nearest neighbors, relative to random pairs.

    Values near one mean that neighbors carry no information about each other's class probabilities."""
    _, nearest = nearest_neighbors(X, 1)
    neighbors = 0.5 * np.abs(P - P[nearest[:, 0]]).sum(1).mean()
    random_pairs = 0.5 * np.abs(P - P[rng.permutation(len(P))]).sum(1).mean()
    return float(neighbors / max(random_pairs, 1e-12))
