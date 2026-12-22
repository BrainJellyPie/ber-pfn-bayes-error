"""Simulated gamma-ray measurements with an exact likelihood; the exposure time sets the Bayes error.

Five sources differ in their emission lines. A measurement is a vector of Poisson counts in 128 energy channels with
a log-normal background level, and the class probabilities follow from the likelihood integrated over the
background.

usage: python photon_counts.py
"""

import numpy as np
from scipy.special import logsumexp

from benchmark_tools import bayes_error, evaluate, save, seed_of

CHANNELS = np.arange(128)
LINES = [  # channel and relative intensity of the emission lines of each source
    [(30, 1.0), (75, 0.5)],
    [(33, 1.0), (82, 0.4)],
    [(30, 0.7), (55, 0.7)],
    [(45, 1.0), (75, 0.4)],
    [(40, 0.6), (60, 0.5), (95, 0.4)],
]


def line_spectrum(channel, intensity):
    """Peak of an emission line and the scattered photons at lower energies."""
    width = 1.5 + 0.03 * channel
    peak = intensity * np.exp(-0.5 * ((CHANNELS - channel) / width) ** 2) / width
    return peak + 0.004 * intensity * (CHANNELS < 0.8 * channel)


SIGNAL = np.stack([sum(line_spectrum(c, w) for c, w in lines) for lines in LINES])
SIGNAL /= SIGNAL.sum(1, keepdims=True)
BACKGROUND = np.exp(-CHANNELS / 40.0)
BACKGROUND /= BACKGROUND.sum()
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(64)
LEVELS = np.exp(np.log(2.0) + 0.5 * NODES)  # background level relative to the signal
LOG_WEIGHTS = np.log(WEIGHTS / WEIGHTS.sum())


def measure(rng, m, exposure):
    """Counts and sources of m measurements."""
    source = rng.integers(0, 5, m)
    level = np.exp(np.log(2.0) + 0.5 * rng.standard_normal(m))
    rate = exposure * (SIGNAL[source] + level[:, None] * BACKGROUND)
    return rng.poisson(rate).astype(np.float64), source


def posterior(X, exposure):
    """Exact class probabilities of the counts."""
    L = []
    for signal in SIGNAL:
        rates = exposure * (signal + LEVELS[:, None] * BACKGROUND)
        L.append(X @ np.log(rates).T - exposure * (1 + LEVELS) + LOG_WEIGHTS)
    L = logsumexp(np.stack(L, 1), axis=2)
    return np.exp(L - logsumexp(L, axis=1, keepdims=True))


def error_at(exposure, m, seed=0):
    X, _ = measure(np.random.default_rng(seed), m, exposure)
    return bayes_error(posterior(X, exposure))


def exposure_for(target):
    """Exposure time at which the Bayes error reaches the target; the Bayes error falls with the exposure."""
    lo, hi = 0.0, 9.0
    for _ in range(25):
        mid = (lo + hi) / 2
        if error_at(np.exp(mid), 20000) > target:
            lo = mid
        else:
            hi = mid
    return float(np.exp((lo + hi) / 2))


if __name__ == "__main__":
    rows = []
    for target in (0.01, 0.03, 0.07, 0.15, 0.25, 0.40):
        exposure = exposure_for(target)
        ber = error_at(exposure, 200000, seed=1)
        for n in (1000, 4000):
            for r in range(3):
                seed = seed_of("photon_counts", target, n, r)
                X, y = measure(np.random.default_rng(seed), n, exposure)
                P = posterior(X, exposure)
                for form, Z in (("counts", X), ("square root", np.sqrt(X))):
                    row = dict(rep=form, target=target, exposure=exposure, ber=ber, n=n, r=r, C=5, seed=seed)
                    rows.append(row | evaluate(Z.astype(np.float32), y, 5, seed, P=P))
    save("photon_counts", rows)
