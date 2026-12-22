"""Real labels with a known Bayes error: tables in which the same measurement occurs many times.

The inputs are combinations of measured values on a coarse scale. All rows whose combination of values occurs at
least 200 times form the population, and the label shares of a combination are its class probabilities. Uniform
noise of half the grid spacing separates equal inputs and leaves the Bayes error unchanged.

  tables    five tables in four versions each
  variants  equal class shares, and 8 or 32 added features that do not depend on the label
  stations  rain and snow observations drawn from many or few weather stations

usage: python recurring_inputs.py {tables,variants,stations}
"""

import gzip
import io
import os
import sys
import tarfile
import zipfile

import numpy as np
import pandas as pd

import paths
from benchmark_tools import bayes_error, evaluate, save, seed_of
from pools import covertype

TABLES = ("rainsnow", "diabetes", "covtype", "skin", "census")


def raw(name):
    return os.path.join(paths.RAW, name)


def levels(x, k):
    """Integer levels with nearly equal counts; equal values stay in one level."""
    limits = np.unique(np.quantile(x, np.arange(1, k) / k))
    return np.unique(np.searchsorted(limits, x, side="left"), return_inverse=True)[1]


def label_counts(cell, y):
    T = np.zeros((cell.max() + 1, y.max() + 1))
    np.add.at(T, (cell, y), 1)
    return T


def mutual_information(x, y):
    P = label_counts(x, y) / len(y)
    Q = P.sum(1, keepdims=True) * P.sum(0, keepdims=True)
    m = P > 0
    return float((P[m] * np.log(P[m] / Q[m])).sum())


def census():
    outer = zipfile.ZipFile(raw("census.zip")).read("census.tar.gz")
    archive = tarfile.open(fileobj=io.BytesIO(outer))
    name = [m for m in archive.getnames() if m.endswith(("census-income.data", "census-income.data.gz"))][0]
    content = archive.extractfile(name).read()
    content = gzip.decompress(content) if name.endswith(".gz") else content
    d = pd.read_csv(io.BytesIO(content), header=None, skipinitialspace=True)
    numeric = [c for c in d.columns[:-1] if pd.api.types.is_numeric_dtype(d[c]) and c != 24]  # 24: sampling weight
    return d[numeric].to_numpy(float), d.iloc[:, -1].astype(str).str.contains(r"50000\+").to_numpy(int)


def table(name):
    """Measured features and labels."""
    if name == "diabetes":
        d = pd.read_csv(raw("diabetes.csv")).drop(columns="ID")
        return d.drop(columns="Diabetes_binary").to_numpy(float), d["Diabetes_binary"].to_numpy(int)
    if name == "covtype":
        A = covertype()
        return A[:, :10].astype(float), A[:, -1].astype(int) - 1
    if name == "skin":
        A = np.loadtxt(io.BytesIO(zipfile.ZipFile(raw("skin.zip")).read("Skin_NonSkin.txt")))
        return A[:, :-1], A[:, -1].astype(int) - 1
    return census()


def observations(*columns):
    """Rain and snow observations; temperatures in tenths of a degree."""
    names = ["Air_Temp", "Dewpoint", "Snow_Phase", *columns]
    types = {c: str if c in ("Station_ID", "Date") else np.float32 for c in names}
    d = pd.read_csv(raw("rainsnow.csv"), usecols=names, dtype=types).dropna()
    for c in ("Air_Temp", "Dewpoint"):
        d[c] = np.round(d[c].to_numpy() * 10).astype(int)
    return d


def versions(name):
    """Name, integer grid (rows x features) and labels of the four versions of a table."""
    if name == "rainsnow":
        d = observations()
        for lo, hi in ((-50, 100), (-20, 60), (0, 40), (10, 30)):
            e = d[(d.Air_Temp >= lo) & (d.Air_Temp <= hi)]
            grid = e[["Air_Temp", "Dewpoint"]].to_numpy()
            yield f"{lo // 10} to {hi // 10} C", grid, e.Snow_Phase.to_numpy().astype(int)
        return
    X, y = table(name)
    information = [mutual_information(levels(X[:, j], 8), y) for j in range(X.shape[1])]
    order = np.argsort(-np.array(information), kind="stable")
    if X.shape[1] == 3:
        choices = [(order, k, "") for k in (4, 6, 8, 12)]
    else:
        choices = [(order[:3], 8, ""), (order[:4], 6, ""), (order[:5], 4, ""), (order[1:5], 6, " (ranks 2-5)")]
    for features, k, note in choices:
        grid = np.stack([levels(X[:, j], k) for j in features], 1)
        yield f"{len(features)} features, {k} levels{note}", grid, y


def population(grid, y, least=200):
    """Rows with frequent combinations of values, index of the combination, class probabilities and Bayes error."""
    cell = np.unique(grid, axis=0, return_inverse=True)[1].ravel()
    frequent = np.bincount(cell)[cell] >= least
    grid, cell = grid[frequent], np.unique(cell[frequent], return_inverse=True)[1]
    y = np.unique(y[frequent], return_inverse=True)[1]
    T = label_counts(cell, y)
    return grid, y, cell, T / T.sum(1, keepdims=True), float(1 - T.max(1).sum() / T.sum())


def separated(grid, idx, mean, sd, rng):
    """Standardized inputs of the rows idx with uniform noise of half the grid spacing."""
    noise = rng.uniform(-0.25, 0.25, (len(idx), grid.shape[1]))
    return (grid[idx] - mean + noise) / sd


def tables():
    for name in TABLES:
        for v, (version, grid, y) in enumerate(versions(name)):
            grid, y, cell, P, ber = population(grid, y)
            mean, sd, C = grid.mean(0), np.maximum(grid.std(0), 1e-9), P.shape[1]
            print(name, version, len(y), "rows, Bayes error", round(ber, 4))
            for n in (1000, 4000):
                for r in range(3):
                    seed = seed_of("recurring_inputs", name, v, n, r)
                    rng = np.random.default_rng(seed)
                    idx = rng.choice(len(y), n, replace=False)
                    X = separated(grid, idx, mean, sd, rng).astype(np.float32)
                    row = dict(rep=name, version=version, n=n, r=r, C=C, cells=len(P), ber=ber, seed=seed)
                    yield row | evaluate(X, y[idx], C, seed, P=P[cell[idx]])


def equal_shares(y, cell, P):
    """Sampling weights that give all classes the same share, with the class probabilities and the Bayes error."""
    weight = (0.5 / np.bincount(y))[y]
    T = np.zeros_like(P)
    np.add.at(T, (cell, y), weight)
    return weight / weight.sum(), T / T.sum(1, keepdims=True), float(1 - T.max(1).sum())


def variants():
    # the added features are sentence vectors of news articles, which are not related to the labels
    text = np.load(os.path.join(paths.FEATURES, "agnews.npz"))["X"]
    text = text[:, text.std(0) > 1e-4]
    text = (text - text.mean(0)) / text.std(0)
    for name in TABLES:
        for v, (version, grid0, y0) in enumerate(versions(name)):
            for shares in ("original", "equal shares") if name in ("diabetes", "census") else ("original",):
                grid, y, cell, P, ber = population(grid0, y0)
                weights = None
                if shares == "equal shares":
                    weights, P, ber = equal_shares(y, cell, P)
                mean, sd, C = grid.mean(0), np.maximum(grid.std(0), 1e-9), P.shape[1]
                for added, repeats in ((0, 3),) if shares == "equal shares" else ((8, 2), (32, 2)):
                    for n in (1000, 4000):
                        for r in range(repeats):
                            seed = seed_of("recurring_variants", name, v, shares, added, n, r)
                            rng = np.random.default_rng(seed)
                            idx = rng.choice(len(y), n, replace=weights is not None, p=weights)
                            X = separated(grid, idx, mean, sd, rng)
                            if added:
                                rows = rng.choice(len(text), n, replace=False)
                                columns = rng.choice(text.shape[1], added, replace=False)
                                X = np.c_[X, text[np.ix_(rows, columns)]]
                            row = dict(rep=name, version=version, shares=shares, added=added, n=n, r=r, C=C, ber=ber)
                            X = X.astype(np.float32)
                            yield row | dict(seed=seed) | evaluate(X, y[idx], C, seed, P=P[cell[idx]])


def stations():
    d = observations("Station_ID", "Date", "Hour")
    d = d[(d.Air_Temp >= 0) & (d.Air_Temp <= 40)]
    frequent = d.groupby(["Air_Temp", "Dewpoint"]).Snow_Phase.transform("size") >= 200
    d = d[frequent].sort_values(["Station_ID", "Date", "Hour"], kind="stable")
    grid, y, cell, P, ber = population(d[["Air_Temp", "Dewpoint"]].to_numpy(), d.Snow_Phase.to_numpy().astype(int))
    mean, sd = grid.mean(0), grid.std(0)
    station = pd.factorize(d.Station_ID)[0]
    start = np.r_[0, np.flatnonzero(np.diff(station)) + 1]
    count = np.diff(np.r_[start, len(station)])
    for k in (2000, 200, 40):
        run = 2000 // k  # consecutive observations per station
        eligible = np.flatnonzero(count >= run)
        for r in range(20):
            seed = seed_of("stations", k, r)
            rng = np.random.default_rng(seed)
            chosen = rng.choice(eligible, k, replace=False, p=count[eligible] / count[eligible].sum())
            idx = np.concatenate([start[i] + rng.integers(0, count[i] - run + 1) + np.arange(run) for i in chosen])
            X = separated(grid, idx, mean, sd, rng).astype(np.float32)
            row = dict(rep=f"{k} stations", stations=k, ber=ber, sample_ber=bayes_error(P[cell[idx]]), n=2000, r=r, C=2)
            yield row | dict(seed=seed) | evaluate(X, y[idx], 2, seed, slow=False)


FILES = dict(tables="recurring_inputs", variants="recurring_variants", stations="stations")

if __name__ == "__main__":
    save(FILES[sys.argv[1]], list(globals()[sys.argv[1]]()))
