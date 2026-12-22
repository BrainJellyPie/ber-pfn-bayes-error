"""Tables of scientific measurements: standardized features and class indices in random order.

usage: python scientific_tables.py      reads the raw files in work/data/raw and writes work/tables/*.npz
"""

import gzip
import io
import os
import subprocess
import zipfile

import numpy as np
import pandas as pd

import paths

TABLES = (
    "magic",
    "miniboone",
    "susy",
    "higgs",
    "jets",
    "crop",
    "sensorless",
    "shuttle",
    "drybean",
    "har",
    "gasdrift",
    "eeg",
)
LARGE_CLASSES = ("helena",)  # table with 100 classes


def raw(name):
    return os.path.join(paths.RAW, name)


def member(archive, ending):
    """Content of the first file of an archive with the given ending."""
    z = zipfile.ZipFile(raw(archive))
    return z.read([m for m in z.namelist() if m.endswith(ending)][0])


def arff(text):
    body = text[text.upper().index("@DATA") + 5 :]
    return pd.read_csv(io.StringIO(body.strip()), header=None)


def label_last(d):
    return d.iloc[:, :-1].to_numpy(float), d.iloc[:, -1]


def label_first(d):
    return d.iloc[:, 1:].to_numpy(np.float32), d.iloc[:, 0]


def magic():
    return label_last(pd.read_csv(raw("magic04.data"), header=None))


def miniboone():
    with open(raw("miniboone.txt")) as f:
        signal, background = map(int, f.readline().split())
    X = np.loadtxt(raw("miniboone.txt"), skiprows=1, dtype=np.float32)
    y = np.r_[np.ones(signal, int), np.zeros(background, int)]
    measured = X[:, 0] > -900  # rows without a measurement have the value -999
    return X[measured], y[measured]


def susy():
    with gzip.open(raw("susy_head.gz"), "rt") as f:
        return label_first(pd.read_csv(f, header=None, nrows=1_200_000, dtype=np.float32))


def openml(name):
    d = pd.read_parquet(raw(name + ".pq")).replace("?", np.nan).dropna()
    return d.drop(columns="class").astype(np.float32).to_numpy(), d["class"].astype(str)


def higgs():
    return openml("higgs")


def jets():
    return openml("jets")


def crop():
    return label_first(pd.read_csv(io.BytesIO(member("crop.zip", "WinnipegDataset.txt")), dtype=np.float32))


def sensorless():
    return label_last(pd.read_csv(io.BytesIO(member("sensorless.zip", ".txt")), sep=r"\s+", header=None))


def shuttle():
    train = subprocess.run(["gzip", "-dc", raw("shuttle.trn.Z")], capture_output=True, check=True).stdout
    parts = [train, member("shuttle.tst", "shuttle.tst")]
    return label_last(pd.concat([pd.read_csv(io.BytesIO(p), sep=" ", header=None) for p in parts]))


def drybean():
    return label_last(arff(member("drybean.zip", ".arff").decode("latin-1")))


def har():
    z = zipfile.ZipFile(io.BytesIO(member("har.zip", "UCI HAR Dataset.zip")))
    files = [("train/X_train.txt", "train/y_train.txt"), ("test/X_test.txt", "test/y_test.txt")]
    X, y = zip(*[[np.loadtxt(io.BytesIO(z.read("UCI HAR Dataset/" + f))) for f in pair] for pair in files])
    return np.vstack(X), np.concatenate(y).astype(int)


def gasdrift():
    X, y = [], []
    for batch in range(1, 11):
        for line in member("gasdrift.zip", f"batch{batch}.dat").decode().strip().split("\n"):
            values = line.split()
            y.append(int(values[0].split(";")[0]))
            X.append([float(v.split(":")[1]) for v in values[1:]])
    return np.array(X), np.array(y)


def eeg():
    X, y = label_last(arff(member("eeg.zip", ".arff").decode("latin-1")))
    spread = np.percentile(X, 75, 0) - np.percentile(X, 25, 0)
    valid = (np.abs(X - np.median(X, 0)) < 20 * spread).all(1)  # four rows are recording errors
    return X[valid], y[valid]


def helena():
    with open(raw("helena.arff")) as f:
        return label_first(arff(f.read()))


def load(name):
    """Standardized features and class indices; classes with fewer than 30 rows are left out."""
    file = os.path.join(paths.TABLES, name + ".npz")
    if not os.path.exists(file):
        X, y = globals()[name]()
        y = np.unique(np.asarray(y), return_inverse=True)[1]
        frequent = np.bincount(y)[y] >= 30
        X, y = X[frequent], np.unique(y[frequent], return_inverse=True)[1]
        mean, sd = X.astype(np.float64).mean(0), X.astype(np.float64).std(0)
        X = ((X - mean) / np.where(sd == 0, 1, sd)).astype(np.float32)[:, sd > 0]
        p = np.random.default_rng(0).permutation(len(y))
        np.savez(file, X=X[p], y=y[p])
    d = np.load(file)
    return d["X"], d["y"]


if __name__ == "__main__":
    for name in TABLES + LARGE_CLASSES:
        X, y = load(name)
        print(name, X.shape, int(y.max() + 1), "classes")
