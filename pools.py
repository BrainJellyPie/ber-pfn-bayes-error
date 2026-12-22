"""Pools of examples from which the benchmark datasets are drawn, and the class scores of the teachers.

Each representation is divided into a teacher part and a pool. A logistic regression and a one-hidden-layer network
are fitted to the real labels of the teacher part and give class scores for the examples of the pool. Pixel values
are scaled to [0, 1], image and text features to unit length, and tables are standardized.
"""

import gzip
import io
import os

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import paths
import scientific_tables
from benchmark_tools import unit_length

REPRESENTATIONS = {
    "mnist": "MNIST, pixels",
    "fashion": "Fashion-MNIST, pixels",
    "c10_clip": "CIFAR-10, CLIP features",
    "c10_rn18": "CIFAR-10, ResNet-18 class scores",
    "c100_clip": "CIFAR-100, CLIP features",
    "agnews": "AG News, MiniLM sentence vectors",
    "letter": "Letter",
    "covtype": "Covertype",
    "pendigits": "Pendigits",
    "satimage": "Satimage",
    "optdigits": "Optdigits",
}
SELECTION = ("mnist", "fashion", "letter")  # representations used to choose the statistics and the anchor
FURTHER = scientific_tables.TABLES + ("c10_dino",)  # the 13 further representations
UCI_FILES = {
    "pendigits": ("pendigits.tra", "pendigits.tes", ","),
    "optdigits": ("optdigits.tra", "optdigits.tes", ","),
    "satimage": ("sat.trn", "sat.tst", None),
}
TEACHER_ROWS = dict(letter=8000, covtype=8000, pendigits=4000, satimage=2000, optdigits=2000)


def standardize(X):
    X = X.astype(np.float64)
    sd = X.std(0)
    sd[sd == 0] = 1
    return ((X - X.mean(0)) / sd).astype(np.float32)


def covertype():
    """All rows of Covertype."""
    return np.loadtxt(gzip.open(os.path.join(paths.DATA, "covtype.data.gz")), delimiter=",", dtype=np.float32)


def fashion(split):
    t = pd.read_parquet(os.path.join(paths.DATA, f"fashion_{split}.parquet"))
    X = [np.asarray(Image.open(io.BytesIO(d["bytes"])), np.float32).ravel() / 255.0 for d in t["image"]]
    return np.stack(X).astype(np.float32), t["label"].to_numpy().astype(int)


def uci_table(rep, rng):
    if rep == "letter":
        d = pd.read_csv(os.path.join(paths.DATA, "letter.data"), header=None)
        return d.iloc[:, 1:].to_numpy(float), np.array([ord(c) - 65 for c in d[0]])
    if rep == "covtype":
        A = covertype()
        A = A[rng.permutation(len(A))[:20000]]
        return A[:, :-1], A[:, -1].astype(int) - 1
    *files, separator = UCI_FILES[rep]
    A = np.vstack([np.loadtxt(os.path.join(paths.DATA, f), delimiter=separator) for f in files])
    return A[:, :-1], np.unique(A[:, -1], return_inverse=True)[1]


def parts(rep):
    """Inputs and labels of the pool, inputs and labels of the teacher part."""
    if rep == "mnist":
        d = np.load(os.path.join(paths.DATA, "mnist.npz"))
        X = {k: d[f"x_{k}"].reshape(-1, 784).astype(np.float32) / 255 for k in ("train", "test")}
        return X["test"], d["y_test"].astype(int), X["train"], d["y_train"].astype(int)
    if rep == "fashion":
        return *fashion("test"), *fashion("train")
    if rep == "agnews":
        d = np.load(os.path.join(paths.FEATURES, "agnews.npz"))
        X, y = unit_length(d["X"]), d["y"].astype(int)
        return X[8000:], y[8000:], X[:8000], y[:8000]
    if rep.startswith(("c10_", "c100_")):
        d = np.load(os.path.join(paths.FEATURES, rep + ".npz"))
        return unit_length(d["Xte"]), d["yte"].astype(int), unit_length(d["Xtr"]), d["ytr"].astype(int)
    if rep in TEACHER_ROWS:
        rng = np.random.default_rng(0)
        X, y = uci_table(rep, rng)
        X, p, t = standardize(X), rng.permutation(len(y)), TEACHER_ROWS[rep]
        return X[p[t:]], y[p[t:]], X[p[:t]], y[p[:t]]
    X, y = scientific_tables.load(rep)
    t = min(8000, int(0.4 * len(y)))
    end = t + min(12000, len(y) - t)
    return X[t:end], y[t:end], X[:t], y[:t]


def hidden_layer_scores(network, Z):
    """Class scores of a one-hidden-layer network before the softmax."""
    H = np.maximum(Z @ network.coefs_[0] + network.intercepts_[0], 0)
    return H @ network.coefs_[1] + network.intercepts_[1]


def centered(scores, classes, C):
    """Scores of all C classes with mean zero; classes missing in the teacher part receive a very low score."""
    scores = np.asarray(scores).reshape(len(scores), -1)
    if scores.shape[1] == 1:
        scores = np.c_[-scores / 2, scores / 2]
    L = np.full((len(scores), C), scores.min() - 20.0)
    L[:, classes] = scores
    return L - L.mean(1, keepdims=True)


def build_pool(rep):
    """Inputs X, labels y, number of classes C, class scores of the teachers (lin, mlp) and their errors."""
    file = os.path.join(paths.POOLS, rep + ".npz")
    if os.path.exists(file):
        return dict(np.load(file))
    X, y, Xt, yt = parts(rep)
    C = int(max(y.max(), yt.max()) + 1)
    scaler = StandardScaler().fit(Xt)
    Zt, Z = scaler.transform(Xt), scaler.transform(X)
    linear = LogisticRegression(max_iter=1000).fit(Zt, yt)
    network = MLPClassifier((256,), early_stopping=True, max_iter=200, random_state=0).fit(Zt, yt)
    pool = dict(X=X, y=y, C=C)
    pool["lin"] = centered(linear.decision_function(Z), linear.classes_, C)
    pool["mlp"] = centered(hidden_layer_scores(network, Z), network.classes_, C)
    for teacher in ("lin", "mlp"):
        pool["error_" + teacher] = float((pool[teacher].argmax(1) != y).mean())
    if rep in ("mnist", "fashion"):
        larger = MLPClassifier((512,), early_stopping=True, max_iter=200, random_state=0).fit(Xt, yt)
        pool["error_larger"] = float((larger.predict(X) != y).mean())
    if rep in ("c10_clip", "c10_rn18", "c10_dino"):
        pool["human"] = np.load(os.path.join(paths.DATA, "cifar10h-probs.npy")).astype(np.float64)
    np.savez(file, **pool)
    return pool


def largest_share(pool):
    return np.bincount(pool["y"], minlength=int(pool["C"])).max() / len(pool["y"])


def classifier_error(pool):
    """Lowest error of the classifiers fitted to the teacher part."""
    if "error_larger" in pool:
        return float(pool["error_larger"])
    return float(min(pool["error_lin"], pool["error_mlp"]))
