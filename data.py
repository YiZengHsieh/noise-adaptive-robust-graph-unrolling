"""Public datasets as graph signals (downloaded on first use, cached in data/)."""
import io
import os
import urllib.request
import zipfile

import numpy as np

from model import grid_graph, path_graph, normalized_laplacian

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _split(X, n_train, n_val, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    return (X[idx[:n_train]], X[idx[n_train:n_train + n_val]],
            X[idx[n_train + n_val:]])


def load_digits_ds():
    from sklearn.datasets import load_digits
    X = (load_digits().data / 16.0).astype(np.float32)      # 1797 x 64, 8x8 grid
    tr, va, te = _split(X, 1200, 297)
    return dict(name="Digits", train=tr, val=va, test=te, shape=(8, 8),
                graph=normalized_laplacian(grid_graph(8, 8)),
                source="UCI Optical Recognition of Handwritten Digits (via scikit-learn)")


def load_olivetti_ds():
    from sklearn.datasets import fetch_olivetti_faces
    os.makedirs(DATA_DIR, exist_ok=True)
    X = fetch_olivetti_faces(data_home=DATA_DIR, shuffle=False).data  # 400 x 4096
    X = X.reshape(-1, 16, 4, 16, 4).mean(axis=(2, 4)).reshape(-1, 256)
    tr, va, te = _split(X.astype(np.float32), 260, 60)
    return dict(name="Olivetti", train=tr, val=va, test=te, shape=(16, 16),
                graph=normalized_laplacian(grid_graph(16, 16)),
                source="AT&T Olivetti Faces, 4x4 block-averaged to 16x16 (via scikit-learn)")


def load_har_ds():
    os.makedirs(DATA_DIR, exist_ok=True)
    cache = os.path.join(DATA_DIR, "har_total_acc_x.npy")
    if os.path.exists(cache):
        X = np.load(cache)
    else:
        url = ("https://archive.ics.uci.edu/static/public/240/"
               "human+activity+recognition+using+smartphones.zip")
        raw = urllib.request.urlopen(url, timeout=300).read()
        outer = zipfile.ZipFile(io.BytesIO(raw))
        inner_name = [n for n in outer.namelist() if n.endswith(".zip")][0]
        inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
        parts = []
        for split in ("train", "test"):
            name = [n for n in inner.namelist()
                    if n.endswith(f"total_acc_x_{split}.txt")][0]
            parts.append(np.loadtxt(io.BytesIO(inner.read(name))))
        X = np.vstack(parts).astype(np.float32)             # 10299 x 128
        np.save(cache, X)
    rng = np.random.default_rng(0)
    X = X[rng.permutation(len(X))[:3000]]                   # fixed subset
    mu, sd = X[:2000].mean(), X[:2000].std()
    X = ((X - mu) / sd).astype(np.float32)
    return dict(name="HAR", train=X[:2000], val=X[2000:2400], test=X[2400:],
                shape=(128,), graph=normalized_laplacian(path_graph(128)),
                source="UCI HAR total_acc_x inertial signals, 3000-signal subset, z-scored")


def load_all():
    return [load_digits_ds(), load_olivetti_ds(), load_har_ds()]
