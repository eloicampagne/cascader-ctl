"""Tuning seeds of the image datasets on a validation pool disjoint from the evaluation images.

In final_table.py the tuning seeds 500..504 draw the test images of their tasks from the source
test split, the same split the evaluation seeds 0..19 draw from, so the selected (rate, C, lam)
were scored on images that also enter the evaluation. Here a fixed pool of the source training
split (VAL_FRAC of it, drawn once with VAL_SEED) is held out: tuning tasks train on the rest of the
training split and are scored on the pool. The PCA basis (FMNIST, CIFAR) is the one of
final_table.py, fitted on the training split without labels, and never sees a test image.

Writes results/final_valpool/{ds}_{model}_{seed}.csv in the format of final_table.py; the
evaluation rows of results/final are reused unchanged (valpool_report.py).

    python3.12 valpool_tune.py --workers 8
"""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

os.environ.setdefault("CTL_FINAL_OUT", "final_valpool")

import final_table as FT                                                  # noqa: E402
from cascader.config import get_config                                    # noqa: E402
from cascader.data import images as IM                                    # noqa: E402
from cascader.tasks import TaskCollection                                 # noqa: E402
from cascader.experiments._common import TUNE_OFFSET                      # noqa: E402

VAL_SEED = 12345
VAL_FRAC = 0.2


def _split(n):
    idx = np.random.default_rng(VAL_SEED).permutation(n)
    k = int(round(VAL_FRAC * n))
    return np.sort(idx[k:]), np.sort(idx[:k])


def image_valpool(dataset, seed, T=200, n_clusters=20, n_train=64, n_test=128):
    Xtr, ytr, _, _ = IM._pca_features(dataset, None)
    rest, val = _split(len(Xtr))
    rng = np.random.default_rng(seed)
    Xt, yt, Xe, ye, clusters = IM.generate_clustered_binary_tasks(
        Xtr[rest], ytr[rest], Xtr[val], ytr[val], n_tasks=T, n_clusters=n_clusters,
        n_train_per_task=n_train, n_test_per_task=n_test, rng=rng)
    nodes = list(range(T))
    X_tr = {v: Xt[v] for v in nodes}
    y_tr = {v: yt[v] for v in nodes}
    D, G = IM.gradient_geometry(nodes, X_tr, y_tr)
    return TaskCollection(nodes=nodes, X_train=X_tr, y_train=y_tr,
                          X_test={v: Xe[v] for v in nodes}, y_test={v: ye[v] for v in nodes},
                          D=D, proxies=G, root=IM.medoid_root(nodes, X_tr), task="classification",
                          name=dataset, meta={"cluster_ids": clusters, "seed": seed, "valpool": True})


def celeba_valpool(seed, n_tasks=400, n_clusters=5, n_train=64, n_test=128):
    root_dir = IM.data_dir(None) / "celeba_features"
    Xtr = np.load(root_dir / "X_train.npy")
    ytr = np.load(root_dir / "y_train.npy")
    rest, val = _split(len(Xtr))
    Xte, yte = Xtr[val], ytr[val]
    Xtr, ytr = Xtr[rest], ytr[rest]
    # same draws as celeba_collection, with the pool in place of the test split
    rng = np.random.default_rng(seed)
    n_attrs = ytr.shape[1]
    all_pairs = [(i, j) for i in range(n_attrs) for j in range(i + 1, n_attrs)]
    cluster_pairs = [all_pairs[i] for i in rng.choice(len(all_pairs), size=n_clusters, replace=False)]
    cluster_ids = np.repeat(np.arange(n_clusters), n_tasks // n_clusters)
    if len(cluster_ids) < n_tasks:
        cluster_ids = np.concatenate([cluster_ids, rng.choice(n_clusters, size=n_tasks - len(cluster_ids))])
    rng.shuffle(cluster_ids)

    def sample(X, Y, ai, aj, per_class):
        mi, mj = Y[:, ai] == 1, Y[:, aj] == 1
        idx_i = np.where(mi & ~(mi & mj))[0]
        idx_j = np.where(mj & ~(mi & mj))[0]
        if len(idx_i) < per_class or len(idx_j) < per_class:
            return None
        si = rng.choice(idx_i, size=per_class, replace=False)
        sj = rng.choice(idx_j, size=per_class, replace=False)
        return (np.vstack([X[si], X[sj]]).astype(np.float32),
                np.hstack([np.ones(per_class), np.zeros(per_class)]).astype(np.float32))

    X_tr, y_tr, X_te, y_te, kept, v = {}, {}, {}, {}, [], 0
    for cid in cluster_ids:
        ai, aj = cluster_pairs[cid]
        tr = sample(Xtr, ytr, ai, aj, n_train // 2)
        te = sample(Xte, yte, ai, aj, n_test // 2)
        if tr is None or te is None:
            continue
        X_tr[v], y_tr[v] = tr
        X_te[v], y_te[v] = te
        kept.append(int(cid))
        v += 1
    nodes = list(X_tr)
    D, G = IM.gradient_geometry(nodes, X_tr, y_tr)
    return TaskCollection(nodes=nodes, X_train=X_tr, y_train=y_tr, X_test=X_te, y_test=y_te,
                          D=D, proxies=G, root=IM.medoid_root(nodes, X_tr), task="classification",
                          name="CelebA", meta={"seed": seed, "requested_tasks": n_tasks,
                                               "cluster_ids": np.array(kept), "valpool": True})


_orig_load = FT.load


def load(ds, seed):
    if seed < TUNE_OFFSET or ds not in ("FMNIST", "CIFAR", "CelebA"):
        return _orig_load(ds, seed)
    c = celeba_valpool(seed) if ds == "CelebA" else image_valpool(ds, seed)
    return c, get_config(ds)


FT.load = load    # module level, so spawned workers patch it on import too


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="linear,mlp")
    ap.add_argument("--datasets", default="FMNIST,CIFAR,CelebA")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    FT.OUT.mkdir(parents=True, exist_ok=True)
    seeds = list(range(TUNE_OFFSET, TUNE_OFFSET + 5))
    jobs = [(d, m, s) for m in a.models.split(",") for d in a.datasets.split(",") for s in seeds]
    with Pool(a.workers) as pool:
        for name, secs in pool.imap_unordered(FT.job, jobs):
            print(f"{name} {secs:.0f}s", flush=True)
    print("done", flush=True)
