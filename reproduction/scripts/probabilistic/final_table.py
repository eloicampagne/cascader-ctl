"""Main tables with the backward pass: seven methods, seven collections, linear
and MLP local models, every method given the same post-processing.

Forward pass: the package's trees and floor-one SLE allocation, full-batch
gradient steps clipped at 1, l2 of the collection added to the gradient (the
package's train_steps). Backward pass, at no gradient cost, on each method's
models: smoothing along a tree with coefficient C, then shrinkage toward the mean
of the models with coefficient lam. The cascades are smoothed along their own
tree; Individual and Reptile, which have none, along the Chain-2opt tree of the
collection; Star along its own (depth one) tree. C = lam = 0 is the method as
published.

Rows store eta = "rate|k|C|lam" (k = Reptile's eps, 0 otherwise), so any arm
(forward only, fixed C, ...) is re-selected from the same rows. Rate and every
coefficient are selected on the tuning seeds 500..504 (validation slice of 48
rows on the real forecasting collections), scores on evaluation seeds 0..19.

    python final_table.py --model linear --workers 11
"""
import argparse, copy, itertools, os, sys, time
from collections import defaultdict, deque
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
sys.path.insert(0, str(HERE.parents[2] / "src")); sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SCRIPTS)); sys.path.insert(0, str(SCRIPTS / "shared_init"))

from cascader.allocation import individual_alloc                 # noqa: E402
from cascader.config import get_config                           # noqa: E402
from cascader.data import load as pkg_load                       # noqa: E402
from cascader.data.weave import weave_collection                 # noqa: E402
from cascader.experiments._common import ETA_GRID, TUNE_OFFSET, etas_for  # noqa: E402
from cascader.methods import allocate, build_structure           # noqa: E402
from cascader.models import model_factory                        # noqa: E402
from common import scores_from_out, train_steps                  # noqa: E402

torch.set_num_threads(1)
CASC = ("Chain", "Chain-2opt", "CTL-MST", "CTL-Forest")
METHODS = ("Individual", "Star") + CASC
EPS = (0.1, 0.5, 1.0)
K_INNER = 4
CS = (0.0, 0.5, 0.8, 0.9)
LAMS = tuple(float(x) for x in os.environ.get("CTL_LAMS", "0,0.1,0.25,0.5").split(","))
DATASETS = ("Syn", "WEAVE-UK", "Electricity", "Solar-AL", "FMNIST", "CIFAR", "CelebA")
OUT = HERE / "results" / os.environ.get("CTL_FINAL_OUT", "final")


# ---------------------------------------------------------------- data
def load(ds, seed):
    tune = seed >= TUNE_OFFSET
    if ds == "WEAVE-UK":
        c = weave_collection(val_size=48 if tune else 0, sample=False)
        c.__dict__.pop("_tree_cache", None)
        return c, get_config("WEAVE-UK")
    if ds in ("Electricity", "Solar-AL"):
        import pooled_ft_ltsf as L
        c = L.ltsf_collection(ds, tune)
        c.__dict__.pop("_tree_cache", None)
        return c, get_config("WEAVE-UK")
    return pkg_load(ds, seed=seed), get_config(ds)


def rates(ds, model):
    base = "WEAVE-UK" if ds in ("Electricity", "Solar-AL") else ds
    r = set(etas_for(base, model)) | {0.7, 1.0, 2.0, 4.0}
    if model == "linear" and ds in ("FMNIST", "CIFAR", "CelebA"):
        r |= {8.0, 16.0, 32.0}
    return tuple(sorted(r))


def family_of(tasks):
    return "logistic" if tasks.task == "classification" else "mse"


# ---------------------------------------------------------------- training
def run_forward(method, tasks, B, eta, cfg, family, factory, rng, l2):
    X, y = tasks.X_train, tasks.y_train
    if method == "Individual":
        al = individual_alloc(tasks.nodes, B)
        return {v: train_steps(factory(), X[v], y[v], al.get(v, 0), eta, family, True, l2)
                for v in tasks.nodes}, None
    tree = build_structure(method, tasks, cfg, rng)
    al = allocate(method, tree, tasks, B, cfg)
    ch = defaultdict(list)
    for u, v in tree.edges:
        ch[u].append(v)
    r = tree.root
    models = {r: train_steps(factory(), X[r], y[r], al.get(r, 0), eta, family, True, l2)}
    q = deque([r])
    while q:
        u = q.popleft()
        for v in ch[u]:
            models[v] = train_steps(copy.deepcopy(models[u]), X[v], y[v], al.get(v, 0),
                                    eta, family, True, l2)
            q.append(v)
    return models, tree


def reptile(tasks, eta, eps, family, factory, seed, l2):
    torch.manual_seed(seed)
    rng = np.random.default_rng(20_000 + seed)
    theta = factory()
    T = len(tasks.nodes)
    for _ in range(int(round(T / K_INNER))):
        v = tasks.nodes[rng.integers(T)]
        phi = train_steps(copy.deepcopy(theta), tasks.X_train[v], tasks.y_train[v],
                          K_INNER, eta, family, True, l2)
        with torch.no_grad():
            for p, q in zip(theta.parameters(), phi.parameters()):
                p.add_(eps * (q - p))
    return theta


# ---------------------------------------------------------------- backward pass
def flat(models, nodes):
    return np.stack([torch.nn.utils.parameters_to_vector(models[v].parameters())
                     .detach().numpy().astype(np.float64) for v in nodes])


def order_of(tree, nodes):
    idx = {v: i for i, v in enumerate(nodes)}
    ch = {v: [] for v in nodes}
    for u, v in tree.edges:
        ch[u].append(v)
    seq, q = [], deque([tree.root])
    while q:
        u = q.popleft(); seq.append(u); q.extend(ch[u])
    return [(idx[v], [idx[c] for c in ch[v]]) for v in reversed(seq)]


def backward(P, order, C, lam):
    if C > 0:
        P = P.copy()
        for i, kids in order:
            if kids:
                P[i] = (1 - C) * P[i] + C * P[kids].mean(0)
    if lam > 0:
        P = (1 - lam) * P + lam * P.mean(0, keepdims=True)
    return P


def predict(P_row, X, model, d):
    if model == "linear":
        return X @ P_row[:d] + P_row[d]
    h = 32
    W1 = P_row[:h * d].reshape(h, d); b1 = P_row[h * d:h * d + h]
    W2 = P_row[h * d + h:h * d + 2 * h]; b2 = P_row[h * d + 2 * h]
    return np.maximum(X @ W1.T + b1, 0.0) @ W2 + b2


def score(P, tasks, nodes, family, model):
    per = []
    with np.errstate(all="ignore"):
        for i, v in enumerate(nodes):
            X = np.asarray(tasks.X_test[v], dtype=np.float64)
            per.append(scores_from_out(family, predict(P[i], X, model, tasks.d), tasks.y_test[v],
                                       tasks.stats[v] if tasks.stats else None))
    return {k: float(np.mean([p[k] for p in per])) for k in per[0]}


# ---------------------------------------------------------------- one seed
def job(args):
    ds, model, seed = args
    path = OUT / f"{ds}_{model}_{seed}.csv"
    if path.exists():
        return path.name, 0.0
    t0 = time.perf_counter()
    tasks, cfg = load(ds, seed)
    family = family_of(tasks)
    l2 = float(cfg.reg)
    factory = model_factory(model, tasks.d)
    nodes = list(tasks.nodes)
    split = "tune" if seed >= TUNE_OFFSET else "eval"
    base = dict(dataset=ds, model=model, seed=seed, split=split, T=tasks.T)
    ref_order = order_of(build_structure("Chain-2opt", tasks, cfg, np.random.default_rng(10_000 + seed)), nodes)
    rows = []

    def emit(method, b, key, P, order):
        for C, lam in itertools.product(CS, LAMS):
            if order is None and C > 0:
                continue
            try:
                sc = score(backward(P, order, C, lam), tasks, nodes, family, model)
                sc = sc if all(np.isfinite(list(sc.values()))) else {}
            except Exception:
                sc = {}
            rows.append(dict(base, method=method, b=b, eta=f"{key}|{C}|{lam}", **sc))

    def failed(method, b, key):
        for C, lam in itertools.product(CS, LAMS):
            rows.append(dict(base, method=method, b=b, eta=f"{key}|{C}|{lam}"))

    for eta in rates(ds, model):
        for b in (1, 2, 4):
            B = b * tasks.T
            rng = np.random.default_rng(10_000 + seed)
            for m in METHODS:
                torch.manual_seed(seed)
                try:
                    models, tree = run_forward(m, tasks, B, eta, cfg, family, factory, rng, l2)
                    order = ref_order if tree is None else order_of(tree, nodes)
                    emit(m, b, f"{eta}|0", flat(models, nodes), order)
                except RuntimeError:
                    failed(m, b, f"{eta}|0")
        for eps in EPS:
            try:
                init = reptile(tasks, eta, eps, family, factory, seed, l2)
            except RuntimeError:
                init = None
            for b in (1, 2, 4):
                try:
                    if init is None:
                        raise RuntimeError
                    models = {v: train_steps(copy.deepcopy(init), tasks.X_train[v], tasks.y_train[v],
                                             b, eta, family, True, l2) for v in nodes}
                    emit("Reptile", b, f"{eta}|{eps}", flat(models, nodes), ref_order)
                except RuntimeError:
                    failed("Reptile", b, f"{eta}|{eps}")
    pd.DataFrame(rows).to_csv(path, index=False)
    return path.name, time.perf_counter() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="linear,mlp")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--seeds", default=None, help="comma list; default 5 tuning + 20 evaluation")
    ap.add_argument("--workers", type=int, default=11)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else \
        list(range(TUNE_OFFSET, TUNE_OFFSET + 5)) + list(range(20))
    jobs = [(d, m, s) for m in a.models.split(",") for d in a.datasets.split(",") for s in seeds]
    with Pool(a.workers) as pool:
        for name, secs in pool.imap_unordered(job, jobs):
            print(f"{name} {secs:.0f}s", flush=True)
    print("done", flush=True)
