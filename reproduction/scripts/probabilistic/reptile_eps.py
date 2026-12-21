"""Reptile arm of final_table.py at smaller interpolation steps eps.

In results/final, Reptile selects the lower edge eps = 0.1 of its grid in 13 of the 42
cells. This script adds eps in EPS_LOW for the (dataset, model) pairs where that happens,
with everything else as in final_table.job: same seeds, rates, local steps, Chain-2opt
reference tree for the backward pass, same (C, lam) grid. Rows go to results/final_eps/
in the format of results/final, so final_report.load can read both folders and select
eps among the union on the tuning seeds.

    python reptile_eps.py --workers 11
"""
import argparse
import copy
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import final_table as ft

EPS_LOW = (0.01, 0.03)
PAIRS = (("Syn", "linear"), ("Syn", "mlp"), ("FMNIST", "linear"), ("FMNIST", "mlp"),
         ("CIFAR", "mlp"), ("CelebA", "mlp"))
OUT = ft.HERE / "results" / "final_eps"


def job(args):
    ds, model, seed = args
    path = OUT / f"{ds}_{model}_{seed}.csv"
    if path.exists():
        return path.name, 0.0
    t0 = time.perf_counter()
    tasks, cfg = ft.load(ds, seed)
    family = ft.family_of(tasks)
    l2 = float(cfg.reg)
    factory = ft.model_factory(model, tasks.d)
    nodes = list(tasks.nodes)
    split = "tune" if seed >= ft.TUNE_OFFSET else "eval"
    base = dict(dataset=ds, model=model, seed=seed, split=split, T=tasks.T)
    ref_order = ft.order_of(ft.build_structure("Chain-2opt", tasks, cfg, np.random.default_rng(10_000 + seed)),
                            nodes)
    rows = []

    def emit(b, key, P):
        for C in ft.CS:
            for lam in ft.LAMS:
                try:
                    sc = ft.score(ft.backward(P, ref_order, C, lam), tasks, nodes, family, model)
                    sc = sc if all(np.isfinite(list(sc.values()))) else {}
                except Exception:
                    sc = {}
                rows.append(dict(base, method="Reptile", b=b, eta=f"{key}|{C}|{lam}", **sc))

    for eta in ft.rates(ds, model):
        for eps in EPS_LOW:
            try:
                init = ft.reptile(tasks, eta, eps, family, factory, seed, l2)
            except RuntimeError:
                init = None
            for b in (1, 2, 4):
                try:
                    if init is None:
                        raise RuntimeError
                    models = {v: ft.train_steps(copy.deepcopy(init), tasks.X_train[v], tasks.y_train[v],
                                                b, eta, family, True, l2) for v in nodes}
                    emit(b, f"{eta}|{eps}", ft.flat(models, nodes))
                except RuntimeError:
                    for C in ft.CS:
                        for lam in ft.LAMS:
                            rows.append(dict(base, method="Reptile", b=b, eta=f"{eta}|{eps}|{C}|{lam}"))
    pd.DataFrame(rows).to_csv(path, index=False)
    return path.name, time.perf_counter() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=11)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = list(range(ft.TUNE_OFFSET, ft.TUNE_OFFSET + 5)) + list(range(20))
    jobs = [(d, m, s) for d, m in PAIRS for s in seeds]
    with Pool(a.workers) as pool:
        for name, secs in pool.imap_unordered(job, jobs):
            print(f"{name} {secs:.0f}s", flush=True)
    print("done", flush=True)
