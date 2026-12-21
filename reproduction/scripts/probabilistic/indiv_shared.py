"""Individual from one common initialization, then the backward pass on the Chain-2opt tree.

In final_table.py, Individual draws a fresh initialization per task, so with the MLP its models
share no history and averaging them in the backward pass mixes permuted hidden units. This arm
("Individual-shared") draws one initialization per seed and rate, gives a copy to every task,
trains each task alone with its b steps, and applies the backward pass of final_table.py along
the Chain-2opt tree of the collection with the same (C, lam) grid. It separates the benefit of
averaging compatible parameters from that of the cascaded forward pass.

Same seeds, rates, data, clipping and l2 as final_table.job; rows go to results/final_indshared/
in the format of results/final.

    python3.12 indiv_shared.py --workers 6
"""
import argparse
import copy
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

import final_table as ft

OUT = ft.HERE / "results" / "final_indshared"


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
    for eta in ft.rates(ds, model):
        for b in (1, 2, 4):
            torch.manual_seed(seed)
            init = factory()
            key = f"{eta}|0"
            try:
                models = {v: ft.train_steps(copy.deepcopy(init), tasks.X_train[v], tasks.y_train[v],
                                            b, eta, family, True, l2) for v in nodes}
                P = ft.flat(models, nodes)
            except RuntimeError:
                P = None
            for C in ft.CS:
                for lam in ft.LAMS:
                    sc = {}
                    if P is not None:
                        try:
                            sc = ft.score(ft.backward(P, ref_order, C, lam), tasks, nodes, family, model)
                            sc = sc if all(np.isfinite(list(sc.values()))) else {}
                        except Exception:
                            sc = {}
                    rows.append(dict(base, method="Individual-shared", b=b, eta=f"{key}|{C}|{lam}", **sc))
    pd.DataFrame(rows).to_csv(path, index=False)
    return path.name, time.perf_counter() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="mlp,linear")
    ap.add_argument("--datasets", default=",".join(ft.DATASETS))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = list(range(ft.TUNE_OFFSET, ft.TUNE_OFFSET + 5)) + list(range(20))
    jobs = [(d, m, s) for m in a.models.split(",") for d in a.datasets.split(",") for s in seeds]
    with Pool(a.workers) as pool:
        for name, secs in pool.imap_unordered(job, jobs):
            print(f"{name} {secs:.0f}s", flush=True)
    print("done", flush=True)
