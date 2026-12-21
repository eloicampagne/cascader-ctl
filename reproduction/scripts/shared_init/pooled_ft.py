"""Shared-initialization baselines against the cascades, at matched local budget.

Two baselines (Appendix F.2 of the paper) learn one initialization for all tasks, then give every task the
same b local steps as the cascades:

  Pooled-g        g full-batch steps on the concatenation of the T training sets
                  (g = 0 copies one random initialization), then b steps per task.
  Reptile-c-e     Reptile (Nichol et al., 2018): repeat {draw a task, take k=4
                  local steps from theta, move theta by e times the displacement},
                  for c*T/k iterations, i.e. a meta budget of c local steps per
                  task on average; then b steps per task.

The cascades (Chain, Chain-2opt, CTL-MST, CTL-Forest) and Individual and Star are
rerun on the same seeds and rates with the package pipeline, so every comparison
is paired. Rates are selected per (dataset, model, b, method) on tuning seeds
500..504 (the WEAVE-UK validation slice of 48 rows for WEAVE-UK), scores reported
on evaluation seeds 0..19. Every row records the gradient rows it consumed:
pooled g*N + b*N, Reptile (meta rows) + b*N, cascade b*N plus N for the proxy,
with N the total number of training rows.

    CASCADER_DATA_DIR=<data_links> python3.12 pooled_ft.py --datasets Syn,FMNIST \
        --models linear,mlp --out results
"""
import argparse
import copy
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
CASCADER = HERE.parents[2] / "src"
sys.path.insert(0, str(CASCADER))
from cascader.cascade import train_steps                                     # noqa: E402
from cascader.config import get_config                                       # noqa: E402
from cascader.data import load                                               # noqa: E402
from cascader.data.weave import weave_collection                             # noqa: E402
from cascader.experiments._common import etas_for, evaluate, TUNE_OFFSET     # noqa: E402
from cascader.methods import run_method                                      # noqa: E402
from cascader.models import model_factory                                    # noqa: E402

torch.set_num_threads(1)
B_PER_TASK = (1, 2, 4)
GS = (0, 1, 2, 5, 10, 25, 50, 100, 250, 500)
CS = (1, 5, 25, 100)
EPS = (0.1, 0.5, 1.0)
K_INNER = 4
REFS = ("Individual", "Star", "Chain", "Chain-2opt", "CTL-MST", "CTL-Forest")
VAL_ROWS = 48


def load_split(ds, seed):
    if ds == "WEAVE-UK" and seed >= TUNE_OFFSET:
        return weave_collection(val_size=VAL_ROWS)
    return load(ds, seed=seed)


def rows_of(tasks):
    return {v: len(np.asarray(tasks.y_train[v]).reshape(-1)) for v in tasks.nodes}


def finetune_all(init, tasks, b, eta, cfg):
    out = {}
    for v in tasks.nodes:
        out[v] = train_steps(copy.deepcopy(init), tasks.X_train[v], tasks.y_train[v],
                             b, eta, cfg.task, cfg.reg)
    return out


def score(models, tasks):
    v = evaluate(models, tasks)
    return float(v) if np.isfinite(v) else np.nan


def pooled_snapshots(tasks, eta, cfg, factory, seed):
    Xg = np.concatenate([np.asarray(tasks.X_train[v]) for v in tasks.nodes], axis=0)
    yg = np.concatenate([np.asarray(tasks.y_train[v]) for v in tasks.nodes], axis=0)
    torch.manual_seed(seed)
    base, done, snaps = factory(), 0, {}
    for g in GS:
        try:
            train_steps(base, Xg, yg, g - done, eta, cfg.task, cfg.reg)
            snaps[g] = copy.deepcopy(base)
        except RuntimeError:
            break
        done = g
    return snaps


def reptile_snapshots(tasks, eta, eps, cfg, factory, seed, nrows):
    torch.manual_seed(seed)
    rng = np.random.default_rng(20_000 + seed)
    theta = factory()
    T = len(tasks.nodes)
    snaps, it, meta_rows = {}, 0, 0
    for c in CS:
        target = int(round(c * T / K_INNER))
        try:
            while it < target:
                v = tasks.nodes[rng.integers(T)]
                phi = train_steps(copy.deepcopy(theta), tasks.X_train[v], tasks.y_train[v],
                                  K_INNER, eta, cfg.task, cfg.reg)
                with torch.no_grad():
                    for p, q in zip(theta.parameters(), phi.parameters()):
                        p.add_(eps * (q - p))
                meta_rows += K_INNER * nrows[v]
                it += 1
        except RuntimeError:
            break
        snaps[c] = (copy.deepcopy(theta), meta_rows)
    return snaps


def run_seed(args):
    ds, model, seed, out_dir = args
    path = Path(out_dir) / f"{ds}_{model}_{seed}.csv"
    if path.exists():
        return str(path), 0.0
    t0 = time.perf_counter()
    cfg = get_config(ds)
    tasks = load_split(ds, seed)
    factory = model_factory(model, tasks.d)
    nrows = rows_of(tasks)
    N = sum(nrows.values())
    split = "tune" if seed >= TUNE_OFFSET else "eval"
    base = dict(dataset=ds, model=model, seed=seed, split=split, T=tasks.T, N=N)
    rows = []
    for eta in etas_for(ds, model):
        rng = np.random.default_rng(10_000 + seed)
        for b in B_PER_TASK:
            B = b * tasks.T
            for m in REFS:
                torch.manual_seed(seed)
                try:
                    val = score(run_method(m, tasks, B, eta, cfg, factory, rng=rng), tasks)
                except RuntimeError:
                    val = np.nan
                proxy = N if m not in ("Individual", "Star") else 0
                rows.append(dict(base, eta=eta, b=b, method=m, family="ref", g=np.nan,
                                 c=np.nan, eps=np.nan, rows_grad=b * N + proxy, value=val))
        snaps = pooled_snapshots(tasks, eta, cfg, factory, seed)
        for g in GS:
            for b in B_PER_TASK:
                if g in snaps:
                    try:
                        val = score(finetune_all(snaps[g], tasks, b, eta, cfg), tasks)
                    except RuntimeError:
                        val = np.nan
                else:
                    val = np.nan
                rows.append(dict(base, eta=eta, b=b, method=f"Pooled-{g}", family="pooled",
                                 g=g, c=np.nan, eps=np.nan, rows_grad=(g + b) * N, value=val))
        for eps in EPS:
            snaps = reptile_snapshots(tasks, eta, eps, cfg, factory, seed, nrows)
            for c in CS:
                for b in B_PER_TASK:
                    if c in snaps:
                        init, meta_rows = snaps[c]
                        try:
                            val = score(finetune_all(init, tasks, b, eta, cfg), tasks)
                        except RuntimeError:
                            val = np.nan
                    else:
                        meta_rows, val = c * N, np.nan
                    rows.append(dict(base, eta=eta, b=b, method=f"Reptile-{c}-{eps}",
                                     family="reptile", g=np.nan, c=c, eps=eps,
                                     rows_grad=meta_rows + b * N, value=val))
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="Syn,WEAVE-UK,FMNIST,CIFAR,CelebA")
    ap.add_argument("--models", default="linear,mlp")
    ap.add_argument("--eval-seeds", type=int, default=20)
    ap.add_argument("--tune-seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seeds = list(range(TUNE_OFFSET, TUNE_OFFSET + a.tune_seeds)) + list(range(a.eval_seeds))
    jobs = [(ds, m, s, a.out) for ds in a.datasets.split(",") for m in a.models.split(",")
            for s in seeds]
    with Pool(a.workers) as pool:
        for path, secs in pool.imap_unordered(run_seed, jobs):
            print(f"{Path(path).name} {secs:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
