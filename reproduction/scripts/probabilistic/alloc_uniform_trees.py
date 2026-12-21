"""SLE against a uniform split at equal root share, for Chain-2opt, CTL-MST and CTL-Forest.

Same protocol as alloc_root10_trees_raw.csv (WEAVE-UK, Electricity), on the other
collections of the paper with the pipeline of final_table.py: the SLE arm is the package's
allocate() (root 1 + 10 % of the surplus, floor one), the uniform arm gives the root the same
number of steps and splits the rest evenly. Linear model, forward pass only, rate selected per
(tree, arm, b) on the tuning seeds 500..504, 20 evaluation seeds. The SLE arm must reproduce
the forward-pass values of results/final.

    python alloc_uniform_trees.py --workers 11
    python alloc_uniform_trees.py --report
"""
import argparse, copy, sys, time
from collections import defaultdict, deque
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src")); sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "shared_init"))

from cascader.experiments._common import TUNE_OFFSET              # noqa: E402
from cascader.methods import allocate, build_structure           # noqa: E402
from cascader.models import model_factory                        # noqa: E402
from common import evaluate, train_steps                         # noqa: E402
from final_table import family_of, load, rates                   # noqa: E402

torch.set_num_threads(1)
TREES = ("Chain-2opt", "CTL-MST", "CTL-Forest")
ARMS = ("SLE", "uniform")
BS = (2, 4)
DATASETS = ("Syn", "Solar-AL", "FMNIST", "CIFAR", "CelebA")
OUT = HERE / "results" / "alloc_uniform"


def uniform_same_root(nodes, root, a_sle, B):
    others = [v for v in nodes if v != root]
    base, extra = divmod(B - a_sle[root], len(others))
    a = {v: base + (1 if i < extra else 0) for i, v in enumerate(others)}
    a[root] = a_sle[root]
    return a


def cascade(tree, al, tasks, eta, family, factory, l2):
    X, y = tasks.X_train, tasks.y_train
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
    return models


def job(args):
    ds, seed = args
    path = OUT / f"{ds}_{seed}.csv"
    if path.exists():
        return path.name, 0.0
    t0 = time.perf_counter()
    tasks, cfg = load(ds, seed)
    family = family_of(tasks)
    metric = "err" if family == "logistic" else "rmse"
    l2 = float(cfg.reg)
    factory = model_factory("linear", tasks.d)
    nodes = list(tasks.nodes)
    split = "tune" if seed >= TUNE_OFFSET else "eval"
    trees = {m: build_structure(m, tasks, cfg, np.random.default_rng(10_000 + seed)) for m in TREES}
    allocs = {}
    for m, tr in trees.items():
        for b in BS:
            B = b * tasks.T
            s = allocate(m, tr, tasks, B, cfg)
            u = uniform_same_root(nodes, tr.root, s, B)
            assert sum(s.values()) == B == sum(u.values()) and min(u.values()) >= 1
            allocs[(m, b)] = {"SLE": s, "uniform": u}
    rows = []
    for eta in rates(ds, "linear"):
        for b in BS:
            for m in TREES:
                for arm in ARMS:
                    al = allocs[(m, b)][arm]
                    torch.manual_seed(seed)
                    try:
                        v = evaluate(family, cascade(trees[m], al, tasks, eta, family, factory, l2),
                                     tasks)[metric]
                        v = v if np.isfinite(v) else np.nan
                    except RuntimeError:
                        v = np.nan
                    rows.append(dict(dataset=ds, seed=seed, split=split, T=tasks.T, b=b, eta=eta,
                                     tree=m, arm=arm, root_steps=al[trees[m].root], value=v))
    pd.DataFrame(rows).to_csv(path, index=False)
    return path.name, time.perf_counter() - t0


def report():
    from scipy.stats import wilcoxon
    import final_report as fr
    from archives import read_grid
    extra = HERE.parents[1] / "results" / "ablations" / "alloc_root10_trees_raw.csv"
    df = pd.concat([*read_grid(OUT), pd.read_csv(extra)], ignore_index=True)
    ref = fr.load()
    for (ds, b), g in df.groupby(["dataset", "b"]):
        cl = ds in ("FMNIST", "CIFAR", "CelebA")
        unit = "pt acc" if cl else "% RMSE"
        sel = {}
        for t in TREES:
            for arm in ARMS:
                h = g[(g.tree == t) & (g.arm == arm)]
                tu = h[h.split == "tune"].groupby("eta")["value"]
                ok = tu.apply(lambda s: s.notna().all() and len(s) == 5)
                eta = tu.mean()[ok].idxmin()
                e = h[(h.split == "eval") & np.isclose(h.eta, eta)].set_index("seed")["value"].sort_index()
                sel[(t, arm)] = (eta, e)
        print(f"\n=== {ds} b={b} (eval seeds {len(sel[(TREES[0], 'SLE')][1])}) ===")
        r = ref[(ref.dataset == ds) & (ref.model == "linear") & (ref.b == b)]
        for t in TREES:
            _, e, _ = fr.pick(fr.arm(r[(r.method == t) & np.isclose(r.k, 0)], 0.0, 0.0))
            print(f"  control {t:<11} SLE {sel[(t, 'SLE')][1].mean():.4f}  results/final {e.mean():.4f}")

        def gap(x, y):   # x relative to y; RMSE in %, accuracy in points
            if cl:
                d = 100 * (y.mean() - x.mean())          # accuracy of x minus accuracy of y
                return d, int((x < y).sum())
            return 100 * (x.mean() / y.mean() - 1), int((x < y).sum())

        print(f"  Q1 SLE vs uniform ({unit}; RMSE: negative = SLE better, acc: positive = SLE better)")
        for t in TREES:
            s, u = sel[(t, "SLE")][1], sel[(t, "uniform")][1]
            d, k = gap(s, u)
            print(f"    {t:<11} {d:+.2f}  SLE better on {k}/{len(s)}  p={wilcoxon(s, u).pvalue:.3g}")
        print(f"  Q2 tree vs Chain-2opt ({unit}; RMSE: positive = Chain better, acc: negative = Chain better)")
        for arm in ARMS:
            c = sel[("Chain-2opt", arm)][1]
            for t in ("CTL-MST", "CTL-Forest"):
                x = sel[(t, arm)][1]
                d, k = gap(x, c)
                print(f"    {arm:<8} {t:<11} {d:+.2f}  {t} better on {k}/{len(x)}  p={wilcoxon(x, c).pvalue:.3g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report(); sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = list(range(TUNE_OFFSET, TUNE_OFFSET + 5)) + list(range(20))
    jobs = [(d, s) for d in a.datasets.split(",") for s in seeds]
    with Pool(a.workers) as pool:
        for name, secs in pool.imap_unordered(job, jobs):
            print(f"{name} {secs:.0f}s", flush=True)
    print("done", flush=True)
