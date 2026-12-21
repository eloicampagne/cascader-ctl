"""CTL-MST on Synth with the gradient proxy against oracle and Fisher-based distances.

Replaces the run of 28 May 2026 (fixed rate, B = 5T, allocation before floor-one, OLS called
"oracle"). Protocol of the distance ablation: CTL-MST, medoid root, floor-one SLE weights read from
the same matrix as the tree, linear model, forward pass, b in {1, 2, 4}, each distance selecting its
rate on tuning seeds 500..504 and scored on 20 evaluation seeds.

Distances, all on the standardized training data the models see:
  Gradient       the package's proxy (reproduces CTL-MST of results/final)
  Oracle         || theta~_u - theta~_v ||, theta~_v = theta_v * X_std / y_std, the population
                 optimum of task v in the standardized coordinates (theta_v from the generator)
  OLS            distance between per-task least-squares solutions
  Task2Vec       normalized diagonal Fisher embedding mean(x^2) of each task
  Task2Vec+Grad  its concatenation with the normalized gradient

    python oracle_distance.py --workers 11
    python oracle_distance.py --report
"""
import argparse, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src")); sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "shared_init"))

from cascader.data.synthetic import generate_subspace_tasks      # noqa: E402
from cascader.experiments._common import TUNE_OFFSET              # noqa: E402
from cascader.methods import allocate, build_structure           # noqa: E402
from cascader.models import model_factory                        # noqa: E402
from common import evaluate                                       # noqa: E402
from final_table import load, rates                              # noqa: E402
from alloc_uniform_trees import cascade                          # noqa: E402

torch.set_num_threads(1)
DISTS = ("Gradient", "Oracle", "OLS", "Task2Vec+Grad", "Task2Vec")
BS = (1, 2, 4)
OUT = HERE / "results" / "oracle_distance"


def pairwise(E):
    return np.linalg.norm(E[:, None, :] - E[None, :, :], axis=-1)


def unit(x):
    return x / (np.linalg.norm(x) + 1e-8)


def matrices(tasks, seed):
    nodes = list(tasks.nodes)
    # same generator call and rng as cascader.data.synthetic.subspace_collection
    thetas, _, (Xt, _), _, _ = generate_subspace_tasks(
        T=200, D=40, r=3, n_train=64, n_test=128, n_clusters=5, tau_within=3.0,
        tau_between=10.0, sigma=5.0, rng=np.random.default_rng(seed))
    st = tasks.stats
    for v in nodes:   # check that the regenerated draw is the collection's
        assert np.allclose((Xt[v] - st[v]["X_mean"]) / st[v]["X_std"], tasks.X_train[v])
    X, y = tasks.X_train, tasks.y_train
    orac = np.stack([thetas[v] * st[v]["X_std"].ravel() / st[v]["y_std"] for v in nodes])
    ols = np.stack([np.linalg.lstsq(X[v], np.ravel(y[v]), rcond=None)[0] for v in nodes])
    fis = np.stack([unit(np.mean(np.asarray(X[v]) ** 2, axis=0)) for v in nodes])
    grd = np.stack([unit(np.asarray(X[v]).T @ np.ravel(y[v])) for v in nodes])
    return {"Gradient": tasks.D, "Oracle": pairwise(orac), "OLS": pairwise(ols),
            "Task2Vec+Grad": pairwise(np.hstack([fis, grd])), "Task2Vec": pairwise(fis)}


def job(seed):
    path = OUT / f"Syn_{seed}.csv"
    if path.exists():
        return path.name, 0.0
    t0 = time.perf_counter()
    tasks, cfg = load("Syn", seed)
    Ds = matrices(tasks, seed)
    l2 = float(cfg.reg)
    factory = model_factory("linear", tasks.d)
    split = "tune" if seed >= TUNE_OFFSET else "eval"
    rows = []
    for name, D in Ds.items():
        tasks.D = D
        tree = build_structure("CTL-MST", tasks, cfg, np.random.default_rng(10_000 + seed))
        for b in BS:
            B = b * tasks.T
            al = allocate("CTL-MST", tree, tasks, B, cfg)
            for eta in rates("Syn", "linear"):
                torch.manual_seed(seed)
                try:
                    v = evaluate("mse", cascade(tree, al, tasks, eta, "mse", factory, l2), tasks)["rmse"]
                    v = v if np.isfinite(v) else np.nan
                except RuntimeError:
                    v = np.nan
                rows.append(dict(seed=seed, split=split, b=b, eta=eta, dist=name, value=v))
    pd.DataFrame(rows).to_csv(path, index=False)
    return path.name, time.perf_counter() - t0


def report():
    from scipy.stats import wilcoxon
    import final_report as fr
    from archives import read_grid
    df = pd.concat(read_grid(OUT), ignore_index=True)
    ref = fr.load()
    for b, g in df.groupby("b"):
        sel = {}
        for d in DISTS:
            h = g[g.dist == d]
            tu = h[h.split == "tune"].groupby("eta")["value"]
            ok = tu.apply(lambda s: s.notna().all() and len(s) == 5)
            eta = tu.mean()[ok].idxmin()
            sel[d] = (eta, h[(h.split == "eval") & np.isclose(h.eta, eta)].set_index("seed")["value"].sort_index())
        r = ref[(ref.dataset == "Syn") & (ref.model == "linear") & (ref.b == b)]
        _, e, _ = fr.pick(fr.arm(r[(r.method == "CTL-MST") & np.isclose(r.k, 0)], 0.0, 0.0))
        gr = sel["Gradient"][1]
        print(f"\n=== Synth b={b}: control Gradient {gr.mean():.4f} vs results/final {e.mean():.4f} ===")
        for d in DISTS:
            eta, x = sel[d]
            se = x.std(ddof=1) / np.sqrt(len(x))
            gap = 100 * (x.mean() / gr.mean() - 1)
            if not x.index.equals(gr.index) or len(x) != 20:
                raise ValueError(f"Unpaired evaluation seeds for {d} at b={b}")
            if d == "Gradient":
                test = "reference"
            elif np.array_equal(x, gr):
                test = "all pairs tied"
            else:
                test = f"p={wilcoxon(x, gr).pvalue:.3g}"
            print(f"  {d:<14} {x.mean():8.3f} +- {se:.3f}  (eta {eta})  gap {gap:+.2f}%  "
                  f"better than Gradient on {(x < gr).sum()}/{len(x)}  {test}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report(); sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = list(range(TUNE_OFFSET, TUNE_OFFSET + 5)) + list(range(20))
    with Pool(a.workers) as pool:
        for name, secs in pool.imap_unordered(job, seeds):
            print(f"{name} {secs:.0f}s", flush=True)
    print("done", flush=True)
