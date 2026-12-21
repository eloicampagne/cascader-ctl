"""Lower extension of Reptile's eps grid: eps=0.03, on the pairs where eps=0.1,
the smallest published value, was selected (Synth, FMNIST, CIFAR, CelebA, both
models). Same seeds, rate grid (published grid, plus 0.7-4 for the MLP as in
reptile_ext.py), snapshots c in {1, 5, 25, 100} and fine-tuning as pooled_ft.py.
Rows go to results_eps/ with the schema of results/.

    CASCADER_DATA_DIR=<data_links> python3.12 reptile_eps_ext.py --workers 12
"""
import argparse, time
from multiprocessing import Pool
import numpy as np, pandas as pd
import pooled_ft as P
import reptile_ext as R

EPS_NEW = (0.03,)
PAIRS = [(d, m) for d in ("Syn", "FMNIST", "CIFAR", "CelebA") for m in ("linear", "mlp")]
OUT = P.HERE / "results_eps"


def job(args):
    ds, model, seed = args
    path = OUT / f"{ds}_{model}_{seed}.csv"
    if path.exists():
        return path.name, 0.0
    t0 = time.perf_counter()
    cfg = P.get_config(ds); tasks = P.load_split(ds, seed)
    factory = P.model_factory(model, tasks.d); nrows = P.rows_of(tasks); N = sum(nrows.values())
    split = "tune" if seed >= P.TUNE_OFFSET else "eval"
    base = dict(dataset=ds, model=model, seed=seed, split=split, T=tasks.T, N=N)
    etas = sorted(set(P.etas_for(ds, model)) | (set(R.EXTRA) if model == "mlp" else set()))
    rows = []
    for eta in etas:
        for eps in EPS_NEW:
            snaps = P.reptile_snapshots(tasks, eta, eps, cfg, factory, seed, nrows)
            for c in P.CS:
                for b in P.B_PER_TASK:
                    if c in snaps:
                        init, meta = snaps[c]
                        try:
                            val = P.score(P.finetune_all(init, tasks, b, eta, cfg), tasks)
                        except RuntimeError:
                            val = np.nan
                    else:
                        meta, val = c * N, np.nan
                    rows.append(dict(base, eta=eta, b=b, method=f"Reptile-{c}-{eps}", family="reptile",
                                     g=np.nan, c=c, eps=eps, rows_grad=meta + b * N, value=val))
    pd.DataFrame(rows).to_csv(path, index=False)
    return path.name, time.perf_counter() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=12); a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    seeds = list(range(P.TUNE_OFFSET, P.TUNE_OFFSET + 5)) + list(range(20))
    with Pool(a.workers) as pool:
        for name, secs in pool.imap_unordered(job, [(d, m, s) for d, m in PAIRS for s in seeds]):
            print(f"{name} {secs:.0f}s", flush=True)
    print("done", flush=True)
