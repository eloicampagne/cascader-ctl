"""Upward rate extension for Reptile (0.7, 1, 2, 4) on the MLP pairs where it
selected 0.5, the end of the published grid, as done for every baseline of the
main tables (eta_ext). Same seeds, snapshots and fine-tuning as pooled_ft.py;
rows are written to results_ext/ with the schema of results/.

    CASCADER_DATA_DIR=<data_links> python3.12 reptile_ext.py --workers 4
"""
import argparse, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
import pooled_ft as P

EXTRA = (0.7, 1.0, 2.0, 4.0)
PAIRS = [("Syn", "mlp"), ("FMNIST", "mlp"), ("CIFAR", "mlp"), ("CelebA", "mlp")]
OUT = P.HERE / "results_ext"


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
    rows = []
    for eta in EXTRA:
        for eps in P.EPS:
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
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    seeds = list(range(P.TUNE_OFFSET, P.TUNE_OFFSET + 5)) + list(range(20))
    with Pool(a.workers) as pool:
        for name, secs in pool.imap_unordered(job, [(d, m, s) for d, m in PAIRS for s in seeds]):
            print(f"{name} {secs:.0f}s", flush=True)
    print("done", flush=True)
