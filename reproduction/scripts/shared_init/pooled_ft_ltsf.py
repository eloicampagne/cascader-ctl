"""pooled_ft.py on Electricity and Solar-AL (the two forecasting datasets that are
not in the package loaders). Tasks come from ../ltsf_tasks.py, are
normalized and wrapped as a package TaskCollection exactly as WEAVE-UK (gradient
distance, medoid root), and use the WEAVE-UK configuration and rate grid, as the
paper's Table tab:ltsf does. Tuning seeds score on the first 48 training rows.

    LTSF_DATA_DIR=<dir with electricity.csv, solar_AL.txt> python3.12 pooled_ft_ltsf.py --workers 8
"""
import argparse, os, sys
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import pooled_ft as P                                                    # noqa: E402
from cascader.config import get_config                                   # noqa: E402
from cascader.experiments import _common                                 # noqa: E402
from cascader.data.transforms import normalize_xy                        # noqa: E402
from cascader.distances import gradient_geometry                         # noqa: E402
from cascader.tasks import TaskCollection                                 # noqa: E402
from cascader.rooting import medoid_root                                 # noqa: E402
from ltsf_tasks import load_ltsf                                         # noqa: E402

NAMES = {"Electricity": "Electricity", "Solar-AL": "Solar"}
_C = {}


def ltsf_collection(ds, val):
    key = (ds, val)
    if key in _C:
        return _C[key]
    nodes, Xtr_r, ytr_r, Xte_r, yte_r = load_ltsf(NAMES[ds])
    if val:
        Xte_r = {v: Xtr_r[v][:P.VAL_ROWS] for v in nodes}
        yte_r = {v: ytr_r[v][:P.VAL_ROWS] for v in nodes}
        Xtr_r = {v: Xtr_r[v][P.VAL_ROWS:] for v in nodes}
        ytr_r = {v: ytr_r[v][P.VAL_ROWS:] for v in nodes}
    X_tr, y_tr, X_te, stats = {}, {}, {}, {}
    for v in nodes:
        X_tr[v], y_tr[v], st = normalize_xy(Xtr_r[v], ytr_r[v])
        stats[v] = st
        X_te[v] = (Xte_r[v] - st["X_mean"]) / st["X_std"]
    D, G = gradient_geometry(nodes, X_tr, y_tr)
    c = TaskCollection(nodes=nodes, X_train=X_tr, y_train=y_tr, X_test=X_te,
                       y_test={v: yte_r[v] for v in nodes}, D=D, proxies=G,
                       root=medoid_root(nodes, {v: Xtr_r[v] for v in nodes}),
                       task="regression", stats=stats, name=ds, meta={"val_size": P.VAL_ROWS if val else 0})
    _C[key] = c
    return c


def _load_split(ds, seed):
    c = ltsf_collection(ds, seed >= P.TUNE_OFFSET)
    c.__dict__.pop("_tree_cache", None)
    return c


# route the two datasets to the WEAVE-UK configuration and grid
_cfg, _etas = P.get_config, P.etas_for
P.load_split = _load_split
P.get_config = lambda ds: _cfg("WEAVE-UK")
P.etas_for = lambda ds, model: _etas("WEAVE-UK", model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="Electricity,Solar-AL")
    ap.add_argument("--models", default="linear,mlp")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = HERE / "results"
    seeds = list(range(P.TUNE_OFFSET, P.TUNE_OFFSET + 5)) + list(range(20))
    jobs = [(ds, m, s, str(out)) for ds in a.datasets.split(",") for m in a.models.split(",") for s in seeds]
    with Pool(a.workers) as pool:
        for path, secs in pool.imap_unordered(P.run_seed, jobs):
            print(f"{Path(path).name} {secs:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
