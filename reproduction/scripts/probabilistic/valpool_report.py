"""Main-table cells of the image datasets with the tuning seeds scored on the validation pool.

Reads results/final (+ final_eps, final_mtl, ...) through final_report.load, replaces the tuning
rows of FMNIST, CIFAR and CelebA by those of results/final_valpool and final_eps_valpool
(valpool_tune.py, valpool_reptile_eps.py), keeps every evaluation row, and compares each cell of
tab:simplified-opt and tab:permethod-mlp: selected configuration per method, mean accuracy,
baseline of the dagger test and daggers.

    python3.12 valpool_report.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import final_report as fr
import main_tables_full as M

HERE = Path(__file__).resolve().parent
IMG = ("FMNIST", "CIFAR", "CelebA")


def review_frames(name):
    """CSVs of results/<name>/, or of reproduction/results/review/<name>.zip when the folder is absent."""
    from zipfile import ZipFile
    folder = HERE / "results" / name
    if any(folder.glob("*.csv")):
        return [pd.read_csv(p) for p in sorted(folder.glob("*.csv"))]
    with ZipFile(HERE.parents[1] / "results" / "review" / f"{name}.zip") as z:
        return [pd.read_csv(z.open(n)) for n in sorted(z.namelist())]


def with_valpool(df):
    new = review_frames("final_valpool") + review_frames("final_eps_valpool")
    new = pd.concat(new, ignore_index=True)
    k = new["eta"].str.split("|", expand=True)
    new["rate"], new["k"], new["C"], new["lam"] = (k[i].astype(float) for i in range(4))
    new["metric"] = new["err"]
    drop = df.dataset.isin(IMG) & (df.split == "tune")
    return pd.concat([df[~drop], new[df.columns.intersection(new.columns)]], ignore_index=True)


def main():
    old = fr.load()
    new = with_valpool(old)
    rows = []
    for model in ("linear", "mlp"):
        for ds in IMG:
            for b in (1, 2, 4):
                go = old[(old.dataset == ds) & (old.model == model) & (old.b == b)]
                gn = new[(new.dataset == ds) & (new.model == model) & (new.b == b)]
                ro, rn = M.cell_rows(old, ds, model, b), M.cell_rows(new, ds, model, b)
                for m in M.METH:
                    co = fr.pick(go[go.method == m])[2]
                    cn = fr.pick(gn[gn.method == m])[2]
                    rows.append(dict(model=model, dataset=ds, b=b, method=m,
                                     cfg_old=co, cfg_new=cn, same=co == cn,
                                     acc_old=ro["mu"][m], acc_new=rn["mu"][m],
                                     dagger_old=ro["holm"].get(m, 1) < .05,
                                     dagger_new=rn["holm"].get(m, 1) < .05,
                                     baseline_old=ro["baseline"], baseline_new=rn["baseline"],
                                     best_old=ro["order"][0], best_new=rn["order"][0]))
    r = pd.DataFrame(rows)
    r["delta"] = r.acc_new - r.acc_old
    out = HERE.parents[1] / "results" / "review" / "valpool_report.csv"
    r.to_csv(out, index=False)
    print(f"configurations unchanged: {int(r.same.sum())}/{len(r)}")
    print(f"daggers unchanged: {int((r.dagger_old == r.dagger_new).sum())}/{len(r)}")
    cells = r.drop_duplicates(["model", "dataset", "b"])
    print(f"best method unchanged: {int((cells.best_old == cells.best_new).sum())}/{len(cells)}")
    print(f"baseline of the test unchanged: {int((cells.baseline_old == cells.baseline_new).sum())}/{len(cells)}")
    print(f"|delta accuracy| max {r.delta.abs().max():.2f} pts, mean {r.delta.abs().mean():.3f}")
    ch = r[~r.same | (r.dagger_old != r.dagger_new)]
    if len(ch):
        print(ch[["model", "dataset", "b", "method", "cfg_old", "cfg_new", "acc_old", "acc_new",
                  "dagger_old", "dagger_new"]].to_string(index=False))


if __name__ == "__main__":
    main()
