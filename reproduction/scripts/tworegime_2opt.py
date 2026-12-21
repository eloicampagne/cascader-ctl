"""Grille dispersion x budget de la Figure 2, avec Chain-2opt.

Meme protocole que tworegime_final.py (generateur de Synth, floor1, SLE, racine
medoide, taux choisi par methode sur 5 graines de reglage parmi ETAS, 20 graines
d'evaluation, forward pass seule). Ajoute Chain-2opt et garde Chain comme
reference, pour verifier que les valeurs de tworegime_final_raw.csv se
reproduisent graine par graine.

    CTL_ALLOC=floor1 python3.12 tworegime_2opt.py --eval-reps 20 --tune-reps 5
"""

import argparse
import itertools
import time

import numpy as np
import pandas as pd
import torch

import tworegime_final as tf
from table1_nonconvex import (CONFIG, cascade_train, eval_all, make_model,
                              sle_alloc, tree_chain, tree_chain_2opt)
from tworegime_configs import SCATTERS, T, set_alloc_mode, tasks

METHODS = ("Chain", "Chain-2opt")
BUILD = {"Chain": tree_chain, "Chain-2opt": tree_chain_2opt}


def sweep(scatter, reps, split, etas, rows):
    cfg = CONFIG["Syn-10"]
    for rep in reps:
        t0 = time.perf_counter()
        n, Xtr, ytr, Xte, yte, st, Dm, roots = tasks(scatter, rep)
        d = Xtr[n[0]].shape[1]
        trees = {m: BUILD[m](n, Dm, roots["medoid"]) for m in METHODS}
        for b, eta in itertools.product(tf.B_PER_TASK, etas):
            B = int(round(b * T))
            for m in METHODS:
                root, dir_edges, _ = trees[m]
                alloc = sle_alloc(n, root, dir_edges, Dm, B)
                torch.manual_seed(rep)
                try:
                    models = cascade_train(dir_edges, root, Xtr, ytr, alloc, eta,
                                           cfg["task"], cfg["reg"],
                                           lambda: make_model("linear", d))
                    v = eval_all(models, Xte, yte, "regression", st)
                    if not np.isfinite(v):
                        v = np.nan
                except RuntimeError:
                    v = np.nan
                rows.append(dict(scatter=scatter, b=b, B=B, rep=rep, eta=eta,
                                 method=m, split=split, value=v))
        print(f"  s={scatter} {split} rep={rep} en {time.perf_counter()-t0:.0f}s",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-reps", type=int, default=20)
    ap.add_argument("--tune-reps", type=int, default=5)
    ap.add_argument("--scatters", default=",".join(str(s) for s in SCATTERS))
    ap.add_argument("--stem", default="tworegime_2opt")
    a = ap.parse_args()
    set_alloc_mode("floor1")
    tf.METHODS = METHODS  # report() itere sur tf.METHODS
    rows = []
    for scatter in [float(s) for s in a.scatters.split(",")]:
        if a.tune_reps:
            sweep(scatter, range(tf.TUNE_OFFSET, tf.TUNE_OFFSET + a.tune_reps),
                  "tune", tf.ETAS, rows)
        sweep(scatter, range(a.eval_reps), "eval", tf.ETAS, rows)
        pd.DataFrame(rows).to_csv(tf.HERE / f"{a.stem}_raw.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(tf.HERE / f"{a.stem}_raw.csv", index=False)
    if a.tune_reps:
        tf.report(df, tf.HERE / f"{a.stem}_summary.csv")
    print("done", flush=True)


if __name__ == "__main__":
    main()
