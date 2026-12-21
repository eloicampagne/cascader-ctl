"""Individual-shared (indiv_shared.py) against Individual and the cascades, main-table protocol.

For each (model, dataset, b): mean over the 20 evaluation seeds of Individual, Individual-shared
forward only (C = lam = 0) and with the backward pass ((rate, C, lam) tuned), and the best cascade
(construction chosen on tuning seeds); one-sided Wilcoxon tests at p < 0.01 as in final_report.

    python3.12 indiv_shared_report.py [--models mlp]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import final_report as fr

HERE = Path(__file__).resolve().parent
CL = {"FMNIST", "CIFAR", "CelebA"}


def review_frames(name):
    """CSVs of results/<name>/, or of reproduction/results/review/<name>.zip when the folder is absent."""
    from zipfile import ZipFile
    folder = HERE / "results" / name
    if any(folder.glob("*.csv")):
        return [pd.read_csv(p) for p in sorted(folder.glob("*.csv"))]
    with ZipFile(HERE.parents[1] / "results" / "review" / f"{name}.zip") as z:
        return [pd.read_csv(z.open(n)) for n in sorted(z.namelist())]

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="mlp,linear")
a = ap.parse_args()
old = fr.load()
new = pd.concat(review_frames("final_indshared"), ignore_index=True)
_k = new["eta"].str.split("|", expand=True)
new["rate"], new["k"], new["C"], new["lam"] = (_k[i].astype(float) for i in range(4))
new["metric"] = np.where(new["err"].notna(), new["err"], new["rmse"])
done = new.groupby(["dataset", "model"]).seed.nunique()
rows = []
for model in a.models.split(","):
    for ds in ("Syn", "WEAVE-UK", "Electricity", "Solar-AL", "FMNIST", "CIFAR", "CelebA"):
        if done.get((ds, model), 0) < 25:
            continue
        for b in (1, 2, 4):
            go = old[(old.dataset == ds) & (old.model == model) & (old.b == b)]
            gn = new[(new.dataset == ds) & (new.model == model) & (new.b == b)]
            ind = fr.pick(go[go.method == "Individual"])[1]
            ind0 = fr.pick(fr.arm(go[go.method == "Individual"], 0.0, 0.0))[1]
            sh0 = fr.pick(fr.arm(gn, 0.0, 0.0))[1]
            sh, cfg = fr.pick(gn)[1], fr.pick(gn)[2]
            _, casc, _, cm = fr.best_of(go, fr.CASC)
            f = (lambda e: 100 * (1 - e.mean())) if ds in CL else (lambda e: e.mean())
            rows.append(dict(model=model, dataset=ds, b=b, Ind_fwd=f(ind0), Ind=f(ind), Shared_fwd=f(sh0),
                             Shared=f(sh), shared_cfg=cfg, best_casc=cm, Casc=f(casc),
                             shared_vs_ind=fr.verdict(sh, ind), shared_bwd_vs_fwd=fr.verdict(sh, sh0),
                             casc_vs_shared=fr.verdict(casc, sh)))
r = pd.DataFrame(rows)
r.to_csv(HERE.parents[1] / "results" / "review" / "indiv_shared_report.csv", index=False)
pd.set_option("display.width", 250)
print(r.round(2).to_string(index=False))
for c in ("shared_vs_ind", "shared_bwd_vs_fwd", "casc_vs_shared"):
    print(c, r[c].value_counts().to_dict())
