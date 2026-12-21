"""Tables of Appendix F.2 and the Reptile column of the main tables, from the rows
written by pooled_ft.py (results/), reptile_ext.py (results_ext/) and
reptile_eps_ext.py (results_eps/).

Selection protocol, for every (dataset, model, b): a method family and its learning
rate are selected jointly on the tuning seeds (split == "tune"), and scores are
reported on the 20 evaluation seeds.
  - Reptile at equal cost: Reptile-1-* (c = 1), epsilon and rate selected together.
  - Cost to match: for each meta budget (g for the pooled model, c for Reptile, in
    increasing order), select epsilon and rate on the tuning seeds; report the first
    cost, as a multiple of the cost of Chain-2opt, whose evaluation mean reaches the
    mean of Chain-2opt.
RMSE is lower-is-better (Syn, WEAVE-UK, Electricity), accuracy higher-is-better.

    python3.12 shared_init_report.py
"""
from zipfile import ZipFile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
HI = {"FMNIST", "CIFAR", "CelebA"}


def load():
    folders = ("results", "results_ext", "results_eps")
    files = sorted(f for d in folders for f in (HERE / d).glob("*.csv"))
    if files:
        frames = [pd.read_csv(f) for f in files]
    else:
        archive = HERE.parents[1] / "results" / "baselines" / "shared_init.zip"
        with ZipFile(archive) as z:
            frames = [pd.read_csv(z.open(name)) for name in sorted(z.namelist())]
    df = pd.concat(frames, ignore_index=True)
    complete = df[df.split == "eval"].groupby(["dataset", "model"]).seed.nunique()
    keep = complete[complete == 20].index
    return df[df.set_index(["dataset", "model"]).index.isin(keep)]


def select(tu, ev, methods, hi):
    t = tu[tu.method.isin(methods)].groupby(["method", "eta"]).value.mean().dropna()
    m, eta = t.idxmax() if hi else t.idxmin()
    return ev[(ev.method == m) & (ev.eta == eta)].sort_values("seed")


def main():
    df = load()
    rows = []
    for (ds, mo, b), g in df.groupby(["dataset", "model", "b"]):
        hi = ds in HI
        tu, ev = g[g.split == "tune"], g[g.split == "eval"]
        c = select(tu, ev, ["Chain-2opt"], hi)
        cv, cr = c.value.mean(), c.rows_grad.mean()
        better = (lambda v: v >= cv) if hi else (lambda v: v <= cv)
        r1 = select(tu, ev, [m for m in g.method.unique() if m.startswith("Reptile-1-")], hi)
        gap = 100 * (r1.value.mean() - cv) / cv * (-1 if hi else 1)

        def to_match(prefix, key):
            fam = g[g.method.str.startswith(prefix)]
            for k in sorted(fam[key].dropna().unique()):
                e = select(tu, ev, fam[fam[key] == k].method.unique(), hi)
                if better(e.value.mean()):
                    return round(e.rows_grad.mean() / cr, 1)
            return None

        sc = 100 if hi else 1
        rows.append(dict(dataset=ds, model=mo, b=b,
                         reptile_mean=sc * r1.value.mean(),
                         reptile_se=sc * r1.value.std(ddof=1) / np.sqrt(len(r1)),
                         gap_pct=round(gap, 2), wilcoxon_p=wilcoxon(r1.value.values, c.value.values).pvalue,
                         pooled_to_match=to_match("Pooled-", "g"), reptile_to_match=to_match("Reptile-", "c")))
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "shared_init_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
