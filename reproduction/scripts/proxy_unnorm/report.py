import sys, glob
import numpy as np, pandas as pd
from scipy import stats
import os
# raw CSVs of proxy_ablation_floor1.py, the earlier run that the Gradient column must reproduce
OLD = os.path.join(os.environ.get("CTL_PROXY_DIR", "."), "proxy_ablation_floor1_{}_raw.csv")  # earlier run, outside this repository
def sel(df):
    out = {}
    for (b, p), g in df.groupby(["b", "proxy"]):
        t = g[g.split == "tune"].groupby("eta")["value"].agg(["mean", "count", lambda s: s.notna().all()])
        t = t[t.iloc[:, 2].astype(bool)]
        cls = g.dataset.iloc[0] in ("FMNIST", "CIFAR", "CelebA")
        eta = t["mean"].idxmax() if cls else t["mean"].idxmin()
        out[(b, p)] = g[(g.split == "eval") & (g.eta == eta)].set_index("seed")["value"].sort_index()
    return out
for ds in sys.argv[1:]:
    new = pd.read_csv(f"proxy_unnorm/proxy_ablation_floor1_{ds}_raw.csv")
    old = pd.read_csv(OLD.format(ds)); old = old[old.proxy == "Gradient"]
    sn, so = sel(new), sel(old)
    cls = ds in ("FMNIST", "CIFAR", "CelebA")
    for b in sorted(new.b.unique()):
        g, r, g0 = sn[(b, "Gradient")], sn[(b, "GradRaw")], so[(b, "Gradient")]
        if cls:
            gap = 100 * (g.mean() - r.mean()); unit = "pts"
        else:
            gap = 100 * (r.mean() - g.mean()) / g.mean(); unit = "%"
        p = stats.ttest_rel(g, r).pvalue
        print(f"{ds} b={b}: Grad {g.mean():.4f} (old run {g0.mean():.4f}) GradRaw {r.mean():.4f} "
              f"gap {gap:+.1f} {unit} (positive = normalized wins) p={p:.3g}")
