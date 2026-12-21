"""Ecarts de CTL-MST, CTL-Forest et Chain a Chain-2opt sur la grille de la Figure 2.

Lit tworegime_final_raw.csv (Chain, CTL-MST, CTL-Forest) et tworegime_2opt_raw.csv
(Chain, Chain-2opt), verifie que Chain coincide, choisit le taux de chaque methode
sur les graines de reglage et teste les ecarts apparies (t de Student bilateral,
comme la table tab:tworegime, et Wilcoxon).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

HERE = Path(__file__).parent
old = pd.read_csv(HERE / "tworegime_final_raw.csv").drop(columns=["ncomp"], errors="ignore")
new = pd.read_csv(HERE / "tworegime_2opt_raw.csv")
key = ["scatter", "b", "rep", "eta", "split"]
chk = old[old.method == "Chain"].merge(new[new.method == "Chain"], on=key)
print("Chain: lignes communes", len(chk), "ecart max", (chk.value_x - chk.value_y).abs().max())
df = pd.concat([old, new[new.method == "Chain-2opt"]])

rows = []
for (s, b), g in df.groupby(["scatter", "b"]):
    ser = {}
    for m in ("Chain", "Chain-2opt", "CTL-MST", "CTL-Forest"):
        t = g[(g.split == "tune") & (g.method == m)].groupby("eta")["value"].mean().dropna()
        e = t.idxmin()
        ser[m] = g[(g.split == "eval") & (g.method == m) & (g.eta == e)].set_index("rep")["value"]
    p = pd.concat(ser, axis=1).dropna()
    for m in ("CTL-MST", "CTL-Forest", "Chain"):
        gap = (p[m] - p["Chain-2opt"]) / p["Chain-2opt"] * 100
        rows.append(dict(scatter=s, b=b, method=m, gap=gap.mean(),
                         se=gap.std(ddof=1) / np.sqrt(len(gap)),
                         p_t=ttest_rel(p[m], p["Chain-2opt"]).pvalue,
                         p_w=wilcoxon(p[m], p["Chain-2opt"]).pvalue, n=len(gap)))
o = pd.DataFrame(rows)
o.to_csv(HERE / "tworegime_2opt_compare.csv", index=False)
for m in ("CTL-MST", "CTL-Forest", "Chain"):
    sub = o[o.method == m].copy()
    sub["cell"] = sub.apply(lambda r: f"{r.gap:+.1f}{'*' if r.p_t < 0.05 else ''}", axis=1)
    print(f"\n=== ({m} - Chain-2opt)/Chain-2opt en %, * = p<0.05 t apparie bilateral ===")
    print(sub.pivot(index="scatter", columns="b", values="cell").to_string())
