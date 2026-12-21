"""Closed-form linear references against the cascade with its backward pass (linear arm).

Closed forms: Synth from results/baselines/closed.csv (per seed, penalty selected on the
tuning seeds 500-504, evaluated on seeds 0-19); the real datasets from
results/baselines/closed_form_refs_summary.csv (deterministic, penalty selected on
the validation slice). Per-task OLS and ridge on the real datasets are those of tab:closedform.

Cascades from results/final: forward pass (construction and rate chosen on tune, C = lambda = 0)
and full (construction, rate, C and lambda chosen on tune), as in final_report.
On Synth the comparison to the best closed form is a paired one-sided Wilcoxon test at 1%; on the
real datasets the closed form is a constant and the cascade's 20 seeds give mean and SE.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import final_report as fr

HERE = Path(__file__).resolve().parent
BASELINES = HERE.parents[1] / "results" / "baselines"
SYN_CLOSED = BASELINES / "closed.csv"
REAL_CLOSED = BASELINES / "closed_form_refs_summary.csv"

# Per-task OLS and ridge on the real datasets, as printed in tab:closedform.
REAL_PERTASK = {"WEAVE-UK": (1158.2, 1151.1), "Electricity": (167.3, 167.8), "Solar-AL": (2.03, 2.04)}


def syn_closed():
    df = pd.read_csv(SYN_CLOSED)
    out = {}
    for m, g in df.groupby("method"):
        if g.h.notna().any():
            t = g[g.split == "tune"].groupby("h")["value"].mean()
            g = g[np.isclose(g.h, t.idxmin())]
        out[m] = g[g.split == "eval"].set_index("seed")["value"].sort_index()
    return out


def main():
    df = fr.load()
    real = pd.read_csv(REAL_CLOSED)
    rows = []
    for key in ("Syn", "WEAVE-UK", "Electricity", "Solar-AL"):
        if key == "Syn":
            c = syn_closed()
            closed = {"OLS": c["OLS"], "Ridge": c["Ridge"], "Pooled": c["PooledRidge"], "MTL": c["MTL-EP"]}
            means = {k: float(v.mean()) for k, v in closed.items()}
        else:
            r = real[(real.dataset == key) & (real.b == 0)].set_index("method")["value"]
            ols, ridge = REAL_PERTASK[key]
            means = {"OLS": ols, "Ridge": ridge, "Pooled": float(r["PooledRidge"]), "MTL": float(r["MTL-EP"])}
            closed = None
        best_cf = min(means, key=means.get)
        for b in (1, 2, 4):
            g = df[(df.dataset == key) & (df.model == "linear") & (df.b == b)]
            out, _ = fr.cell(g)
            for arm in ("Casc fwd", "Casc full"):
                e = out[arm][1].dropna()
                m, se = float(e.mean()), float(e.std(ddof=1) / np.sqrt(len(e)))
                gap = 100 * (m / means[best_cf] - 1)
                if closed is not None:
                    v = fr.verdict(e, closed[best_cf])
                else:
                    v = "win" if m + 2.58 * se < means[best_cf] else ("loss" if m - 2.58 * se > means[best_cf] else "tie")
                rows.append(dict(dataset=key, b=b, arm=arm, mean=m, se=se, construction=out[arm][3],
                                 best_closed=best_cf, best_closed_value=means[best_cf], gap_pct=gap, verdict=v))
        print(key, {k: round(v, 4) for k, v in means.items()})
    R = pd.DataFrame(rows)
    (HERE / "results").mkdir(exist_ok=True)
    R.to_csv(HERE / "results" / "closedform_compare.csv", index=False)
    pd.set_option("display.width", 200)
    print(R.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
