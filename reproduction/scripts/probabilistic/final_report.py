"""Analysis of results/final: forward-only vs backward pass, ladder table, tests against Reptile.

Every knob (rate, Reptile eps, C, lambda, construction) is chosen on the five tuning seeds;
the 20 evaluation seeds are only read for the reported mean and the paired tests.
"""
import argparse
from archives import read_grid
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
FINAL = HERE / "results" / "final"
CASC = ("Chain", "Chain-2opt", "CTL-MST", "CTL-Forest")
ALPHA = 0.01


EPS_DIR = HERE / "results" / "final_eps"   # Reptile at eps in {0.01, 0.03} (reptile_eps.py)



def load(folder=FINAL):
    if folder == FINAL:
        frames = read_grid(FINAL) + read_grid(EPS_DIR)
    else:
        frames = [pd.read_csv(p) for p in sorted(folder.glob("*.csv"))]
    df = pd.concat(frames, ignore_index=True)
    k = df["eta"].str.split("|", expand=True)
    df["rate"], df["k"], df["C"], df["lam"] = k[0].astype(float), k[1].astype(float), k[2].astype(float), k[3].astype(float)
    df["metric"] = np.where(df["err"].notna(), df["err"], df["rmse"]) if "err" in df else df["rmse"]
    return df


def arm(sub, C=None, lam=None):
    """Restrict the rows of one method to an arm: None = tuned, a value = fixed."""
    if C is not None:
        sub = sub[np.isclose(sub["C"], C)]
    if lam is not None:
        sub = sub[np.isclose(sub["lam"], lam)]
    return sub


def pick(sub):
    """Config chosen on tune seeds; a config that fails on any tune seed is excluded.
    Returns (tune score, eval vector indexed by seed, config tuple)."""
    keys = ["rate", "k", "C", "lam"]
    tune = sub[sub.split == "tune"]
    g = tune.groupby(keys)["metric"]
    ok = g.apply(lambda s: s.notna().all() and len(s) == 5)
    m = g.mean()[ok]
    if m.empty:
        return np.inf, None, None
    cfg = m.idxmin()
    ev = sub[(sub.split == "eval")]
    for kk, v in zip(keys, cfg):
        ev = ev[np.isclose(ev[kk], v)]
    return float(m.min()), ev.set_index("seed")["metric"].sort_index(), cfg


def best_of(df, methods, C=None, lam=None):
    """Construction chosen on tune among `methods`."""
    best = (np.inf, None, None, None)
    for meth in methods:
        t, e, c = pick(arm(df[df.method == meth], C, lam))
        if t < best[0]:
            best = (t, e, c, meth)
    return best


def summ(e):
    if e is None:
        return np.nan, 0
    return float(e.mean()), int(e.isna().sum())


def test_less(a, b):
    """One-sided Wilcoxon a < b on paired eval seeds; a failed seed counts as +inf."""
    s = a.index.intersection(b.index)
    x, y = a[s].fillna(np.inf).values, b[s].fillna(np.inf).values
    d = x - y
    d = np.where(np.isinf(d), np.sign(d) * 1e12, d)
    d = np.nan_to_num(d)
    if np.all(d == 0):
        return 1.0
    return wilcoxon(d, alternative="less").pvalue


def verdict(a, b):
    if test_less(a, b) < ALPHA:
        return "win"
    if test_less(b, a) < ALPHA:
        return "loss"
    return "tie"


def cell(df):
    out = {}
    rep_fwd = best_of(df, ["Reptile"], 0.0, 0.0)
    rep_post = best_of(df, ["Reptile"])
    out["Individual"] = best_of(df, ["Individual"], 0.0, 0.0)
    out["Individual+post"] = best_of(df, ["Individual"])
    out["Star"] = best_of(df, ["Star"], 0.0, 0.0)
    out["Star+post"] = best_of(df, ["Star"])
    out["Chain"] = best_of(df, ["Chain"], 0.0, 0.0)
    out["Chain-2opt"] = best_of(df, ["Chain-2opt"], 0.0, 0.0)
    out["Chain-2opt+smooth"] = best_of(df, ["Chain-2opt"], None, 0.0)
    out["Chain-2opt+full"] = best_of(df, ["Chain-2opt"])
    out["Casc fwd"] = best_of(df, CASC, 0.0, 0.0)
    out["Casc smooth"] = best_of(df, CASC, None, 0.0)
    out["Casc full"] = best_of(df, CASC)
    for lam in (0.1, 0.25):
        out[f"Casc C.5 l{lam}"] = best_of(df, CASC, 0.5, lam)
    out["Casc C.5 l0"] = best_of(df, CASC, 0.5, 0.0)
    out["Reptile"] = rep_fwd
    out["Reptile+post"] = rep_post
    return out, rep_post


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default="final_summary.csv")
    ap.add_argument("--dir", default="final", help="folder under results/")
    a = ap.parse_args()
    df = load(HERE / "results" / a.dir)
    rows = []
    for (ds, model, b), g in df.groupby(["dataset", "model", "b"]):
        n_eval = g[g.split == "eval"].seed.nunique()
        n_tune = g[g.split == "tune"].seed.nunique()
        if n_tune < 5 or n_eval < 2:
            continue
        out, rep = cell(g)
        row = dict(dataset=ds, model=model, b=b, n_eval=n_eval)
        for name, (t, e, c, meth) in out.items():
            row[name], row[name + "#fail"] = summ(e)
            if name.startswith("Casc"):
                row[name + "@"] = f"{meth}:{c}"
        for name in ("Casc fwd", "Casc smooth", "Casc full", "Casc C.5 l0.1", "Casc C.5 l0.25", "Individual+post"):
            row[name + " vs Rep"] = verdict(out[name][1], rep[1]) if out[name][1] is not None else "na"
        row["full vs fwd"] = verdict(out["Casc full"][1], out["Casc fwd"][1])
        row["full vs Ind+post"] = verdict(out["Casc full"][1], out["Individual+post"][1])
        row["C.5l.1 vs full"] = verdict(out["Casc C.5 l0.1"][1], out["Casc full"][1])
        rows.append(row)
    R = pd.DataFrame(rows)
    (HERE / "results").mkdir(exist_ok=True)
    R.to_csv(HERE / "results" / a.save, index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    ladder = ["Individual", "Star", "Chain", "Chain-2opt", "Chain-2opt+smooth", "Chain-2opt+full",
              "Casc full", "Individual+post", "Reptile", "Reptile+post"]
    print(R[["dataset", "model", "b", "n_eval"] + ladder].round(4).to_string(index=False))
    print()
    tests = [c for c in R.columns if " vs " in c]
    print(R[["dataset", "model", "b"] + tests].to_string(index=False))
    for c in tests:
        v = R[c].value_counts()
        print(f"{c:28s} win {v.get('win', 0):3d}  tie {v.get('tie', 0):3d}  loss {v.get('loss', 0):3d}")


if __name__ == "__main__":
    main()
