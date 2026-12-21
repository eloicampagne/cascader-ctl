"""Main tables of the paper with the backward pass (tab:simplified-opt, tab:permethod-mlp, tab:ltsf)
and the before/after comparison for the appendix (tab:fwd-bwd), from results/final.

Every method selects its rate, and C and lambda of the backward pass, on the five tuning seeds
(final_report.pick; C = lambda = 0 is in the grid). Individual and Reptile, which have no tree, are
smoothed along the Chain-2opt tree (final_table.py). Means and standard errors over the 20 evaluation
seeds. Conventions of the current tables: top three shaded, bold and underline for the first two,
dagger for a cascade better than the baseline selected on tuning seeds (one-sided paired t-test,
Holm across the four cascades within each row, p < 0.05), last row counts the cells whose +-1 SE
interval overlaps the best entry's.

Also prints the statistics quoted in the text of Section 5.

    python3.12 main_tables_full.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import final_report as fr

HERE = Path(__file__).resolve().parent
DRAFT = HERE / "results" / "tables"
CLASSIF = {"FMNIST", "CIFAR", "CelebA"}
NAME = {"Syn": "Synth", "WEAVE-UK": "WEAVE-UK", "FMNIST": "FMNIST", "CIFAR": "CIFAR",
        "CelebA": "CelebA", "Electricity": "Electricity", "Solar-AL": "Solar-AL"}
DEC = {"Syn": 2, "WEAVE-UK": 1, "FMNIST": 1, "CIFAR": 1, "CelebA": 1, "Electricity": 1, "Solar-AL": 2}
T = {"Electricity": 320, "Solar-AL": 137}
BASELINES = ("Individual", "Star", "Reptile")
METH = BASELINES + fr.CASC


def vec(e, cl):
    """Evaluation vector indexed by seed, in the reported unit (accuracy in % for classification)."""
    e = e.sort_index()
    return 100 * (1 - e) if cl else e


def arms(g, fwd=False):
    """Per-method evaluation vectors: all knobs tuned (fwd=False) or C = lambda = 0 (fwd=True)."""
    C, lam = (0.0, 0.0) if fwd else (None, None)
    return {m: fr.best_of(g, [m], C, lam)[1] for m in METH}


def cell_rows(df, key, model, b, fwd=False):
    g = df[(df.dataset == key) & (df.model == model) & (df.b == b)]
    cl = key in CLASSIF
    v = {m: vec(e, cl) for m, e in arms(g, fwd).items()}
    mu = {m: float(v[m].mean()) for m in METH}
    se = {m: float(v[m].std(ddof=1) / np.sqrt(v[m].notna().sum())) for m in METH}
    sign = -1 if cl else 1                           # lower is better after the sign
    C, lam = (0.0, 0.0) if fwd else (None, None)
    baseline = fr.best_of(g, BASELINES, C, lam)[3]
    reference = v[baseline]
    alt = "greater" if cl else "less"
    pv = {}
    for m in fr.CASC:
        paired = pd.concat([v[m], reference], axis=1, join="inner").dropna()
        p = stats.ttest_rel(paired.iloc[:, 0], paired.iloc[:, 1], alternative=alt).pvalue
        pv[m] = p if np.isfinite(p) else 1.0
    holm, mx = {}, 0.0
    for i, (m, p) in enumerate(sorted(pv.items(), key=lambda kv: kv[1])):
        mx = max(mx, min(1.0, p * (len(pv) - i)))
        holm[m] = mx
    order = sorted(METH, key=lambda m: sign * mu[m])
    best = order[0]
    overlap = {m: (mu[m] + se[m] >= mu[best] - se[best]) if cl else (mu[m] - se[m] <= mu[best] + se[best])
               for m in METH}
    return dict(v=v, mu=mu, se=se, baseline=baseline, holm=holm, order=order, overlap=overlap)


def fmt_row(r, d):
    rank = {m: i + 1 for i, m in enumerate(r["order"])}
    out = []
    for m in METH:
        s = f"{r['mu'][m]:.{d}f} \\pm {r['se'][m]:.{d}f}" + ("^\\dagger" if r["holm"].get(m, 1) < .05 else "")
        out.append({1: f"\\cellcolor{{rankA}}$\\mathbf{{{s}}}$", 2: f"\\cellcolor{{rankB}}$\\underline{{{s}}}$",
                    3: f"\\cellcolor{{rankC}}${s}$"}.get(rank[m], f"${s}$"))
    return out


def overlap_row(cnt):
    vals = [cnt[m] for m in METH]
    lv = sorted(set(vals), reverse=True)
    out = []
    for x in vals:
        s = f"{x}"
        if x == lv[0]:
            out.append(f"\\cellcolor{{rankA}}$\\mathbf{{{s}}}$")
        elif len(lv) > 1 and x == lv[1]:
            out.append(f"\\cellcolor{{rankB}}$\\underline{{{s}}}$")
        elif len(lv) > 2 and x == lv[2]:
            out.append(f"\\cellcolor{{rankC}}${s}$")
        else:
            out.append(f"${s}$")
    return out


def main_table(df, model, label, caption):
    sections = [("Synthetic regression (RMSE)", ["Syn"]),
                ("WEAVE-UK electricity forecasting (RMSE, Wh)", ["WEAVE-UK"]),
                ("Image classification (accuracy, \\%)", ["FMNIST", "CIFAR", "CelebA"])]
    lines, cnt, res = [], {m: 0 for m in METH}, {}
    for title, keys in sections:
        lines += ["\\midrule", f"\\multicolumn{{9}}{{c}}{{\\textbf{{{title}}}}} \\\\", "\\midrule"]
        for key in keys:
            for b in (1, 2, 4):
                r = cell_rows(df, key, model, b)
                res[(key, b)] = r
                for m in METH:
                    cnt[m] += int(r["overlap"][m])
                lines.append(f"{NAME[key]} & ${b}$ & " + " & ".join(fmt_row(r, DEC[key])) + " \\\\")
    lines += ["\\midrule", "\\multicolumn{2}{c|}{SE overlap} & " + " & ".join(overlap_row(cnt)) + " \\\\"]
    tex = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           "\\renewcommand{\\arraystretch}{0.88}", "\\small", "\\setlength{\\tabcolsep}{2.35pt}",
           "\\begin{tabular}{cc|ccc|cccc}", "\\toprule",
           "\\multicolumn{2}{c|}{\\textbf{Params}}", "& \\multicolumn{3}{c|}{\\textbf{Baselines}}",
           "& \\multicolumn{4}{c}{\\textbf{CTL}} \\\\", "Dataset & $b$", "& Indiv & Star & Reptile",
           "& Chain & Chain-2opt & MST & Forest \\\\", *lines, "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(tex), res


def ltsf_table(df, caption):
    lines, res = [], {}
    for model, title in (("linear", "Linear local model"), ("mlp", "MLP local model ($32$ hidden units)")):
        lines += ["\\midrule", f"\\multicolumn{{10}}{{c}}{{\\textbf{{{title}}}}} \\\\", "\\midrule"]
        for key in ("Electricity", "Solar-AL"):
            for b in (1, 2, 4):
                r = cell_rows(df, key, model, b)
                res[(key, model, b)] = r
                lines.append(f"{key} & ${T[key]}$ & ${b}$ & " + " & ".join(fmt_row(r, DEC[key])) + " \\\\")
    tex = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", "\\label{tab:ltsf}", "\\small",
           "\\setlength{\\tabcolsep}{2.4pt}", "\\begin{tabular}{ccc|ccc|cccc}", "\\toprule",
           "\\multicolumn{3}{c|}{\\textbf{Params}} & \\multicolumn{3}{c|}{\\textbf{Baselines}} & "
           "\\multicolumn{4}{c}{\\textbf{CTL}} \\\\",
           "Dataset & $T$ & $b$ & Indiv & Star & Reptile & Chain & Chain-2opt & MST & Forest \\\\",
           *lines, "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(tex), res


def fwd_bwd_table(df):
    """Change of the best cascade (construction selected on tune) from forward pass to full method."""
    order = ["Syn", "WEAVE-UK", "Electricity", "Solar-AL", "FMNIST", "CIFAR", "CelebA"]
    lines, tally = [], {"win": 0, "tie": 0, "loss": 0}
    for key in order:
        cl = key in CLASSIF
        if key in ("Syn", "FMNIST"):
            sec = ("Image classification (change of the accuracy, points)" if cl
                   else "Regression (relative change of the RMSE, \\%)")
            lines += ["\\midrule", f"\\multicolumn{{7}}{{c}}{{\\textbf{{{sec}}}}} \\\\", "\\midrule"]
        cells = []
        for model in ("linear", "mlp"):
            for b in (1, 2, 4):
                g = df[(df.dataset == key) & (df.model == model) & (df.b == b)]
                f = fr.best_of(g, fr.CASC, 0.0, 0.0)[1]
                a = fr.best_of(g, fr.CASC)[1]
                v = fr.verdict(a, f)
                tally[v] += 1
                mf, ma = f.mean(), a.mean()
                if cl:
                    s = f"{100 * (mf - ma):+.1f}"               # accuracy points gained
                else:
                    s = f"{100 * (ma / mf - 1):+.1f}"           # relative RMSE change, %
                s = s.replace("-", "-")
                mark = "^{+}" if v == "win" else ("^{-}" if v == "loss" else "")
                cells.append(f"${s}{mark}$")
        lines.append(f"{NAME[key]} & " + " & ".join(cells) + " \\\\")
    tex = ["\\begin{table}[t]", "\\centering",
           "\\caption{Effect of the backward pass on the best cascade. Each entry compares the best cascade "
           "with its backward pass to the best forward-only cascade, both with the construction, rate, $C$ and "
           "$\\nu$ selected on the tuning seeds: relative change of the RMSE in \\% for regression "
           "(negative is better), change of the accuracy in points for classification (positive is better). "
           "$^{+}$ and $^{-}$ mark a significant improvement or degradation (one-sided paired Wilcoxon test, "
           "$p<0.01$, $20$ evaluation seeds).}",
           "\\label{tab:fwd-bwd}", "\\small", "\\setlength{\\tabcolsep}{4pt}",
           "\\begin{tabular}{l|ccc|ccc}", "\\toprule",
           "& \\multicolumn{3}{c|}{\\textbf{Linear}} & \\multicolumn{3}{c}{\\textbf{MLP}} \\\\",
           "Dataset & $b=1$ & $b=2$ & $b=4$ & $b=1$ & $b=2$ & $b=4$ \\\\",
           *lines, "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(tex), tally


def text_stats(df, res_lin, res_mlp, res_ltsf):
    """Statistics quoted in the paper."""
    allc = {}
    for (k, b), r in res_lin.items():
        allc[(k, "linear", b)] = r
    for (k, b), r in res_mlp.items():
        allc[(k, "mlp", b)] = r
    for (k, m, b), r in res_ltsf.items():
        allc[(k, m, b)] = r
    casc = ["Chain", "Chain-2opt", "CTL-MST", "CTL-Forest"]
    beat_both = sum(all((r["mu"][c] > max(r["mu"]["Individual"], r["mu"]["Star"])) if k in CLASSIF
                        else (r["mu"][c] < min(r["mu"]["Individual"], r["mu"]["Star"])) for c in casc)
                    for (k, m, b), r in allc.items())
    print(f"cells where every cascade beats Indiv and Star in mean: {beat_both}/42")
    real = [(k, m, b) for (k, m, b) in allc if k != "Syn"]
    c2best = sum(min(casc, key=lambda c: (-1 if k in CLASSIF else 1) * allc[(k, m, b)]["mu"][c]) == "Chain-2opt"
                 for (k, m, b) in real)
    print(f"Chain-2opt best cascade on real datasets: {c2best}/{len(real)}")
    chain_vs_mst = sum(((allc[c]["mu"]["Chain"] > allc[c]["mu"]["CTL-MST"]) if c[0] in CLASSIF
                        else (allc[c]["mu"]["Chain"] < allc[c]["mu"]["CTL-MST"])) for c in real)
    print(f"Chain better than CTL-MST on real datasets: {chain_vs_mst}/{len(real)}")
    # Chain-2opt at b=1 vs Individual at b=4
    pairs = sorted({(k, m) for (k, m, b) in allc})
    n = 0
    for k, m in pairs:
        cl = k in CLASSIF
        b1 = allc[(k, m, 1)]["mu"]; b4 = allc[(k, m, 4)]["mu"]
        best1 = b1["Chain-2opt"]
        n += (best1 > b4["Individual"]) if cl else (best1 < b4["Individual"])
    print(f"Chain-2opt at b=1 beats Individual at b=4: {n}/{len(pairs)}")
    # Chain-2opt vs Reptile and vs Individual, every cell
    counts = dict(win=0, tie=0, loss=0)
    for (k, m, b), r in sorted(allc.items()):
        cl = k in CLASSIF
        c2, rep, ind = r["mu"]["Chain-2opt"], r["mu"]["Reptile"], r["mu"]["Individual"]
        a, bb = r["v"]["Chain-2opt"], r["v"]["Reptile"]
        s = a.index.intersection(bb.index)
        p = stats.wilcoxon(a[s] - bb[s], alternative="greater" if cl else "less").pvalue
        q = stats.wilcoxon(bb[s] - a[s], alternative="greater" if cl else "less").pvalue
        v = "win" if p < .01 else ("loss" if q < .01 else "tie")
        counts[v] += 1
        gap = (c2 - rep) if cl else 100 * (c2 / rep - 1)
        cut = (c2 - ind) if cl else 100 * (c2 / ind - 1)
        print(f"  {k:11s} {m:6s} b={b}  C2opt vs Rep {gap:+7.2f} {v:4s}   C2opt vs Indiv {cut:+7.2f}")

    print("Chain-2opt vs Reptile:", counts)

def main():
    df = fr.load()
    cap_lin = ("Test performance across datasets and mean per-task budgets $b=B/T$, as mean $\\pm$ standard error "
               "(SE) over $20$ seeds. Every method applies the backward pass of Definition~\\ref{def:CTL-full}, "
               "with $C$ and $\\nu$ selected on the tuning seeds with the learning rate; Individual and Reptile "
               "use the Chain-2opt tree. On CelebA, one or two pairs with too few positives are dropped in six of "
               "the $25$ seeds ($5$ tuning, $20$ evaluation), and $B$ follows the realized number of tasks. RMSE: "
               "lower is better. Accuracy: higher is better. Violet shades indicate the top three methods (dark to "
               "light). \\textbf{Bold} and \\underline{underlined} denote best and second-best. $^\\dagger$ marks a "
               "cascade that outperforms the best baseline (Individual, Star or Reptile, selected on the tuning "
               "seeds for that row). We use one-sided paired $t$-tests over the evaluation seeds at $p<0.05$, "
               "with Holm correction across the four cascades in each row. On WEAVE-UK the panel is fixed and only the "
               "initialization varies. The last row (SE overlap) counts the cells whose $\\pm1$ SE interval "
               "overlaps the best entry's.")
    cap_mlp = ("Nonconvex replication with an end-to-end MLP local model ($32$ hidden units, a head on frozen "
               "ResNet-18 features on CelebA), under the protocol of Table~\\ref{tab:simplified-opt}, with "
               "$^\\dagger$ and the last row as in Table~\\ref{tab:simplified-opt}.")
    cap_ltsf = ("Electricity and Solar-AL under the two model classes, under the protocol of "
                "Table~\\ref{tab:simplified-opt} (per-task budget $b=B/T$, every method at its own learning rate, "
                "$C$ and $\\nu$ selected on tuning seeds, $20$ evaluation seeds, $\\pm$ standard error), RMSE "
                "in the native unit of each dataset. Shading, $^\\dagger$ and bold as in "
                "Table~\\ref{tab:simplified-opt}.")
    t1, r1 = main_table(df, "linear", "tab:simplified-opt", cap_lin)
    t2, r2 = main_table(df, "mlp", "tab:permethod-mlp", cap_mlp)
    t3, r3 = ltsf_table(df, cap_ltsf)
    t4, tally = fwd_bwd_table(df)
    head = "% Generated by cascader/reproduction/scripts/probabilistic/main_tables_full.py from results/final.\n"
    DRAFT.mkdir(parents=True, exist_ok=True)
    (DRAFT / "main_tables_full.tex").write_text(head + "\n\n".join([t1, t2, t3]) + "\n")
    (DRAFT / "fwd_bwd_table.tex").write_text(head + t4 + "\n")
    print("forward -> full, best cascade:", tally)
    text_stats(df, r1, r2, r3)


if __name__ == "__main__":
    main()
