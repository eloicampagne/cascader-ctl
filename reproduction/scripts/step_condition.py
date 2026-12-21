"""Step condition eta < 2/L for the selected learning rates (Appendix B).

Per task of evaluation seed 0, L is the largest Hessian eigenvalue of the
training loss used by the package (mean squared error, or mean logistic loss
plus the l2 term added to the gradient), intercept included. For the logistic
loss we report both the global bound lambda_max(X^T X/n)/4 + l2 and the
Hessian at the task optimum (Newton fit). Selected rates come from the main
tables (repro_main, Synth-linear) or the extended grid (eta_ext).

    CASCADER_DATA_DIR=<data_links> python3.12 step_condition.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from cascader.config import get_config                      # noqa: E402
from cascader.data import load                              # noqa: E402
from cascader.data.weave import weave_collection            # noqa: E402
METHODS = ["Individual", "Star", "Chain", "Chain-2opt", "CTL-MST", "CTL-Forest"]


def hess_at_opt(Xb, y, lam):
    w, n = np.zeros(Xb.shape[1]), len(y)
    for _ in range(100):
        p = 1 / (1 + np.exp(-Xb @ w))
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb / n + lam * np.eye(len(w))
        step = np.linalg.solve(H, Xb.T @ (p - y) / n + lam * w)
        w -= step
        if np.linalg.norm(step) < 1e-10:
            break
    p = 1 / (1 + np.exp(-Xb @ w))
    return np.linalg.eigvalsh((Xb * (p * (1 - p))[:, None]).T @ Xb / n + lam * np.eye(len(w))).max()


rows = []
for ds in ["Syn", "WEAVE-UK", "FMNIST", "CIFAR", "CelebA"]:
    t = weave_collection(sample=False) if ds == "WEAVE-UK" else load(ds, seed=0)
    lam = get_config(ds).reg
    glob_thr, loc_thr = [], []
    for v in t.nodes:
        X = np.asarray(t.X_train[v], float); n = len(X)
        Xb = np.hstack([X, np.ones((n, 1))])
        lmax = np.linalg.eigvalsh(Xb.T @ Xb / n).max()
        if t.task == "regression":
            glob_thr.append(2 / (2 * lmax)); loc_thr.append(2 / (2 * lmax))
        else:
            y = np.asarray(t.y_train[v], float).reshape(-1)
            glob_thr.append(2 / (lmax / 4 + lam)); loc_thr.append(2 / hess_at_opt(Xb, y, lam))
    glob_thr, loc_thr = np.array(glob_thr), np.array(loc_thr)
    f = (HERE / "repro_main_Syn_linear_summary.csv" if ds == "Syn"
         else HERE / "eta_ext" / f"eta_ext_{ds}_linear_summary.csv")
    s = pd.read_csv(f)
    for _, r in s[s.method.isin(METHODS)].iterrows():
        rows.append(dict(dataset=ds, b=r.b, method=r.method, eta=r.eta,
                         share_below_global=(r.eta < glob_thr).mean(),
                         share_below_at_optimum=(r.eta < loc_thr).mean()))
out = pd.DataFrame(rows)
out.to_csv(HERE / "eta_ext" / "step_condition.csv", index=False)
out["family"] = np.where(out.method.isin(["Individual", "Star"]), "baseline", "cascade")
print(out.groupby(["dataset", "family"])[["share_below_global", "share_below_at_optimum"]].agg(["min", "max"]).round(2))
