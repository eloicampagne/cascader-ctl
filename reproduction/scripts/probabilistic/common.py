"""CTL with probabilistic losses: shared machinery.

The cascade, the trees and the allocation are cascader's own
(``build_structure``, ``allocate``, ``individual_alloc``). Only the refinement
changes: ``train_steps`` below is ``cascader.cascade.train_steps`` with a
pluggable loss and an optional gradient clipping. Full-batch gradient descent,
one step = one gradient evaluation on the task's training set, ``B`` steps in
total for every method.

Losses (``family``):

``expectile:<tau>``   asymmetric least squares, linear scalar head
``gauss-nat``         Gaussian NLL in natural-type coordinates (alpha, beta) =
                      (mu/sigma, 1/sigma), both linear in x; jointly convex,
                      domain beta > 0 (a non-positive beta on a training point
                      counts as divergence)
``gauss-logvar``      Gaussian NLL in (mu, log sigma^2), both linear in x;
                      not jointly convex
``poisson``           Poisson GLM, log link, linear predictor
``mse``               squared error (Gaussian control)
"""

from __future__ import annotations

import copy
import math
from collections import defaultdict, deque
from typing import Callable, Dict

import numpy as np
import torch
import torch.nn as nn

from cascader.allocation import individual_alloc
from cascader.methods import allocate, build_structure

LOG2PI = math.log(2 * math.pi)


# ---------------------------------------------------------------- models
class Head(nn.Module):
    """Affine map to ``k`` outputs; ``k = 1`` returns a vector."""

    def __init__(self, d: int, k: int = 1):
        super().__init__()
        self.fc = nn.Linear(d, k)
        self.k = k

    def forward(self, x):
        out = self.fc(x)
        return out.reshape(-1) if self.k == 1 else out


def factory_for(family: str, d: int) -> Callable[[], nn.Module]:
    if family == "gauss-nat":
        def make():
            m = Head(d, 2)
            with torch.no_grad():         # beta starts at 1 everywhere (sigma = 1)
                m.fc.weight[1].zero_()
                m.fc.bias[1].fill_(1.0)
            return m
        return make
    if family == "gauss-logvar":
        def make():
            m = Head(d, 2)
            with torch.no_grad():         # log sigma^2 starts at 0 everywhere
                m.fc.weight[1].zero_()
                m.fc.bias[1].zero_()
            return m
        return make
    return lambda: Head(d, 1)


# ---------------------------------------------------------------- losses
def train_loss(family: str, out, y):
    if family == "mse":
        return ((out - y) ** 2).mean()
    if family.startswith("expectile"):
        tau = float(family.split(":")[1])
        r = y - out
        w = torch.where(r < 0, 1.0 - tau, tau)
        return (w * r ** 2).mean()
    if family == "poisson":
        return (torch.exp(out) - y * out).mean()
    if family == "logistic":
        return torch.nn.functional.binary_cross_entropy_with_logits(out, y)
    if family == "gauss-nat":
        a, b = out[:, 0], out[:, 1]
        if (b <= 0).any():
            return torch.tensor(float("inf"))
        return (0.5 * (b * y - a) ** 2 - torch.log(b)).mean()
    if family == "gauss-logvar":
        mu, s = out[:, 0], out[:, 1]
        return (0.5 * (y - mu) ** 2 * torch.exp(-s) + 0.5 * s).mean()
    raise KeyError(family)


def train_steps(model, X, y, steps, eta, family, clip=True, l2=0.0):
    """``cascader.cascade.train_steps`` with a pluggable loss (l2 added to the
    clipped gradient, as in the package)."""
    if steps <= 0:
        return model
    X_t = torch.from_numpy(np.asarray(X)).float()
    y_t = torch.from_numpy(np.asarray(y)).float().reshape(-1)
    for _ in range(int(steps)):
        loss = train_loss(family, model(X_t), y_t)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite loss")
        model.zero_grad(set_to_none=True)
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    if not torch.isfinite(p.grad).all():
                        raise RuntimeError("non-finite gradient")
                    g = p.grad if l2 == 0.0 else p.grad + l2 * p
                    p.add_(g, alpha=-eta)
    return model


def run(method, tasks, B, eta, cfg, family, rng, clip=True) -> Dict:
    """``cascader.methods.run_method`` with the loss above."""
    factory = factory_for(family, tasks.d)
    X, y = tasks.X_train, tasks.y_train
    if method == "Individual":
        alloc = individual_alloc(tasks.nodes, B)
        return {v: train_steps(factory(), X[v], y[v], alloc.get(v, 0), eta, family, clip)
                for v in tasks.nodes}
    tree = build_structure(method, tasks, cfg, rng)
    alloc = allocate(method, tree, tasks, B, cfg)
    children = defaultdict(list)
    for u, v in tree.edges:
        children[u].append(v)
    r = tree.root
    models = {r: train_steps(factory(), X[r], y[r], alloc.get(r, 0), eta, family, clip)}
    q = deque([r])
    while q:
        u = q.popleft()
        for v in children[u]:
            models[v] = train_steps(copy.deepcopy(models[u]), X[v], y[v],
                                    alloc.get(v, 0), eta, family, clip)
            q.append(v)
    return models


# ---------------------------------------------------------------- scores
def _phi(z):
    return np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)


def _Phi(z):
    from scipy.special import ndtr
    return ndtr(z)


def crps_gauss(mu, sig, y):
    z = (y - mu) / sig
    return sig * (z * (2 * _Phi(z) - 1) + 2 * _phi(z) - 1 / math.sqrt(math.pi))


def scores(family, model, X, y, st=None) -> Dict[str, float]:
    """Test scores of one task, in the units of the data when ``st`` is given."""
    with torch.no_grad():
        out = model(torch.from_numpy(np.asarray(X)).float()).numpy().astype(np.float64)
    return scores_from_out(family, out, y, st)


def scores_from_out(family, out, y, st=None) -> Dict[str, float]:
    """Scores from the raw head output, ``(n,)`` or ``(n, 2)``."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if family == "logistic":
        err = float(np.mean((out > 0) != (y > 0.5)))
        return {"err": err, "acc": 1.0 - err}
    m, s = (float(st["y_mean"]), float(st["y_std"])) if st is not None else (0.0, 1.0)
    if family == "mse":
        f = m + s * out
        return {"rmse": float(np.sqrt(np.mean((y - f) ** 2)))}
    if family.startswith("expectile"):
        tau = float(family.split(":")[1])
        f = m + s * out
        r = y - f
        w = np.where(r < 0, 1 - tau, tau)
        # sqrt(2 E[w r^2]): equals the RMSE at tau = 0.5
        return {"rexp": float(np.sqrt(2 * np.mean(w * r ** 2)))}
    if family == "poisson":
        mu = np.exp(out)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(y > 0, y * np.log(y / mu), 0.0)
        return {"deviance": float(np.mean(2 * (t - (y - mu)))),
                "rmse": float(np.sqrt(np.mean((y - mu) ** 2)))}
    if family == "gauss-nat":
        a, b = out[:, 0], np.maximum(out[:, 1], 1e-3)
        mu_n, sig_n = a / b, 1.0 / b
    elif family == "gauss-logvar":
        mu_n, sig_n = out[:, 0], np.exp(0.5 * np.clip(out[:, 1], -30, 30))
    else:
        raise KeyError(family)
    mu, sig = m + s * mu_n, s * sig_n
    nll = 0.5 * LOG2PI + np.log(sig) + 0.5 * ((y - mu) / sig) ** 2
    return {"crps": float(np.mean(crps_gauss(mu, sig, y))),
            "nll": float(np.mean(nll)),
            "rmse": float(np.sqrt(np.mean((y - mu) ** 2)))}


def evaluate(family, models, tasks) -> Dict[str, float]:
    with np.errstate(all="ignore"):
        per = [scores(family, models[v], tasks.X_test[v], tasks.y_test[v],
                      tasks.stats[v] if tasks.stats else None) for v in tasks.nodes]
    return {k: float(np.mean([p[k] for p in per])) for k in per[0]}


PRIMARY = {"mse": "rmse", "poisson": "deviance", "logistic": "err", "gauss-nat": "crps",
           "gauss-logvar": "crps"}


def primary(family):
    return "rexp" if family.startswith("expectile") else PRIMARY[family]


# ---------------------------------------------------------------- selection
def select(df, keys, metric, higher=False):
    """Per-method rate chosen on the tuning split, scored on evaluation.

    A rate that diverges on any tuning seed is not eligible. At the selected
    rate, the evaluation mean is over the finite seeds and ``n_div`` counts
    the diverged ones.
    """
    import pandas as pd
    tune, ev = df[df.split == "tune"], df[df.split == "eval"]
    out = []
    for kv, g in tune.groupby(keys + ["method"]):
        kv = kv if isinstance(kv, tuple) else (kv,)
        agg = g.groupby("eta")[metric].agg(["mean", lambda s: s.isna().sum()])
        agg.columns = ["mean", "nan"]
        ok = agg[agg["nan"] == 0]["mean"]
        if ok.empty:
            continue
        eta = ok.idxmax() if higher else ok.idxmin()
        mask = np.ones(len(ev), bool)
        for k, v in zip(keys + ["method"], kv):
            mask &= (ev[k] == v).to_numpy()
        e = ev[mask & (ev.eta == eta).to_numpy()]
        vals = e[metric].to_numpy(dtype=float)
        fin = vals[np.isfinite(vals)]
        row = dict(zip(keys + ["method"], kv))
        row.update(eta=eta, mean=fin.mean() if fin.size else np.nan,
                   se=fin.std(ddof=1) / np.sqrt(fin.size) if fin.size > 1 else 0.0,
                   n=fin.size, n_div=int((~np.isfinite(vals)).sum()))
        # divergence of this method over the whole grid on evaluation seeds
        allm = ev[mask][metric]
        row["div_frac_grid"] = float(allm.isna().mean())
        out.append(row)
    return pd.DataFrame(out)
