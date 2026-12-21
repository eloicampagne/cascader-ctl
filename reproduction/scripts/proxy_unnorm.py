"""Unnormalized gradient distance d_g(u,v) = ||g_u - g_v|| against the normalized proxy of CTL,
for tab:all_experiments (CTL-MST, linear model, forward pass, rate per proxy on tuning seeds).

Same protocol and seeds as proxy_ablation_floor1.py, with only two proxies: "Gradient" (the
normalized proxy, which must reproduce the Gradient column of the earlier run) and "GradRaw".
The raw distance enters both the MST and the SLE weights, as every proxy of the table does.

    CTL_ALLOC=floor1 CTL_SYN=subspace python3.12 proxy_unnorm.py --dataset Syn-10
"""
import sys
from pathlib import Path

import proxy_ablation_floor1 as PA
from graph import compute_gradient_distance

PA.PROXIES = {
    "Gradient": lambda n, X, y: compute_gradient_distance(n, X, y),
    "GradRaw": lambda n, X, y: compute_gradient_distance(n, X, y, normalize=False),
}
# CelebA features of table1_nonconvex.py, read from CTL_CELEBA_CACHE when they are not next to it
import os
_CACHE = Path(os.environ.get("CTL_CELEBA_CACHE", PA.T1.HERE / "celeba_cache"))
if not (PA.T1.HERE / "celeba_cache").exists():
    import numpy as np
    def _celeba_cache():
        if "c" not in PA.T1._CELEBA:
            PA.T1._CELEBA["c"] = tuple(np.load(_CACHE / f) for f in
                                       ("X_train.npy", "y_train.npy", "X_test.npy", "y_test.npy"))
        return PA.T1._CELEBA["c"]
    PA.T1._celeba_cache = _celeba_cache
PA.HERE = Path(__file__).resolve().parent / "proxy_unnorm"
PA.HERE.mkdir(exist_ok=True)

if __name__ == "__main__":
    PA.main()
