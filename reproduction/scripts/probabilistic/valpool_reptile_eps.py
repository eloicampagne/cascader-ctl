"""Reptile at eps in {0.01, 0.03} (reptile_eps.py) on the tuning seeds of the image datasets,
scored on the validation pool of valpool_tune.py. Writes results/final_eps_valpool/.

    python3.12 valpool_reptile_eps.py --workers 4
"""
import argparse
from multiprocessing import Pool

import valpool_tune  # noqa: F401  (patches final_table.load for the tuning seeds)
import reptile_eps as RE
from cascader.experiments._common import TUNE_OFFSET

RE.OUT = RE.ft.HERE / "results" / "final_eps_valpool"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    RE.OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(d, m, s) for d, m in RE.PAIRS if d in ("FMNIST", "CIFAR", "CelebA")
            for s in range(TUNE_OFFSET, TUNE_OFFSET + 5)]
    with Pool(a.workers) as pool:
        for name, secs in pool.imap_unordered(RE.job, jobs):
            print(f"{name} {secs:.0f}s", flush=True)
    print("done", flush=True)
