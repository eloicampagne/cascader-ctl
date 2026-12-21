"""Upward extension of the learning-rate grid for the main tables.

The published grid stops at 0.5 (except Synth-linear, already extended to 2),
and the gradient norm is clipped at 1, so one step moves the parameters by at
most eta. Individual or Star select 0.5 in 17 of the 60 baseline cells. This
script runs every method at the extra rates EXTRA on the same seeds, loaders
and routine as repro_main.py, then merges with the published raw CSVs and
reselects each rate on the tuning seeds. The sweep resets its generator per
rate, so cells at the added rates are identical to what a single run on the
union grid would produce.

    CASCADER_DATA_DIR=<data_links> python3.12 eta_ext.py --workers 8
"""
import argparse, sys, time
from multiprocessing import Pool
from pathlib import Path
import pandas as pd, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE))
import cascader.methods as CM                                         # noqa: E402
from cascader.experiments._common import TUNE_OFFSET, select_and_report, sweep  # noqa: E402
from repro_main import loader                                         # noqa: E402

torch.set_num_threads(1)
EXTRA = (0.7, 1.0, 2.0, 4.0)
# Second pass: baselines that selected 4.0 on the linear image datasets.
EXTRA2 = (8.0, 16.0, 32.0)
PAIRS2 = [("FMNIST", "linear"), ("CIFAR", "linear"), ("CelebA", "linear")]
PAIRS = [(d, m) for d in ("Syn", "WEAVE-UK", "FMNIST", "CIFAR", "CelebA") for m in ("linear", "mlp")
         if (d, m) != ("Syn", "linear")]
REPRO = HERE                    # repro_main.py writes its raw CSVs next to itself
OUT = HERE / "eta_ext"


def job(args):
    ds, model, split, seed, etas, tag = args
    out = OUT / "raw" / f"{ds}_{model}_{split}_{seed}{tag}.csv"
    if out.exists():
        return out.name, 0.0
    t0, rows = time.perf_counter(), []
    sweep(ds, [seed], split, rows, model=model, methods=list(CM.METHODS), b_per_task=(1, 2, 4),
          etas=etas, loader=loader(ds, split))
    pd.DataFrame(rows).to_csv(out, index=False)
    return out.name, time.perf_counter() - t0


def merge():
    for ds, model in PAIRS:
        new = [pd.read_csv(f) for f in (OUT / "raw").glob(f"{ds}_{model}_*.csv")]
        if len(new) < 25 * (2 if (ds, model) in PAIRS2 else 1):
            print(f"{ds} {model}: {len(new)}/25 seeds, skipped"); continue
        old = pd.read_csv(REPRO / f"repro_main_{ds}_{model}_raw.csv")
        df = pd.concat([old] + new, ignore_index=True)
        summ = select_and_report(df, methods=list(CM.METHODS))
        summ.to_csv(OUT / f"eta_ext_{ds}_{model}_summary.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--merge-only", action="store_true")
    a = ap.parse_args()
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    if not a.merge_only:
        jobs = [(d, m, sp, s, EXTRA, "") for d, m in PAIRS
                for sp, seeds in (("tune", range(TUNE_OFFSET, TUNE_OFFSET + 5)), ("eval", range(20)))
                for s in seeds]
        jobs += [(d, m, sp, s, EXTRA2, "_x2") for d, m in PAIRS2
                 for sp, seeds in (("tune", range(TUNE_OFFSET, TUNE_OFFSET + 5)), ("eval", range(20)))
                 for s in seeds]
        with Pool(a.workers) as pool:
            for name, secs in pool.imap_unordered(job, jobs):
                print(f"{name} {secs:.0f}s", flush=True)
    merge()
    print("done", flush=True)


if __name__ == "__main__":
    main()
