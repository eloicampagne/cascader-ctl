"""Pack complete experiment grids and replay the original CSVs in filename order."""
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "results"
COUNTS = dict(final=350, final_eps=150, alloc_uniform=125, oracle_distance=25)


def archive(folder):
    group = "main" if folder.name.startswith("final") else "ablations"
    return ROOT / group / (folder.name + ".zip")


def files(folder):
    paths = sorted(folder.glob("*.csv"))
    if len(paths) != COUNTS[folder.name]:
        raise ValueError(f"{folder}: expected {COUNTS[folder.name]} CSVs, found {len(paths)}")
    return paths


def read_grid(folder):
    if any(folder.glob("*.csv")):
        return [pd.read_csv(p) for p in files(folder)]
    with ZipFile(archive(folder)) as z:
        names = sorted(z.namelist())
        if len(set(names)) != COUNTS[folder.name]:
            raise ValueError(f"Incomplete grid in {z.filename}")
        return [pd.read_csv(z.open(name)) for name in names]


if __name__ == "__main__":
    for name in COUNTS:
        folder = Path(__file__).resolve().parent / "results" / name
        paths = files(folder)
        with ZipFile(archive(folder), "w") as z:
            for path in paths:
                z.writestr(ZipInfo(path.name), path.read_bytes(), compress_type=ZIP_DEFLATED)
