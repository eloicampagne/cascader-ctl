"""Electricity et Traffic en collections de taches, au format WEAVE-UK.

WEAVE-UK est le seul jeu reel du papier, ce qui expose toute conclusion tiree de
lui. On ajoute les deux jeux de prevision les plus standards, aux memes
conventions : une tache par serie, retards horaires plus encodage cyclique du
temps comme variables, fenetre d'entrainement et fenetre de test disjointes et
posterieures.

    Electricity : 321 clients, horaire, 26304 pas (LTSF, format Autoformer)
    Traffic     : 862 capteurs, horaire, 17544 pas

Les colonnes valent la peine d'etre nommees : le fichier LTSF donne une colonne
par serie et une ligne par instant, la transposee de WEAVE-UK, donc la mise en
forme differe meme si le resultat est identique.

Le decoupage suit celui de WEAVE-UK : les dernieres `test_hours` heures servent
de test, les `train_hours` qui les precedent d'entrainement, et rien d'autre
n'est utilise. La matrice de distances et le graphe ne voient que
l'entrainement.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

LAGS = (1, 2, 3, 24, 25, 48, 168)
DOWNLOADS = Path(os.environ.get("LTSF_DATA_DIR", Path.home() / "Downloads"))
PATHS = {"Electricity": DOWNLOADS / "electricity.csv",
         "Traffic": DOWNLOADS / "traffic.csv",
         "Solar": DOWNLOADS / "solar_AL.txt"}
_CACHE = {}


def _series_matrix(path, n_series=None):
    """(stamps, Y, cols) a l'heure.

    Solar-AL n'a ni en-tete ni horodatage : c'est la production de 137
    centrales d'Alabama au pas de dix minutes sur l'annee 2006. On lui rend son
    index et on l'agrege a l'heure par moyenne, pour que les retards et
    l'encodage calendaire soient ceux d'Electricity et de WEAVE-UK.
    """
    if path.name == "solar_AL.txt":
        Y = pd.read_csv(path, header=None).to_numpy(dtype=np.float32)
        idx = pd.date_range("2006-01-01", periods=len(Y), freq="10min")
        df = pd.DataFrame(Y, index=idx).resample("1h").mean()
        cols = [f"plant_{j}" for j in range(df.shape[1])]
        if n_series is not None:
            df = df.iloc[:, :n_series]; cols = cols[:n_series]
        return df.index.to_numpy(), df.to_numpy(dtype=np.float32), cols
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    cols = [c for c in df.columns if c != "date"]
    if n_series is not None:
        cols = cols[:n_series]
    return df["date"].to_numpy(), df[cols].to_numpy(dtype=np.float32), cols


def _lagged(y, stamps):
    """(X, y) alignes, retards + encodage cyclique horaire et hebdomadaire."""
    lag_max = max(LAGS)
    idx = np.arange(lag_max, len(y))
    feats = [y[idx - l] for l in LAGS]
    hours = pd.DatetimeIndex(stamps[idx]).hour.to_numpy(dtype=np.float32)
    dows = pd.DatetimeIndex(stamps[idx]).dayofweek.to_numpy(dtype=np.float32)
    feats += [np.sin(2 * np.pi * hours / 24), np.cos(2 * np.pi * hours / 24),
              np.sin(2 * np.pi * dows / 7), np.cos(2 * np.pi * dows / 7)]
    return np.stack(feats, axis=1).astype(np.float32), y[idx].astype(np.float32)


def load_ltsf(name, n_series=None, train_hours=264, test_hours=96):
    """Renvoie (nodes, X_tr, y_tr, X_te, y_te) en valeurs brutes.

    Les longueurs par defaut reprennent WEAVE-UK : onze jours d'entrainement,
    quatre jours de test, la fenetre courte de prevision de charge.
    """
    key = (name, n_series, train_hours, test_hours)
    if key in _CACHE:
        return _CACHE[key]
    stamps, Y, cols = _series_matrix(PATHS[name], n_series)
    lag_max = max(LAGS)
    need = lag_max + train_hours + test_hours
    if len(Y) < need:
        raise ValueError(f"{name}: {len(Y)} pas pour {need} requis")
    win = slice(len(Y) - need, len(Y))
    stamps, Y = stamps[win], Y[win]

    nodes, Xtr, ytr, Xte, yte = [], {}, {}, {}, {}
    for j, c in enumerate(cols):
        X, y = _lagged(Y[:, j], stamps)
        if not (np.isfinite(X).all() and np.isfinite(y).all()):
            continue
        if y.std() < 1e-6:                 # serie constante, tache degeneree
            continue
        nodes.append(c)
        Xtr[c], ytr[c] = X[:train_hours], y[:train_hours]
        Xte[c], yte[c] = X[train_hours:], y[train_hours:]
    out = (nodes, Xtr, ytr, Xte, yte)
    _CACHE[key] = out
    return out


if __name__ == "__main__":
    for name in PATHS:
        n, Xtr, ytr, Xte, yte = load_ltsf(name)
        v = n[0]
        print(f"{name}: {len(n)} taches, X_tr {Xtr[v].shape}, X_te {Xte[v].shape}, "
              f"cible mediane {np.median([ytr[u].mean() for u in n]):.1f}")
