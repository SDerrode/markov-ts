"""Utilitaires communs : chargement de séries, sorties, capture des avertissements."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import sys
import warnings
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

OUTPUT_DIR = Path(os.environ.get("MARKOV_TS_OUTPUT", Path.cwd() / "markov_ts_outputs"))

# Taille au-delà de laquelle on n'inclut plus les tableaux complets dans la réponse JSON.
MAX_INLINE = 200


def load_series(
    data: Sequence[float | None] | None = None,
    path: str | None = None,
    column: str | int | None = None,
    name: str = "série",
) -> np.ndarray:
    """Charge une série 1D depuis une liste (None = valeur manquante) ou un fichier.

    Fichiers acceptés : .npy, .csv / .txt / .tsv (colonne par nom ou par indice).
    """
    if (data is None) == (path is None):
        raise ValueError(f"{name} : fournir soit les valeurs (liste), soit un chemin de fichier, pas les deux.")
    if data is not None:
        arr = np.array([np.nan if v is None else float(v) for v in data], dtype=float)
    else:
        p = Path(path).expanduser()
        if not p.exists():
            raise ValueError(f"{name} : fichier introuvable : {p}")
        if p.suffix == ".npy":
            arr = np.load(p, allow_pickle=False).astype(float)
            if arr.ndim == 2:
                arr = arr[:, int(column or 0)]
        else:
            import pandas as pd

            # Séparateur déduit de la ligne d'en-tête. Ne pas laisser pandas le deviner (sep=None) : sur un
            # fichier à une seule colonne de nombres, il prend « . » ou « - » pour un séparateur.
            with p.open(encoding="utf-8", errors="replace") as fh:
                header = fh.readline()
            sep = "\t" if (p.suffix == ".tsv" or "\t" in header) else (";" if ";" in header else ",")
            df = pd.read_csv(p, sep=sep)
            if column is None:
                num = df.select_dtypes("number")
                if num.shape[1] == 0:
                    raise ValueError(f"{name} : aucune colonne numérique dans {p}")
                col = num.columns[-1]
            elif isinstance(column, int) or (isinstance(column, str) and column.isdigit()):
                if int(column) >= df.shape[1]:
                    raise ValueError(f"{name} : colonne {column} inexistante ; colonnes : {list(df.columns)}")
                col = df.columns[int(column)]
            else:
                if column not in df.columns:
                    raise ValueError(f"{name} : colonne {column!r} absente de {p.name} ; colonnes : {list(df.columns)}")
                col = column
            arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    arr = np.asarray(arr, dtype=float).ravel()
    if np.isinf(arr).any():
        raise ValueError(f"{name} : contient des valeurs infinies.")
    if np.isfinite(arr).sum() < 5:
        raise ValueError(f"{name} : moins de 5 valeurs observées.")
    return arr


def standardize_nan(y: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Centre-réduit en ignorant les NaN. Retourne (z, moyenne, écart-type)."""
    mu = float(np.nanmean(y))
    sd = float(np.nanstd(y))
    if sd == 0:
        raise ValueError("série constante : écart-type nul.")
    return (y - mu) / sd, mu, sd


def to_list(arr: np.ndarray, digits: int = 6) -> list[float | None]:
    return [None if not np.isfinite(v) else round(float(v), digits) for v in np.asarray(arr).ravel()]


def maybe_inline(arr: np.ndarray, digits: int = 6) -> list[float | None] | str:
    arr = np.asarray(arr)
    if arr.size <= MAX_INLINE:
        return to_list(arr, digits)
    return f"(tableau de {arr.size} valeurs, voir le fichier de sortie)"


def out_path(stem: str, suffix: str = ".csv") -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    i = 0
    while True:
        p = OUTPUT_DIR / f"{stem}{'' if i == 0 else f'_{i}'}{suffix}"
        if not p.exists():
            return p
        i += 1


def save_table(stem: str, columns: dict[str, np.ndarray]) -> str:
    import pandas as pd

    p = out_path(stem)
    pd.DataFrame({k: np.asarray(v).ravel() for k, v in columns.items()}).to_csv(p, index=False)
    return str(p)


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record.getMessage())


class Collector:
    """Collecte en direct les avertissements émis pendant un appel d'outil."""

    def __init__(self, caught: list[warnings.WarningMessage], handler: _ListHandler) -> None:
        self._caught = caught
        self._handler = handler

    def notes(self) -> list[str]:
        raw = [str(w.message) for w in self._caught] + list(self._handler.records)
        seen: set[str] = set()
        return [n for n in raw if not (n in seen or seen.add(n))]


MAX_NOTES = 10


@contextlib.contextmanager
def guarded(loggers: Sequence[str] = ("pmmforecast",)) -> Iterator[Collector]:
    """Protège le canal stdio MCP et collecte les avertissements de la bibliothèque.

    - redirige stdout vers stderr (une écriture sur stdout corromprait le protocole) ;
    - capture les ``warnings`` Python et les journaux WARNING des loggers ``loggers``.
    """
    handler = _ListHandler()
    targets = [logging.getLogger(name) for name in loggers]
    for lg in targets:
        lg.addHandler(handler)
    try:
        with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(sys.stderr):
            warnings.simplefilter("always")
            yield Collector(caught, handler)
    finally:
        for lg in targets:
            lg.removeHandler(handler)


_TUPLE_RE = re.compile(r"for tuple \(([^)]*)\)")


def _same_tuple(text: str, ref: Sequence[float]) -> bool:
    try:
        vals = [float(v) for v in text.split(",")]
    except ValueError:
        return False
    return len(vals) == len(ref) and all(abs(v - r) <= 1e-5 * max(1.0, abs(r)) for v, r in zip(vals, ref, strict=True))


def finish(
    result: dict[str, Any], col: Collector, models: Sequence[Sequence[float]] | None = None
) -> dict[str, Any]:
    """Ajoute au résultat les avertissements de la bibliothèque.

    Si ``models`` est donné, les avertissements qui portent sur un tuple (a,b,c,d,e) précis ne sont
    conservés que s'ils concernent l'un de ces modèles. Ceux sur les modèles intermédiaires
    (points de départ, itérations de l'optimiseur, sous-modèle AR(1) de comparaison) sont écartés.
    """
    notes = col.notes()
    if models is not None:
        kept = []
        for n in notes:
            m = _TUPLE_RE.search(n)
            if m is None or any(_same_tuple(m.group(1), ref) for ref in models):
                kept.append(n)
        notes = kept
    if len(notes) > MAX_NOTES:
        notes = notes[:MAX_NOTES] + [f"(… et {len(notes) - MAX_NOTES} autres avertissements du même calcul)"]
    if notes:
        result["avertissements_bibliotheque"] = notes
    return result
