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
# Longueur maximale d'une série fournie (liste ou fichier) : au-delà, un appel bloquerait le serveur trop longtemps.
MAX_LEN = 1_000_000


def _check_length(n: int, name: str) -> None:
    if n > MAX_LEN:
        raise ValueError(f"{name} : {n} instants, au-delà du maximum de {MAX_LEN:,} pour un appel interactif "
                         "(sous-échantillonner ou découper la série).".replace(",", " "))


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
        p = _existing(path, name)
        if p.suffix == ".npy":
            arr = np.load(p, allow_pickle=False).astype(float)
            if arr.ndim > 2:
                raise ValueError(f"{name} : tableau .npy à {arr.ndim} dimensions ; il en faut 1 (série) ou 2 (colonnes).")
            if arr.ndim == 2:
                if column is not None and not (isinstance(column, int) or str(column).isdigit()):
                    raise ValueError(f"{name} : un fichier .npy n'a pas de noms de colonnes ; donner un indice.")
                j = int(column or 0)
                if not 0 <= j < arr.shape[1]:
                    raise ValueError(f"{name} : colonne {j} inexistante ; le tableau a {arr.shape[1]} colonne(s).")
                arr = arr[:, j]
        else:
            import pandas as pd

            df = _read_csv(p)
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
    _check_length(arr.size, name)
    if np.isinf(arr).any():
        raise ValueError(f"{name} : contient des valeurs infinies.")
    if np.isfinite(arr).sum() < 5:
        raise ValueError(f"{name} : moins de 5 valeurs observées.")
    return arr


def _existing(path: str, name: str) -> Path:
    p = Path(path).expanduser()
    if not p.is_file():
        raise ValueError(f"{name} : fichier introuvable : {p}")
    return p


def _read_csv(p: Path):
    import pandas as pd

    # Séparateur déduit de la ligne d'en-tête. Ne pas laisser pandas le deviner (sep=None) : sur un
    # fichier à une seule colonne de nombres, il prend « . » ou « - » pour un séparateur.
    with p.open(encoding="utf-8", errors="replace") as fh:
        header = fh.readline()
    sep = "\t" if (p.suffix == ".tsv" or "\t" in header) else (";" if ";" in header else ",")
    return pd.read_csv(p, sep=sep)


_Y_COLUMN = re.compile(r"y\d*", re.IGNORECASE)


def load_observations(data: Sequence[Any] | None, path: str | None, dim: int, name: str = "y") -> np.ndarray:
    """Charge des observations de dimension ``dim`` en tableau (n, dim) ; None ou null = valeur manquante.

    ``data`` : liste de valeurs (dim = 1) ou de vecteurs. Fichier : .npy (1 ou 2 dimensions) ou .csv/.tsv/.txt,
    dont on lit les colonnes nommées y, Y, y1, Y2… (sinon les ``dim`` dernières colonnes numériques). Mêmes
    contrôles que ``load_series`` : une seule source, fichier existant, pas d'infini, au moins 5 instants observés.
    """
    if (data is None) == (path is None):
        raise ValueError(f"{name} : fournir soit les valeurs (liste), soit un chemin de fichier, pas les deux.")
    if data is not None:
        try:
            arr = np.array([[np.nan if v is None else v for v in np.atleast_1d(np.asarray(r, dtype=object))]
                            for r in data], dtype=float)
        except ValueError as exc:  # lignes de longueurs différentes, texte…
            raise ValueError(f"{name} : liste mal formée ({exc}).") from exc
        if arr.ndim == 2 and arr.shape[0] == 1 and dim == 1:
            arr = arr.T  # [[y1, y2, …]] : une seule série écrite en ligne
    else:
        p = _existing(path, name)
        if p.suffix == ".npy":
            arr = np.load(p, allow_pickle=False).astype(float)
            if arr.ndim > 2:
                raise ValueError(f"{name} : tableau .npy à {arr.ndim} dimensions ; il en faut 1 ou 2.")
        else:
            import pandas as pd

            df = _read_csv(p)
            cols = [c for c in df.columns if _Y_COLUMN.fullmatch(str(c))] or list(df.select_dtypes("number").columns[-dim:])
            arr = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    arr = arr.reshape(-1, 1) if arr.ndim == 1 else arr
    if arr.shape[1] != dim:
        raise ValueError(f"{name} : {arr.shape[1]} composante(s) par instant, le modèle en attend {dim}.")
    _check_length(arr.shape[0], name)
    if np.isinf(arr).any():
        raise ValueError(f"{name} : contient des valeurs infinies.")
    if np.isfinite(arr).any(axis=1).sum() < 5:
        raise ValueError(f"{name} : moins de 5 instants observés.")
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


def seeds_list(seed: int, n_seeds: int) -> list[int]:
    if not 1 <= n_seeds <= 50:
        raise ValueError("n_seeds doit être entre 1 et 50.")
    return [seed + k for k in range(n_seeds)]


def summarize_seeds(
    runs: Sequence[Sequence[dict[str, Any]]],
    name_key: str,
    metric: str,
    mean_keys: Sequence[str] = (),
    max_keys: Sequence[str] = (),
    not_competing: Sequence[str] = (),
    count_wins: bool = True,
) -> list[dict[str, Any]]:
    """Résume une comparaison de méthodes répétée sur plusieurs graines.

    ``runs[i]`` est la liste des lignes (une par méthode) obtenues avec la i-ème graine. Pour chaque méthode :
    moyenne et écart-type de ``metric`` (plus bas = meilleur) et ses valeurs par graine, moyenne des
    ``mean_keys``, maximum des ``max_keys``, nombre de graines où la méthode est la meilleure, échecs et alertes.
    Avec une seule graine, les champs sont ceux d'une ligne simple. Les méthodes de ``not_competing`` (bornes
    comme un oracle) ne sont pas comptées dans « meilleur_sur_graines ».
    """
    names = list(dict.fromkeys(r[name_key] for run in runs for r in run))
    wins: dict[str, int] = dict.fromkeys(names, 0)
    for run in runs:
        ok = [r for r in run if metric in r and r[name_key] not in not_competing]
        if ok:
            wins[min(ok, key=lambda r: r[metric])[name_key]] += 1
    n = len(runs)
    out = []
    for name in names:
        rows = [r for run in runs for r in run if r[name_key] == name]
        ok = [r for r in rows if metric in r]
        d: dict[str, Any] = {k: v for k, v in rows[0].items() if k in (name_key, "description")}
        if ok:
            vals = np.array([r[metric] for r in ok], dtype=float)
            d[metric] = float(vals.mean())
            if n > 1:
                d[f"{metric}_ecart_type"] = float(vals.std(ddof=1)) if vals.size > 1 else None
                d[f"{metric}_par_graine"] = [round(float(v), 6) for v in vals]
            for k in mean_keys:
                ks = [r[k] for r in ok if r.get(k) is not None]
                if ks:
                    d[k] = float(np.mean(ks)) if n > 1 else ks[0]
            for k in max_keys:
                ks = [r[k] for r in ok if r.get(k) is not None]
                if ks:
                    d[k] = float(np.max(ks))
        fails = [r["echec"] for r in rows if "echec" in r]
        if fails:
            if len(fails) == len(rows):
                d["echec"] = fails[0] + (f" (sur les {n} graines)" if n > 1 else "")
            else:
                d["echecs_partiels"] = f"{len(fails)} graine(s) sur {n} : {fails[0]}"
        alerts = [r["alerte"] for r in rows if "alerte" in r]
        if alerts:
            d["alerte"] = alerts[0] + (f" (sur {len(alerts)} graine(s) sur {n})" if n > 1 else "")
        if n > 1 and count_wins and name not in not_competing:
            d["meilleur_sur_graines"] = f"{wins[name]} / {n}"
        out.append(d)
    return out
