"""Figures des résultats : PNG écrits dans le dossier de sortie, chemin renvoyé dans le champ « figure ».

Réglage par la variable d'environnement ``MARKOV_TS_FIGURES`` :

- ``fichier`` (défaut) : le PNG est écrit, son chemin et sa légende sont renvoyés ;
- ``image`` : en plus, l'image est jointe à la réponse de l'outil (l'agent la voit, le client peut l'afficher ;
  coûte environ un millier de tokens par figure) ;
- ``non`` : aucune figure.

Les tracés utilisent l'API objet de matplotlib (``Figure``), sans pyplot : pas d'état global, pas de fenêtre,
utilisable depuis plusieurs fils. Une figure qui échoue ne fait jamais échouer l'outil (champ « figure_erreur »).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import common

MAX_POINTS = 1000  # au-delà, on ne trace que les MAX_POINTS premiers instants (le CSV reste complet)
PALETTE = ("#1f5aa6", "#d1495b", "#2e8b57", "#e09f3e", "#6a4c93", "#4d4d4d", "#00a6a6", "#a0522d")


def mode() -> str:
    m = os.environ.get("MARKOV_TS_FIGURES", "fichier").strip().lower()
    return m if m in ("fichier", "image", "non") else "fichier"


@dataclass
class Line:
    y: Any
    label: str | None = None
    kind: str = "line"  # line | step | dots | band (y = (bas, haut)) | classes (y coloré par `labels`)
    x: Any = None
    labels: Any = None
    color: str | None = None
    style: str = "-"
    width: float = 1.2
    alpha: float = 1.0


@dataclass
class Panel:
    lines: list[Line]
    ylabel: str = ""
    title: str = ""
    ylim: tuple[float, float] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _figure(nrows: int, ncols: int = 1, height: float = 2.4, width: float = 9.0, sharex: bool = False):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(width, max(2.8, height * nrows)), layout="constrained", facecolor="white")
    axes = fig.subplots(nrows, ncols, squeeze=False, sharex=sharex)
    return fig, axes


def _save(fig, stem: str) -> str:
    p = common.out_path(stem, ".png")
    fig.savefig(p, dpi=110, facecolor="white")
    return str(p)


def timeseries(stem: str, title: str, panels: Sequence[Panel], xlabel: str = "instant n", max_points: int = MAX_POINTS,
               sharex: bool = True) -> str:
    """Panneaux superposés partageant l'axe des temps. Les séries longues sont tronquées à ``max_points``."""
    fig, axes = _figure(len(panels), sharex=sharex)
    truncated = False
    for ax, panel in zip(axes[:, 0], panels, strict=True):
        for i, ln in enumerate(panel.lines):
            color = ln.color or PALETTE[i % len(PALETTE)]
            if ln.kind == "band":
                lo, hi = (np.asarray(v, dtype=float).ravel() for v in ln.y)
                x = np.arange(lo.size) if ln.x is None else np.asarray(ln.x)
                truncated |= lo.size > max_points
                ax.fill_between(x[:max_points], lo[:max_points], hi[:max_points], color=color, alpha=0.2 * ln.alpha,
                                label=ln.label, linewidth=0)
                continue
            y = np.asarray(ln.y, dtype=float).ravel()
            x = np.arange(y.size) if ln.x is None else np.asarray(ln.x)
            truncated |= y.size > max_points
            x, y = x[:max_points], y[:max_points]
            if ln.kind == "step":
                ax.step(x, y, where="mid", color=color, label=ln.label, linewidth=ln.width, alpha=ln.alpha, linestyle=ln.style)
            elif ln.kind == "dots":
                ax.plot(x, y, "o", color=color, label=ln.label, markersize=3.5, alpha=ln.alpha)
            elif ln.kind == "classes":
                lab = np.asarray(ln.labels).ravel()[:max_points]
                ax.plot(x, y, color="#b0b0b0", linewidth=0.6, zorder=1)
                for k in np.unique(lab[np.isfinite(lab.astype(float))]):
                    sel = lab == k
                    ax.plot(x[sel], y[sel], "o", markersize=2.6, color=PALETTE[int(k) % len(PALETTE)],
                            label=f"{ln.label or 'classe'} {int(k)}", zorder=2)
            else:
                ax.plot(x, y, color=color, label=ln.label, linewidth=ln.width, alpha=ln.alpha, linestyle=ln.style)
        ax.set_ylabel(panel.ylabel)
        if panel.title:
            ax.set_title(panel.title, fontsize=10, loc="left")
        if panel.ylim:
            ax.set_ylim(*panel.ylim)
        if "vline" in panel.extra:
            xv, lab = panel.extra["vline"]
            ax.axvline(xv, color="black", linestyle=":", linewidth=1)
            ax.annotate(lab, (xv, 0), xycoords=("data", "axes fraction"), xytext=(4, 4), textcoords="offset points", fontsize=8)
        if any(ln.label for ln in panel.lines):
            ax.legend(fontsize=8, loc="best", ncols=min(4, len(panel.lines) + 1), framealpha=0.85)
        ax.grid(alpha=0.3)
    for ax in (axes[-1:, 0] if sharex else axes[:, 0]):
        ax.set_xlabel(xlabel)
    fig.suptitle(title + (f" ({max_points} premiers instants)" if truncated else ""), fontsize=11)
    return _save(fig, stem)


def normality(stem: str, title: str, obs: np.ndarray, n_lags: int = 20) -> str:
    """Histogramme et densité gaussienne ajustée, droite de Henry (QQ-plot), autocorrélations."""
    from scipy import stats

    obs = np.asarray(obs, dtype=float)
    obs = obs[np.isfinite(obs)]
    fig, axes = _figure(1, 3, height=3.0, width=11.0)
    a0, a1, a2 = axes[0]
    a0.hist(obs, bins=min(60, max(10, obs.size // 20)), density=True, color=PALETTE[0], alpha=0.6)
    grid = np.linspace(obs.min(), obs.max(), 200)
    a0.plot(grid, stats.norm.pdf(grid, obs.mean(), obs.std()), color=PALETTE[1], label="gaussienne ajustée")
    a0.set_title("Loi marginale", fontsize=10, loc="left")
    a0.legend(fontsize=8)
    (osm, osr), (slope, inter, _) = stats.probplot(obs, dist="norm")
    a1.plot(osm, osr, "o", markersize=2.5, color=PALETTE[0])
    a1.plot(osm, slope * osm + inter, color=PALETTE[1])
    a1.set_title("Droite de Henry", fontsize=10, loc="left")
    a1.set_xlabel("quantiles gaussiens")
    z = obs - obs.mean()
    lags = np.arange(1, min(n_lags, z.size - 2) + 1)
    acf = np.array([np.dot(z[:-k], z[k:]) / np.dot(z, z) for k in lags])
    a2.bar(lags, acf, color=PALETTE[0], width=0.6)
    ci = 1.96 / np.sqrt(z.size)
    a2.axhspan(-ci, ci, color=PALETTE[1], alpha=0.12, label="±1,96/√n")
    a2.axhline(0, color="black", linewidth=0.6)
    a2.set_title("Autocorrélations", fontsize=10, loc="left")
    a2.set_xlabel("retard")
    a2.legend(fontsize=8)
    for ax in (a0, a1, a2):
        ax.grid(alpha=0.3)
    fig.suptitle(title, fontsize=11)
    return _save(fig, stem)


def bars(stem: str, title: str, values: dict[str, float], ylabel: str, ref: dict[str, float] | None = None, ref_label: str = "") -> str:
    """Diagramme en barres (une valeur par catégorie), avec en option des valeurs de référence (losanges)."""
    fig, axes = _figure(1, height=3.2, width=6.5)
    ax = axes[0, 0]
    names = list(values)
    ax.bar(names, [values[n] for n in names], color=[PALETTE[i % len(PALETTE)] for i in range(len(names))], alpha=0.8)
    for i, n in enumerate(names):
        ax.annotate(f"{values[n]:.4g}", (i, values[n]), ha="center", va="bottom", fontsize=9)
    if ref:
        ax.plot([names.index(n) for n in ref], list(ref.values()), "D", color="black", label=ref_label)
        ax.legend(fontsize=8)
    ax.set_ylabel(ylabel)
    ax.margins(y=0.15)
    ax.grid(alpha=0.3, axis="y")
    fig.suptitle(title, fontsize=11)
    return _save(fig, stem)


def attach(res: dict[str, Any], make: Callable[[], str], legend: str) -> dict[str, Any]:
    """Construit la figure et ajoute « figure » (chemin) et « figure_legende » au résultat.

    Ne lève jamais : une erreur de tracé est signalée dans « figure_erreur ».
    """
    if mode() == "non":
        return res
    try:
        res["figure"] = make()
        res["figure_legende"] = legend
    except Exception as exc:  # une figure ne doit jamais faire échouer le calcul
        res["figure_erreur"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return res
