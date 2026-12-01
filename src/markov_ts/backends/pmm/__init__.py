"""Backend pmmforecast : chaînes de Markov couples gaussiennes 1D (PMM).

Bibliothèque : pmmforecast ≥ 0.25 (import ``pmmforecast``) — Escudier, Abdelkefi, Fernandes, Pieczynski, IEEE CMCSI 2023.
"""

from __future__ import annotations

import importlib.metadata as md
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import Field

from ...tooling import Column, Series, SeriesPath, explain

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

P = Annotated[float, Field(description="Paramètre du PMM (covariance), voir pmm_check_model.")]

NAME = "pmmforecast"
DISTRIBUTION = "pmmforecast"
EXTRA = ""  # pas d'extra : pmmforecast n'est pas sur PyPI (installation depuis les sources)
SUMMARY = "Chaîne couple gaussienne 1D (PMM) : filtrage, prévision, estimation, test HMM contre PMM, MSE théorique"

INSTRUCTIONS = """\
[pmmforecast — outils pmm_*] Modèle PMM 1D gaussien stationnaire ; séries centrées-réduites avant traitement.
- Avec Y seul, les paramètres (a,b,c,d,e) sont faiblement identifiables : ne les interprète pas, seules les
  prévisions de Y ont un sens. Le test HMM contre PMM exige X et Y. Si les paramètres viennent de pmm_fit en
  mle_y_only, appelle pmm_filter et pmm_forecast avec params_from_y_only=true, et ne commente pas X.
- Prévoir une série continue (Y seul, trous permis) → pmm_fit (mle_y_only) puis pmm_forecast, et non pmc_forecast.
- Démarche type « quel modèle pour mes données ? » : pmm_normality_check → (si X disponible)
  pmm_lrt_hmm_vs_pmm puis pmm_fit et pmm_diagnostics → (sinon) pmm_fit en mle_y_only puis pmm_forecast.
"""

CITATION = """\
# Citer pmmforecast

Article (à citer en priorité) :

    M. Escudier, I. Abdelkefi, C. Fernandes, W. Pieczynski.
    Forecasting with Pairwise Gaussian Markov Models.
    8th IEEE Int. Conf. on Mathematics and Computers in Sciences and Industry (CMCSI 2023), Athens, Greece.
    doi:10.1109/MCSI60294.2023.00009 · HAL hal-04450999 · arXiv 2402.07532

```bibtex
@inproceedings{Escudier2023PMMforecast,
  author    = {Escudier, Marc and Abdelkefi, Ikram and Fernandes, Cl{\\'e}ment and Pieczynski, Wojciech},
  title     = {Forecasting with Pairwise Gaussian Markov Models},
  booktitle = {8th IEEE International Conference on Mathematics and Computers in Sciences and Industry (CMCSI)},
  year      = {2023},
  address   = {Athens, Greece},
  doi       = {10.1109/MCSI60294.2023.00009}
}
```

Fondement des chaînes couples : W. Pieczynski, Pairwise Markov chains, IEEE TPAMI 25(5), 2003,
doi:10.1109/TPAMI.2003.1195998.
"""


def available() -> tuple[bool, str]:
    try:
        md.distribution(DISTRIBUTION)
    except md.PackageNotFoundError:
        return False, "pmmforecast n'est pas installé (pas encore publié sur PyPI : installer depuis les sources)."
    try:
        from pmmforecast.analysis import TheoreticalMSE  # noqa: F401
        from pmmforecast.inference import PMMFilter1D  # noqa: F401
    except ImportError as exc:
        return False, (
            f"pmmforecast {md.version(DISTRIBUTION)} est installé mais inutilisable ({exc}). "
            "Il faut pmmforecast ≥ 0.25, dont le paquet s'importe sous le nom `pmmforecast` (et non plus `prg`)."
        )
    return True, ""


def _repo_file(*parts: str) -> Path | None:
    """Fichier du dépôt pmmforecast, si celui-ci est installé depuis les sources (mode éditable)."""
    try:
        import pmmforecast

        p = Path(pmmforecast.__file__).resolve().parents[1].joinpath(*parts)
        return p if p.exists() else None
    except Exception:
        return None


def _doc(*parts: str, metadata_fallback: bool = False) -> str:
    p = _repo_file(*parts)
    if p is not None:
        return p.read_text(encoding="utf-8")
    if metadata_fallback:
        desc = md.metadata(DISTRIBUTION).get_payload() or md.metadata(DISTRIBUTION).get("Description")
        if desc:
            return str(desc)
    return f"({'/'.join(parts)} indisponible : pmmforecast n'est pas installé depuis ses sources.)"


def register(mcp: MCPServer) -> None:
    from . import core


    @mcp.tool(title="Modèles PMM de référence")
    @explain
    def pmm_reference_models() -> dict[str, Any]:
        """Liste les tuples (a, b, c, d, e) canoniques de pmmforecast (article §1, HMM strict, etc.) et leur justification."""
        return core.reference_models()


    @mcp.tool(title="Vérifier un modèle PMM")
    @explain
    def pmm_check_model(a: P, b: P, c: P, d: P, e: P) -> dict[str, Any]:
        """Vérifie qu'un tuple (a,b,c,d,e) définit un PMM valide. Renvoie la matrice de transition A, la covariance
        du bruit, le rayon spectral, si c'est un HMM, et la projection HMM (c=ab², d=e=ab)."""
        return core.check_model(a, b, c, d, e)


    @mcp.tool(title="Simuler un PMM")
    @explain
    def pmm_simulate(
        a: P, b: P, c: P, d: P, e: P,
        n_samples: Annotated[int, Field(ge=2, le=5_000_000)] = 500,
        seed: int | None = 0,
    ) -> dict[str, Any]:
        """Simule une trajectoire (X_n, Y_n) d'un PMM. Écrit un CSV (colonnes x, y) et renvoie son chemin,
        les covariances empiriques et, si la série est courte, les valeurs."""
        return core.simulate(a, b, c, d, e, n_samples, seed)


    @mcp.tool(title="Estimer un PMM")
    @explain
    def pmm_fit(
        y: Series = None,
        y_path: SeriesPath = None,
        y_column: Column = None,
        x: Series = None,
        x_path: SeriesPath = None,
        x_column: Column = None,
        method: Annotated[str, Field(description="'auto', 'moments', 'mle' (X et Y requis) ou 'mle_y_only' (Y seul, tolère les trous).")] = "auto",
        n_restarts: Annotated[int, Field(ge=1, le=50, description="Redémarrages pour mle_y_only.")] = 5,
        alpha: float = 0.05,
    ) -> dict[str, Any]:
        """Estime (a,b,c,d,e) à partir des données. Avec X et Y : maximum de vraisemblance joint, erreurs standard
        et intervalles de confiance. Avec Y seul : vraisemblance de Kalman (identifiabilité faible, voir le résultat)."""
        return core.fit(y, y_path, y_column, x, x_path, x_column, method, n_restarts, alpha)


    @mcp.tool(title="Test HMM contre PMM")
    @explain
    def pmm_lrt_hmm_vs_pmm(
        x: Series = None,
        y: Series = None,
        x_path: SeriesPath = None,
        y_path: SeriesPath = None,
        x_column: Column = None,
        y_column: Column = None,
        n_bootstrap: Annotated[int, Field(ge=0, le=2000, description="0 = p-valeur χ² seule ; ≥ 200 conseillé si la série est courte (plus lent).")] = 0,
        alpha: float = 0.05,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Test du rapport de vraisemblance : H0 = HMM classique contre H1 = chaîne de Markov couple (PMM).
        Exige X et Y observés. Renvoie la statistique, la p-valeur (χ²(3) et, en option, bootstrap), AIC/BIC et la décision."""
        return core.lrt_hmm_vs_pmm(x, y, x_path, y_path, x_column, y_column, n_bootstrap, alpha, seed)


    @mcp.tool(title="Diagnostics d'adéquation")
    @explain
    def pmm_diagnostics(
        a: P, b: P, c: P, d: P, e: P,
        x: Series = None,
        y: Series = None,
        x_path: SeriesPath = None,
        y_path: SeriesPath = None,
        x_column: Column = None,
        y_column: Column = None,
        n_lags: int = 10,
        alpha: float = 0.05,
    ) -> dict[str, Any]:
        """Diagnostics d'un PMM ajusté sur (X, Y) : Ljung-Box (autocorrélation) et Jarque-Bera (normalité) des innovations blanchies."""
        return core.diagnostics(a, b, c, d, e, x, y, x_path, y_path, x_column, y_column, n_lags, alpha)


    @mcp.tool(title="Contrôle de normalité d'une série")
    @explain
    def pmm_normality_check(
        y: Series = None, y_path: SeriesPath = None, y_column: Column = None, n_lags: int = 10, alpha: float = 0.05
    ) -> dict[str, Any]:
        """Premier examen d'une série seule : asymétrie, kurtosis, Jarque-Bera, Ljung-Box, autocorrélation à l'ordre 1.
        Sert à juger si un modèle gaussien (PMM) est raisonnable, ou s'il faut des copules (awesomePMC)."""
        return core.normality_check(y, y_path, y_column, n_lags, alpha)


    @mcp.tool(title="Filtrer une série")
    @explain
    def pmm_filter(
        a: P, b: P, c: P, d: P, e: P, y: Series = None, y_path: SeriesPath = None, y_column: Column = None,
        params_from_y_only: Annotated[bool, Field(description="true si (a,b,c,d,e) viennent de pmm_fit en mle_y_only : X n'est alors pas renvoyé (non interprétable).")] = False,
    ) -> dict[str, Any]:
        """Filtre bayésien exact E[X_n | Y_1..n] et Var[X_n | Y_1..n] pour un PMM donné. Gère les valeurs manquantes
        (null) et renvoie leur prédiction. Écrit un CSV."""
        return core.filter_series(a, b, c, d, e, y, y_path, y_column, params_from_y_only)


    @mcp.tool(title="Prévoir")
    @explain
    def pmm_forecast(
        a: P, b: P, c: P, d: P, e: P,
        horizon: Annotated[int, Field(ge=1, le=10_000)],
        y: Series = None,
        y_path: SeriesPath = None,
        y_column: Column = None,
        level: Annotated[float, Field(gt=0, lt=1)] = 0.95,
        params_from_y_only: Annotated[bool, Field(description="true si (a,b,c,d,e) viennent de pmm_fit en mle_y_only : X n'est alors pas renvoyé (non interprétable).")] = False,
    ) -> dict[str, Any]:
        """Prévision à 1..horizon pas de Y (à l'échelle d'origine) et de X, avec intervalles de prévision gaussiens.
        Tolère des valeurs manquantes dans l'historique."""
        return core.forecast(a, b, c, d, e, horizon, y, y_path, y_column, level, params_from_y_only)


    @mcp.tool(title="MSE théorique")
    @explain
    def pmm_theoretical_mse(
        a: P, b: P, c: P, d: P, e: P,
        n_samples: int = 80,
        start_predict_index: int = 40,
        compare_with_hmm: bool = True,
    ) -> dict[str, Any]:
        """MSE théorique exacte (forme fermée, éq. 18–24 de l'article) du filtre puis du prédicteur PMM, et surcoût
        d'un filtre HMM mal spécifié (projection c=ab², d=e=ab). Aucune simulation."""
        return core.theoretical_mse(a, b, c, d, e, n_samples, start_predict_index, compare_with_hmm)


    @mcp.tool(title="Reproduire la Table 1 de l'article")
    @explain
    def pmm_reproduce_table1(
        n_exp: Annotated[int, Field(ge=0, le=100_000, description="Expériences Monte-Carlo (0 = forme fermée seule). ~5 000 ≈ 12 s.")] = 1000,
        seed0: int = 0,
    ) -> dict[str, Any]:
        """Reproduit la Table 1 de l'article IEEE CMCSI 2023 (MSE de prédiction HMM 0,817 contre PMM 0,575),
        en forme fermée et par Monte-Carlo."""
        return core.reproduce_table1(n_exp, seed0)

    # ---------------------------------------------------------------- prompts



    @mcp.prompt(title="Choisir un modèle pour mes données")
    def choisir_modele(description_donnees: str) -> str:
        """Démarche guidée pour choisir entre HMM et PMM (et orienter hors champ)."""
        return (
            f"Voici mes données : {description_donnees}\n\n"
            "Aide-moi à choisir un modèle markovien. Procède ainsi : (1) vérifie le champ d'application "
            "(1D, gaussien, sans sauts ; sinon oriente vers la bonne bibliothèque) ; (2) pmm_normality_check ; "
            "(3) si X est observé, pmm_lrt_hmm_vs_pmm, puis pmm_fit et pmm_diagnostics ; sinon pmm_fit en mle_y_only ; "
            "(4) conclus en rappelant les hypothèses et en citant l'article."
        )


    @mcp.prompt(title="Reproduire l'article CMCSI 2023")
    def reproduire_article() -> str:
        """Reproduit et commente la Table 1 de l'article."""
        return (
            "Reproduis la Table 1 de l'article « Forecasting with Pairwise Gaussian Markov Models » (CMCSI 2023) "
            "avec pmm_reproduce_table1, compare aux valeurs publiées, explique l'écart Monte-Carlo par l'erreur "
            "standard, puis explique en quelques phrases pourquoi le prédicteur PMM fait mieux que le HMM."
        )
    # ---------------------------------------------------------------- ressources

    @mcp.resource("markov://pmmforecast/readme", title="README de pmmforecast", mime_type="text/markdown")
    def res_readme() -> str:
        """README complet de pmmforecast : fonctionnalités, API, tutoriels, limites."""
        return _doc("README.md", metadata_fallback=True)

    @mcp.resource("markov://pmmforecast/notation", title="Notations du PMM", mime_type="text/markdown")
    def res_notation() -> str:
        """Notations mathématiques utilisées par pmmforecast et l'article."""
        return _doc("docs", "notation.md")

    @mcp.resource("markov://pmmforecast/changelog", title="CHANGELOG de pmmforecast", mime_type="text/markdown")
    def res_changelog() -> str:
        """Historique des versions de pmmforecast."""
        return _doc("CHANGELOG.md")

    @mcp.resource("markov://pmmforecast/citation", title="Citer pmmforecast", mime_type="text/markdown")
    def res_citation() -> str:
        """Référence de l'article, BibTeX et DOI."""
        return CITATION
