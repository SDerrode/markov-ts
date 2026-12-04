"""Backend awesomePMC : chaînes de Markov couples et cachées à copules (états discrets)."""

from __future__ import annotations

import importlib.metadata as md
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import Field

from ...tooling import explain, package_readme

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

NAME = "awesomepmc"
DISTRIBUTION = "awesomepmc"
EXTRA = "pmc"
SUMMARY = "PMC et HMC à copules, états discrets : simulation, classification MPM, ICE/SEM, sélection de copules, prévision"

INSTRUCTIONS = """\
[awesomePMC — outils pmc_*] Classification de séries en K classes discrètes, observations non gaussiennes.
- Un modèle = un TOML. Partir d'un modèle fourni (pmc_list_models, pmc_get_model), l'adapter si besoin, et le
  passer en model_toml.
- Non supervisé (pas d'étiquettes) → pmc_estimate (ICE par défaut, sélection automatique des copules ;
  fit_margins=true pour choisir aussi les marges, à la GICE), puis pmc_classify avec le modèle estimé.
- Les classes estimées ne sont définies qu'à une permutation près ; le taux d'erreur rapporté en tient compte.
- L'estimation dépend du modèle initial : dans ta réponse, nomme TOUJOURS le modèle initial utilisé et dis que le
  résultat en dépend ; ne présente pas un taux d'erreur obtenu en partant du vrai modèle comme réaliste.
- Images : la bibliothèque sait segmenter des images (parcours de Hilbert), mais l'agent ne l'expose pas encore.
"""

CITATION = """\
# Citer awesomePMC

    S. Derrode, W. Pieczynski. Unsupervised data classification using pairwise Markov chains with automatic
    copulas selection. Computational Statistics & Data Analysis 63 (2013) 81–98. doi:10.1016/j.csda.2013.01.027

    S. Derrode, W. Pieczynski. Unsupervised classification using hidden Markov chain with unknown noise copulas
    and margins. Signal Processing 128 (2016) 8–17. doi:10.1016/j.sigpro.2016.03.008

Logiciel : awesomePMC, Zenodo, DOI concept 10.5281/zenodo.23082922 · https://pypi.org/project/awesomepmc/

Fondements : W. Pieczynski, Pairwise Markov chains, IEEE TPAMI 25(5), 2003, doi:10.1109/TPAMI.2003.1195998 ;
copules dans les chaînes de Markov : N. Brunel, W. Pieczynski, Signal Processing 85 (2005), doi:10.1016/j.sigpro.2005.01.018.
"""

Model = Annotated[str | None, Field(description="Modèle fourni (pmc_list_models) ou chemin .toml.")]
ModelToml = Annotated[str | None, Field(description="Modèle en TOML (au lieu de model).")]
YList = Annotated[list[float | None] | None, Field(description="Observations 1D (null = manquant) ; d > 1 : y_path.")]
YPath = Annotated[str | None, Field(description="CSV (colonne Y ou Y1..Yd).")]
XTrue = Annotated[list[int] | None, Field(description="Vraies classes, pour le taux d'erreur.")]
XPath = Annotated[str | None, Field(description="CSV (colonne X des vraies classes).")]


def available() -> tuple[bool, str]:
    try:
        md.distribution(DISTRIBUTION)
    except md.PackageNotFoundError:
        return False, "awesomepmc n'est pas installé."
    try:
        from pmcprg.pmc import PMCModel, classify, ice  # noqa: F401
    except ImportError as exc:
        return False, f"awesomepmc est installé mais inutilisable ({exc})."
    return True, ""


def register(mcp: MCPServer) -> None:
    from . import core

    @mcp.tool(title="Modèles PMC fournis")
    @explain
    def pmc_list_models() -> dict[str, Any]:
        """Modèles TOML fournis (HMC-IN, HMC-DN, PMC à copules, SP-2016 GICE…)."""
        return core.list_models()

    @mcp.tool(title="Lire un modèle PMC")
    @explain
    def pmc_get_model(model: Annotated[str, Field(description="Nom d'un modèle fourni ou chemin .toml.")]) -> dict[str, Any]:
        """TOML et résumé (variante, marges, copules, loi a priori) d'un modèle."""
        return core.get_model(model)

    @mcp.tool(title="Simuler une chaîne PMC/HMC")
    @explain
    def pmc_simulate(
        model: Model = None, model_toml: ModelToml = None,
        N: Annotated[int, Field(ge=2, le=1_000_000)] = 1000, seed: int | None = 0,
    ) -> dict[str, Any]:
        """Simule classes cachées X_n et observations Y_n ; écrit un CSV (n, X, Y)."""
        return core.simulate(model, model_toml, N, seed)

    @mcp.tool(title="Classer une série (MPM)")
    @explain
    def pmc_classify(
        model: Model = None, model_toml: ModelToml = None,
        y: YList = None, y_path: YPath = None, x_true: XTrue = None, x_path: XPath = None,
    ) -> dict[str, Any]:
        """Classification bayésienne MPM : probabilités a posteriori des classes (trous permis), taux d'erreur si
        x_true."""
        return core.classify(model, model_toml, y, y_path, x_true, x_path)

    @mcp.tool(title="Estimer un modèle PMC (non supervisé)")
    @explain
    def pmc_estimate(
        model: Annotated[str | None, Field(description="Modèle initial (nom ou .toml).")] = None,
        model_toml: Annotated[str | None, Field(description="Modèle initial en TOML.")] = None,
        y: YList = None, y_path: YPath = None,
        algorithm: Annotated[str, Field(description="ice ou sem (Stochastic EM).")] = "ice",
        max_iter: Annotated[int, Field(ge=1, le=500)] = 30,
        fit_margins: Annotated[bool | None, Field(description="Réestimer les marges (et leur famille, à la GICE). Omis : clé fit_margins du TOML, sinon non.")] = None,
        copula_candidates: Annotated[list[str] | None, Field(description="Copules candidates, ex. ['Gauss','GH','Clayton','Frank'].")] = None,
        x_true: XTrue = None, x_path: XPath = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Estimation non supervisée (ICE, SEM) depuis les observations, avec choix des copules (et des marges si
        fit_margins) : modèle TOML, copules retenues, log-vraisemblance."""
        return core.estimate(model, model_toml, y, y_path, algorithm, max_iter, fit_margins, copula_candidates, x_true, x_path, seed)

    @mcp.tool(title="Prévoir avec un modèle PMC")
    @explain
    def pmc_forecast(
        model: Model = None, model_toml: ModelToml = None,
        y: YList = None, y_path: YPath = None,
        horizon: Annotated[int, Field(ge=1, le=1000)] = 5,
    ) -> dict[str, Any]:
        """Prévision à 1..horizon pas : moyenne, écart-type, probabilités des classes (modèle à classes)."""
        return core.forecast(model, model_toml, y, y_path, horizon)

    # ---------------------------------------------------------------- prompts

    @mcp.prompt(title="Classer une série en états cachés")
    def pmc_classer_serie(description_donnees: str) -> str:
        """Démarche guidée : classification non supervisée d'une série en K classes avec un modèle à copules."""
        return (
            f"Voici mes données : {description_donnees}\n\n"
            "Aide-moi à les classer en états cachés discrets. Procède ainsi : (1) vérifie le champ (classes discrètes ; "
            "état continu → awesomePKF ou pmmforecast, régimes d'un état continu → awesomeTMC) ; (2) pmc_list_models "
            "et pmc_get_model pour choisir un modèle initial (nombre de classes, HMC ou PMC, marges) ; (3) pmc_estimate "
            "(ICE, sélection des copules ; fit_margins=true si les marges sont incertaines) ; (4) pmc_classify avec le "
            "modèle estimé, taux d'erreur si les vraies classes sont connues. Conclus en nommant le modèle initial, en "
            "rappelant que le résultat en dépend et que les classes ne sont définies qu'à une permutation près, et "
            "cite l'article."
        )

    @mcp.resource("markov://awesomepmc/readme", title="README de awesomePMC", mime_type="text/markdown")
    def pmc_readme() -> str:
        """README complet de awesomePMC : modèles, hypothèses, algorithmes, limites (source des explications)."""
        return package_readme(DISTRIBUTION)

    @mcp.resource("markov://awesomepmc/citation", title="Citer awesomePMC", mime_type="text/markdown")
    def pmc_citation() -> str:
        """Références des articles (CSDA 2013, Signal Processing 2016) et DOI du logiciel."""
        return CITATION
