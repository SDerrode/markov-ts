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

Model = Annotated[str | None, Field(description="Nom d'un modèle fourni (voir pmc_list_models) ou chemin d'un fichier .toml.")]
ModelToml = Annotated[str | None, Field(description="Texte TOML complet d'un modèle (alternative à 'model').")]
YList = Annotated[list[float | None] | None, Field(description="Observations 1D (null = manquant). Pour d > 1, utiliser y_path.")]
YPath = Annotated[str | None, Field(description="CSV contenant une colonne Y (ou Y1..Yd).")]
XTrue = Annotated[list[int] | None, Field(description="Vraies classes, si connues : le taux d'erreur est alors calculé.")]
XPath = Annotated[str | None, Field(description="CSV contenant une colonne X (vraies classes).")]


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
        """Liste les modèles TOML fournis avec awesomePMC (HMC-IN, HMC-DN, PMC à copules, SP-2016 GICE…)."""
        return core.list_models()

    @mcp.tool(title="Lire un modèle PMC")
    @explain
    def pmc_get_model(model: Annotated[str, Field(description="Nom d'un modèle fourni ou chemin .toml.")]) -> dict[str, Any]:
        """Renvoie le TOML et un résumé (variante, marges, copules, loi a priori) d'un modèle."""
        return core.get_model(model)

    @mcp.tool(title="Simuler une chaîne PMC/HMC")
    @explain
    def pmc_simulate(
        model: Model = None, model_toml: ModelToml = None,
        N: Annotated[int, Field(ge=2, le=1_000_000)] = 1000, seed: int | None = 0,
    ) -> dict[str, Any]:
        """Simule (X_n, Y_n) : classes cachées et observations. Écrit un CSV (colonnes n, X, Y)."""
        return core.simulate(model, model_toml, N, seed)

    @mcp.tool(title="Classer une série (MPM)")
    @explain
    def pmc_classify(
        model: Model = None, model_toml: ModelToml = None,
        y: YList = None, y_path: YPath = None, x_true: XTrue = None, x_path: XPath = None,
    ) -> dict[str, Any]:
        """Classification bayésienne (MPM) d'une série avec un modèle donné. Probabilités a posteriori de chaque
        classe, valeurs manquantes intégrées exactement, et taux d'erreur si les vraies classes sont fournies."""
        return core.classify(model, model_toml, y, y_path, x_true, x_path)

    @mcp.tool(title="Estimer un modèle PMC (non supervisé)")
    @explain
    def pmc_estimate(
        model: Annotated[str | None, Field(description="Modèle initial : nom fourni ou chemin .toml.")] = None,
        model_toml: Annotated[str | None, Field(description="Modèle initial en TOML.")] = None,
        y: YList = None, y_path: YPath = None,
        algorithm: Annotated[str, Field(description="'ice' (Iterative Conditional Estimation) ou 'sem' (Stochastic EM).")] = "ice",
        max_iter: Annotated[int, Field(ge=1, le=500)] = 30,
        fit_margins: Annotated[bool | None, Field(description="Réestimer aussi les marges (et choisir leur famille si le TOML propose des candidates, à la GICE). Si omis : clé fit_margins de la section [ice] (ou [sem]) du TOML, sinon False, c'est-à-dire marges figées aux valeurs initiales. Le résultat l'indique dans 'marges_reestimees'.")] = None,
        copula_candidates: Annotated[list[str] | None, Field(description="Familles de copules candidates, par ex. ['Gauss','GH','Clayton','Frank'].")] = None,
        x_true: XTrue = None, x_path: XPath = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Estimation non supervisée (ICE ou SEM) à partir des seules observations, avec sélection automatique des
        copules (et des marges si fit_margins). Renvoie le modèle estimé en TOML, les copules retenues et la
        trajectoire de la log-vraisemblance."""
        return core.estimate(model, model_toml, y, y_path, algorithm, max_iter, fit_margins, copula_candidates, x_true, x_path, seed)

    @mcp.tool(title="Prévoir avec un modèle PMC")
    @explain
    def pmc_forecast(
        model: Model = None, model_toml: ModelToml = None,
        y: YList = None, y_path: YPath = None,
        horizon: Annotated[int, Field(ge=1, le=1000)] = 5,
    ) -> dict[str, Any]:
        """Prévision à 1..horizon pas : moyenne, écart-type et probabilités des classes futures."""
        return core.forecast(model, model_toml, y, y_path, horizon)

    @mcp.resource("markov://awesomepmc/readme", title="README de awesomePMC", mime_type="text/markdown")
    def pmc_readme() -> str:
        """README complet de awesomePMC : modèles, hypothèses, algorithmes, limites (source des explications)."""
        return package_readme(DISTRIBUTION)

    @mcp.resource("markov://awesomepmc/citation", title="Citer awesomePMC", mime_type="text/markdown")
    def pmc_citation() -> str:
        """Références des articles (CSDA 2013, Signal Processing 2016) et DOI du logiciel."""
        return CITATION
