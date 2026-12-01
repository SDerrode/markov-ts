"""Backend awesomeTMC : chaînes de Markov triplets, filtrage exact rapide des systèmes gaussiens à sauts."""

from __future__ import annotations

import importlib.metadata as md
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import Field

from ...tooling import explain, package_readme

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

NAME = "awesometmc"
DISTRIBUTION = "awesometmc"
EXTRA = "tmc"
SUMMARY = "Chaînes triplets, systèmes gaussiens à sauts : filtre exact rapide (contrainte AB), exactitude d'IMM et de GPB2"

INSTRUCTIONS = """\
[awesomeTMC — outils tmc_*] Systèmes gaussiens à sauts (régime markovien caché + chaîne couple (X, Y)).
- Le filtre exact en temps linéaire n'existe que sous la contrainte AB (modèles CGOMSM2) : vérifie-la avec
  tmc_describe_model avant de parler d'exactitude. Hors AB, le filtre optimal a un coût exponentiel.
  Définition exacte : pour chaque régime k, A_k = Δ_k Σ_V,k⁻¹ C_k et B_k = Δ_k Σ_V,k⁻¹ D_k. N'en donne pas
  d'autre formulation ; pour le reste de la théorie, lis markov://awesometmc/readme.
- Le DOI Zenodo (10.5281/zenodo.23081190) est celui du LOGICIEL ; l'article n'a pas encore de DOI.
- « IMM / GPB2 sont-ils exacts sur ce modèle ? » → tmc_describe_model (domaines d'exactitude), puis
  tmc_compare_filters (écart au filtre exact, MSE, temps).
- L'oracle connaît les vrais régimes : c'est une borne inférieure, jamais un filtre utilisable.
- Reproduire l'article TAC → tmc_reproduce_tac (sections V-A à V-C), PUIS lis la section des résultats du manuscrit
  (doc_search puis doc_read, voir « comparer_avec ») et compare valeur par valeur, en citant les valeurs lues.
  N'affirme jamais que les valeurs coïncident sans les avoir lues : si le manuscrit n'est pas accessible, dis que
  la comparaison n'a pas pu être faite. La section V-D n'est pas couverte.
- Le second article (exactitude d'IMM et de GPB2) est en préparation : présente ses résultats comme non publiés.
"""

CITATION = """\
# Citer awesomeTMC

Article principal (soumis à IEEE Transactions on Automatic Control, 2026, en cours d'évaluation) :

    S. Derrode, C. Fernandes, U. Hubert-Almuzara, F. Lehmann, W. Pieczynski.
    On a New Family of Models for Exact Fast Filtering in Gaussian Markov Switching Systems.

Second article (en préparation, 2026) :

    F. Lehmann, S. Derrode. When Are the IMM and GPB2 Filters Exact?
    A Complete Characterization in Pairwise Markov Switching Models.

Logiciel : awesomeTMC, Zenodo, DOI concept 10.5281/zenodo.23081190 · https://pypi.org/project/awesometmc/

Aucun DOI d'article n'est encore attribué : citer l'article comme « soumis à IEEE TAC » et le DOI logiciel.
"""

ModelName = Annotated[str | None, Field(description="Nom d'un modèle (voir tmc_list_models), par ex. 'M1' ou 'model_gss_K2_q1_s1'.")]
Custom = Annotated[
    dict[str, Any] | None,
    Field(description="Modèle personnalisé : {K, q, s, P, C_list, D_list, Sigma_U_list, Delta_list, Sigma_V_list} "
          "(listes de K matrices) ; A_list et B_list en option, sinon déduits par la contrainte AB."),
]


def available() -> tuple[bool, str]:
    try:
        md.distribution(DISTRIBUTION)
    except md.PackageNotFoundError:
        return False, "awesometmc n'est pas installé (il exige Python ≥ 3.14)."
    try:
        from awesometmc.filter import GSSFilter  # noqa: F401
    except ImportError as exc:
        return False, f"awesometmc est installé mais inutilisable ({exc})."
    return True, ""


def register(mcp: MCPServer) -> None:
    from . import core

    @mcp.tool(title="Modèles TMC disponibles")
    @explain
    def tmc_list_models() -> dict[str, Any]:
        """Liste les modèles de systèmes à sauts fournis : modèles M1–M3 de l'article et préréglages de la bibliothèque."""
        return core.list_models()

    @mcp.tool(title="Décrire un modèle à sauts")
    @explain
    def tmc_describe_model(model: ModelName = None, custom: Custom = None) -> dict[str, Any]:
        """Dimensions, matrice de transition des régimes, contrainte AB (filtre exact rapide disponible ?) et
        domaines d'exactitude des filtres IMM et GPB2 pour un modèle."""
        return core.describe_model(model, custom)

    @mcp.tool(title="Simuler un système à sauts")
    @explain
    def tmc_simulate(
        model: ModelName = None, custom: Custom = None,
        N: Annotated[int, Field(ge=2, le=1_000_000)] = 1000, seed: int | None = 0,
    ) -> dict[str, Any]:
        """Simule (R_n, X_n, Y_n) et écrit un CSV (colonnes r, x1.., y1..)."""
        return core.simulate(model, custom, N, seed)

    @mcp.tool(title="Comparer les filtres à sauts")
    @explain
    def tmc_compare_filters(
        model: ModelName = None, custom: Custom = None,
        N: Annotated[int, Field(ge=10, le=100_000)] = 1000, seed: int = 0,
        methods: Annotated[list[str] | None, Field(description="Parmi exact, gpb2, imm, rbpf, kalman, oracle. Par défaut : tous sauf rbpf.")] = None,
        n_particles: Annotated[int, Field(ge=10, le=5000)] = 200,
        n_seeds: Annotated[int, Field(ge=1, le=50, description="Nombre de simulations (graines seed, seed+1, …) sur lesquelles moyenner ; ≥ 5 pour classer des filtres approchés.")] = 5,
    ) -> dict[str, Any]:
        """Simule le modèle sur n_seeds graines puis compare les filtres : MSE moyenne sur X et écart-type entre
        graines, taux d'erreur sur le régime, temps de calcul et écart maximal au filtre exact (un filtre approché
        est exact sur le modèle si cet écart est nul à la précision machine)."""
        return core.compare_filters(model, custom, N, seed, methods, n_particles, n_seeds)

    @mcp.tool(title="Reproduire l'article TAC (section V)")
    @explain
    def tmc_reproduce_tac(
        famille: Annotated[str, Field(description="'M' (autorégression conditionnelle γ), 'N' (influence de Y_n, facteur r) ou 'toutes'.")] = "toutes",
        points: Annotated[str, Field(description="'tous' (toute la grille, ≈ 15 s) ou 'extremites' (deux points par famille, Fig. 4(c)).")] = "tous",
    ) -> dict[str, Any]:
        """Reproduit les sections V-A à V-C (Fig. 4) de l'article soumis à IEEE TAC : un THGMSM stationnaire G est
        approché par un CGOMSM1 et par un CGOMSM2 ; erreurs quadratiques exactes (quadrature, sans simulation),
        100Δ et sa décomposition en termes de régression, de poids et d'interaction."""
        return core.reproduce_tac(famille, points)

    @mcp.tool(title="Filtrer des observations")
    @explain
    def tmc_filter(
        model: ModelName = None, custom: Custom = None,
        y: Annotated[list[list[float]] | None, Field(description="Observations : liste de N vecteurs de dimension s.")] = None,
        y_path: Annotated[str | None, Field(description="CSV avec des colonnes y1..ys.")] = None,
        method: Annotated[str, Field(description="'auto' (exact si AB, sinon gpb2), exact, gpb2, imm, rbpf, kalman.")] = "auto",
    ) -> dict[str, Any]:
        """Filtre des observations réelles : E[X_n | Y_1..n] et probabilités des régimes. Écrit un CSV."""
        return core.filter_data(model, custom, y, y_path, method)

    @mcp.resource("markov://awesometmc/readme", title="README de awesomeTMC", mime_type="text/markdown")
    def tmc_readme() -> str:
        """README complet de awesomeTMC : modèles, hypothèses, algorithmes, limites (source des explications)."""
        return package_readme(DISTRIBUTION)

    @mcp.resource("markov://awesometmc/citation", title="Citer awesomeTMC", mime_type="text/markdown")
    def tmc_citation() -> str:
        """Références des articles et DOI du logiciel."""
        return CITATION
