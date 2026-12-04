"""Backend awesomePKF : filtres et lisseurs de Kalman couples (pairwise), linéaires et non linéaires."""

from __future__ import annotations

import importlib.metadata as md
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import Field

from ...tooling import Column, explain, package_readme

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

NAME = "awesomepkf"
DISTRIBUTION = "awesomepkf"
EXTRA = "pkf"
SUMMARY = "Chaînes couples gaussiennes multivariées : PKF, EPKF, UPKF, PPF, six lisseurs, EM partiel, test de rétroaction"

INSTRUCTIONS = """\
[awesomePKF — outils pkf_*] Modèles couples Z=(X,Y) multivariés, linéaires (PKF exact) ou non linéaires
(EPKF, UPKF, PPF : approximations).
- Comparer des filtres non linéaires → pkf_compare_filters ; un seul tirage ne suffit pas pour conclure :
  répète sur plusieurs graines avant d'affirmer qu'un filtre est meilleur. Un filtre peut échouer
  numériquement (champ « echec ») : rapporte-le tel quel.
- Lisseurs linéaires (RTS, BF, MBF, MF, DWY, VAR) → pkf_smooth ; ils sont équivalents en arithmétique exacte, mais
  pas numériquement dans les régimes difficiles (loi a priori large, bruit d'état évanescent, bruits très corrélés,
  pôles proches du cercle unité) : voir la lettre SPL.
- Reproduire les simulations de l'article TSP (filtres couples non linéaires) → pkf_reproduce_tsp, une expérience
  par appel (illustration, multiplicatif, retroaction), PUIS lis la section « Simulation Results » du manuscrit
  (doc_search puis doc_read) et compare valeur par valeur. Mêmes règles que pour SPL ci-dessous.
- Reproduire la lettre SPL (six lisseurs contre une référence exacte) → pkf_reproduce_spl, un régime par appel
  (D, S, C, U) ; famille='classique' pour les modèles y = Hx + v (paragraphe « Classical models »). PUIS lis
  la section « Accuracy against an exact reference » du manuscrit (doc_search puis doc_read,
  voir « comparer_avec ») et compare valeur par valeur en citant les valeurs lues. N'affirme jamais que les valeurs
  coïncident sans les avoir lues. Les erreurs d'arrondi dépendent de l'environnement (champ « lecture ») : distingue
  un écart d'arrondi attendu d'une conclusion différente.
- Lissage d'un modèle non linéaire → pkf_smooth_nonlinear (EPKS, UPKS, PPS ; UKS pour les modèles non couples).
  Aucun n'est exact : signale les « alerte » (lissage qui dégrade) et les « echec » tels quels.
- « Y a-t-il une rétroaction de la mesure sur l'état ? » → pkf_backaction_test (A_xx, A_yx et Q supposés connus).
- Les articles de cette bibliothèque sont soumis (non publiés) ou en préparation : présente-les comme tels.
"""

CITATION = """\
# Citer awesomePKF

Article de référence (soumis à IEEE Transactions on Signal Processing, en cours d'évaluation ; prépublication HAL) :

    C. Fernandes, Z. Bouyahia, S. Derrode. Nonlinear extensions of the Gaussian pairwise Kalman filter, 2026.
    https://hal.science/hal-05645741

Lisseurs linéaires (soumis à IEEE Signal Processing Letters, en cours d'évaluation) :

    C. Fernandes, Z. Bouyahia, S. Derrode. Six Smoothers for Gaussian Pairwise Markov Chains, and How to
    Choose One, 2026.

En préparation : apprentissage et test de la rétroaction de la mesure (EM partiel, test du rapport de
vraisemblance).

Logiciel : awesomePKF, Zenodo, DOI concept 10.5281/zenodo.23081320 · https://pypi.org/project/awesomepkf/

Fondement : W. Pieczynski, Pairwise Markov chains, IEEE TPAMI 25(5), 2003, doi:10.1109/TPAMI.2003.1195998.
"""

ModelName = Annotated[str | None, Field(description="Modèle de la bibliothèque (pkf_list_models).")]
Linear = Annotated[
    dict[str, Any] | None,
    Field(description="Modèle linéaire à la carte : {A, Q (dz×dz), dim_x, dim_y}, dz = dim_x + dim_y."),
]
Matrix = Annotated[list[list[float]], Field(description="Liste de lignes.")]


def available() -> tuple[bool, str]:
    try:
        md.distribution(DISTRIBUTION)
    except md.PackageNotFoundError:
        return False, "awesomepkf n'est pas installé."
    try:
        from awesomepkf import Linear_PKF  # noqa: F401
        from awesomepkf.classes.linear_pks import Linear_PKS  # noqa: F401
    except ImportError as exc:
        return False, (
            f"awesomepkf est installé mais inutilisable ({exc}). Il faut awesomepkf ≥ 2.18, dont le paquet "
            "s'importe sous le nom `awesomepkf` (et non plus `prg`)."
        )
    return True, ""


def register(mcp: MCPServer) -> None:
    from . import core

    @mcp.tool(title="Modèles PKF disponibles")
    @explain
    def pkf_list_models() -> dict[str, Any]:
        """Modèles couples (linéaires, non linéaires), filtres et jeux de points sigma disponibles."""
        return core.list_models()

    @mcp.tool(title="Simuler un modèle couple")
    @explain
    def pkf_simulate(
        model: ModelName = None, linear: Linear = None,
        N: Annotated[int, Field(ge=2, le=200_000)] = 500, seed: int = 0,
    ) -> dict[str, Any]:
        """Simule (X_n, Y_n) d'un modèle couple ; écrit un CSV (x1.., y1..)."""
        return core.simulate(model, linear, N, seed)

    @mcp.tool(title="Comparer les filtres couples")
    @explain
    def pkf_compare_filters(
        model: ModelName = None, linear: Linear = None,
        N: Annotated[int, Field(ge=10, le=50_000)] = 500, seed: int = 0,
        filters: Annotated[list[str] | None, Field(description="epkf, upkf, ppf, ukf, pf (ignoré si linéaire : PKF).")] = None,
        sigma_set: Annotated[str, Field(description="wan2000, cpkf, lerner2002, ito2000.")] = "wan2000",
        n_particles: Annotated[int, Field(ge=10, le=10_000)] = 300,
        n_seeds: Annotated[int, Field(ge=1, le=50, description="Simulations (graines seed, seed+1…) ; ≥ 5 pour conclure.")] = 5,
    ) -> dict[str, Any]:
        """Compare les filtres sur n_seeds simulations : MSE, RMSE (moyenne, écart-type), victoires par graine,
        NEES, temps ; un échec numérique est rapporté."""
        return core.compare_filters(model, linear, N, seed, filters, sigma_set, n_particles, n_seeds)

    @mcp.tool(title="Lisser (six lisseurs linéaires)")
    @explain
    def pkf_smooth(
        model: ModelName = None, linear: Linear = None,
        N: Annotated[int, Field(ge=10, le=50_000)] = 500, seed: int = 0,
        methods: Annotated[list[str] | None, Field(description="RTS, BF, MBF, MF, DWY, VAR (défaut : tous).")] = None,
    ) -> dict[str, Any]:
        """Lissage d'un modèle couple linéaire : MSE filtre contre lisseurs, gain, écart entre les six variantes."""
        return core.smooth(model, linear, N, seed, methods)

    @mcp.tool(title="Reproduire l'article TSP (filtres non linéaires)")
    @explain
    def pkf_reproduce_tsp(
        experience: Annotated[str, Field(description="illustration (Tables III, V), multiplicatif (Table IV, Fig. 2) ou retroaction (Fig. 3).")] = "illustration",
        n_seeds: Annotated[int, Field(ge=1, le=30, description="Graines par point (30 : ≈ 30-40 s).")] = 30,
    ) -> dict[str, Any]:
        """Reproduit « Simulation Results » de l'article IEEE TSP (filtres de Kalman couples non linéaires) : EPKF,
        UPKF, PPF et filtres classiques ; MSE, MAE, NEES, NIS, figure."""
        return core.reproduce_tsp(experience, n_seeds)

    @mcp.tool(title="Reproduire la lettre SPL (six lisseurs)")
    @explain
    def pkf_reproduce_spl(
        regime: Annotated[str, Field(description="D (a priori large), S (bruit d'état évanescent), C (bruits corrélés), U (pôles près du cercle unité).")] = "D",
        points: Annotated[str, Field(description="texte (valeurs commentées, ≈ 30 s chacune) ou balayage (6 valeurs, avec n_seeds=1).")] = "texte",
        valeurs: Annotated[list[float] | None, Field(description="Valeurs de la grille de la lettre (remplace points).")] = None,
        n_seeds: Annotated[int, Field(ge=1, le=3, description="Enregistrements par modèle.")] = 3,
        n_modeles: Annotated[int, Field(ge=1, le=20, description="Modèles par générateur et par q.")] = 20,
        famille: Annotated[str, Field(description="couple ou classique (y = Hx + v, « Classical models »).")] = "couple",
    ) -> dict[str, Any]:
        """Reproduit la lettre IEEE SPL (six lisseurs couples) : RTS, BF, MBF, 2F, DWY, VAR contre une référence
        exacte, par régime de stress ; abandons, covariances indéfinies, erreurs, figure."""
        return core.reproduce_spl(regime, points, valeurs, n_seeds, n_modeles, famille)

    @mcp.tool(title="Lisseurs non linéaires")
    @explain
    def pkf_smooth_nonlinear(
        model: ModelName = None, linear: Linear = None,
        N: Annotated[int, Field(ge=10, le=20_000)] = 300, seed: int = 0,
        smoothers: Annotated[list[str] | None, Field(description="epks, upks, pps, uks (non couples) ; défaut : ceux qui s'appliquent.")] = None,
        sigma_set: str = "wan2000",
        n_particles: Annotated[int, Field(ge=10, le=5000, description="PPS : coût en N × n_particles².")] = 200,
        n_seeds: Annotated[int, Field(ge=1, le=50, description="Simulations (graines seed, seed+1…) ; ≥ 5 pour conclure.")] = 5,
    ) -> dict[str, Any]:
        """Lissage d'un modèle couple non linéaire simulé : EPKS, UPKS, PPS (UKS si non couple) ; MSE filtre et
        lisseur, gain, temps ; signale lissage dégradant et échecs."""
        return core.smooth_nonlinear(model, linear, N, seed, smoothers, sigma_set, n_particles, n_seeds)


    @mcp.tool(title="Test de rétroaction de la mesure")
    @explain
    def pkf_backaction_test(
        A: Annotated[list[list[float]], Field(description="A (dz×dz) : A_xx, A_yx lus ; A_xy, A_yy appris.")],
        Q: Matrix,
        dim_x: int,
        dim_y: int,
        y: Annotated[list[float] | None, Field(description="Observations (dim_y = 1).")] = None,
        y_path: Annotated[str | None, Field(description="CSV (colonnes y1..).")] = None,
        simulate_from_A: Annotated[list[list[float]] | None, Field(description="Essai : A vraie pour simuler.")] = None,
        N: Annotated[int, Field(ge=50, le=50_000)] = 1000,
        seed: int = 0,
        max_iter: Annotated[int, Field(ge=10, le=2000)] = 200,
    ) -> dict[str, Any]:
        """Test de rétroaction de la mesure : H0 A_xy = 0 contre A_xy libre (rapport de vraisemblance, A_yy appris
        par EM partiel)."""
        return core.backaction_test(A, Q, dim_x, dim_y, y, y_path, simulate_from_A, N, seed, max_iter)

    @mcp.tool(title="Filtrer des observations (PKF)")
    @explain
    def pkf_filter(
        model: ModelName = None, linear: Linear = None,
        y: Annotated[list[float | None] | None, Field(description="Observations scalaires (null = manquant).")] = None,
        y_path: Annotated[str | None, Field(description="Fichier .csv/.npy.")] = None,
        y_column: Column = None,
        filter: Annotated[str, Field(description="auto (pkf si linéaire, sinon upkf), pkf, epkf, upkf, ppf.")] = "auto",
        sigma_set: str = "wan2000",
        n_particles: Annotated[int, Field(ge=10, le=10_000)] = 300,
    ) -> dict[str, Any]:
        """Filtre une série réelle (dim_y = 1) avec un modèle couple : E[X_n|Y_1..n] ; écrit un CSV."""
        return core.filter_observations(model, linear, y, y_path, y_column, filter, sigma_set, n_particles)

    # ---------------------------------------------------------------- prompts

    @mcp.prompt(title="Choisir un filtre ou un lisseur couple")
    def pkf_choisir_filtre(description_probleme: str) -> str:
        """Démarche guidée : filtre ou lisseur couple adapté à un modèle, comparaison sur plusieurs graines."""
        return (
            f"Voici mon problème : {description_probleme}\n\n"
            "Aide-moi à choisir un filtre ou un lisseur de Kalman couple. Procède ainsi : (1) vérifie le champ "
            "(états continus, modèle couple gaussien ; régimes → awesomeTMC, classes discrètes → awesomePMC, série 1D "
            "à prévoir → pmmforecast) ; (2) pkf_list_models pour partir d'un modèle proche, ou un modèle linéaire "
            "à la carte ; (3) modèle linéaire : le PKF est exact, et pkf_smooth compare les six lisseurs ; modèle non "
            "linéaire : pkf_compare_filters (n_seeds ≥ 5), puis pkf_smooth_nonlinear pour le hors ligne ; (4) conclus "
            "sur la moyenne ET l'écart-type entre graines, signale échecs et alertes, rappelle que EPKF, UPKF et PPF "
            "sont des approximations, et cite l'article."
        )

    @mcp.prompt(title="Reproduire l'article TSP (filtres non linéaires)")
    def pkf_reproduire_tsp(experience: str = "illustration") -> str:
        """Reproduit une expérience de la section « Simulation Results » et la compare au manuscrit."""
        return (
            f"Reproduis l'expérience « {experience} » de l'article TSP sur les filtres de Kalman couples non linéaires "
            "avec pkf_reproduce_tsp. Lis ensuite la section « Simulation Results » du manuscrit (doc_search puis "
            "doc_read) et compare valeur par valeur en citant les valeurs lues ; distingue un écart dû aux graines "
            "ou à l'environnement numérique d'une conclusion différente. Rappelle que l'article est soumis."
        )

    @mcp.prompt(title="Reproduire la lettre SPL (six lisseurs)")
    def pkf_reproduire_spl(regime: str = "D") -> str:
        """Reproduit un régime de stress de la lettre SPL et le compare au manuscrit."""
        return (
            f"Reproduis le régime {regime} de la lettre SPL sur les six lisseurs couples avec pkf_reproduce_spl. Lis "
            "ensuite la section « Accuracy against an exact reference » du manuscrit (doc_search puis doc_read) et "
            "compare valeur par valeur en citant les valeurs lues. Les erreurs proches de l'arrondi dépendent de "
            "l'environnement numérique (champ « lecture ») : dis si un écart change la conclusion. Rappelle que la "
            "lettre est soumise."
        )

    @mcp.resource("markov://awesomepkf/readme", title="README de awesomePKF", mime_type="text/markdown")
    def pkf_readme() -> str:
        """README complet de awesomePKF : modèles, hypothèses, algorithmes, limites (source des explications)."""
        return package_readme(DISTRIBUTION)

    @mcp.resource("markov://awesomepkf/citation", title="Citer awesomePKF", mime_type="text/markdown")
    def pkf_citation() -> str:
        """Référence de l'article (HAL), travaux en préparation et DOI du logiciel."""
        return CITATION
