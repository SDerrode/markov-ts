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

ModelName = Annotated[str | None, Field(description="Nom d'un modèle de la bibliothèque (voir pkf_list_models).")]
Linear = Annotated[
    dict[str, Any] | None,
    Field(description="Modèle linéaire couple personnalisé : {A: matrice dz×dz, Q: covariance du bruit dz×dz, dim_x, dim_y}, avec dz = dim_x + dim_y."),
]
Matrix = Annotated[list[list[float]], Field(description="Matrice (liste de lignes).")]


def available() -> tuple[bool, str]:
    try:
        md.distribution(DISTRIBUTION)
    except md.PackageNotFoundError:
        return False, "awesomepkf n'est pas installé."
    try:
        from prg import Linear_PKF  # noqa: F401
        from prg.classes.linear_pks import Linear_PKS  # noqa: F401
    except ImportError as exc:
        return False, (
            f"awesomepkf est installé mais son paquet `prg` est inutilisable ({exc}). "
            "Une ancienne version de pmmforecast (< 0.25), qui installe aussi un paquet `prg`, le masque peut-être."
        )
    return True, ""


def register(mcp: MCPServer) -> None:
    from . import core

    @mcp.tool(title="Modèles PKF disponibles")
    @explain
    def pkf_list_models() -> dict[str, Any]:
        """Liste les modèles couples linéaires et non linéaires de la bibliothèque, les filtres et les jeux de points sigma."""
        return core.list_models()

    @mcp.tool(title="Simuler un modèle couple")
    @explain
    def pkf_simulate(
        model: ModelName = None, linear: Linear = None,
        N: Annotated[int, Field(ge=2, le=200_000)] = 500, seed: int = 0,
    ) -> dict[str, Any]:
        """Simule (X_n, Y_n) d'un modèle couple. Écrit un CSV (colonnes x1.., y1..)."""
        return core.simulate(model, linear, N, seed)

    @mcp.tool(title="Comparer les filtres couples")
    @explain
    def pkf_compare_filters(
        model: ModelName = None, linear: Linear = None,
        N: Annotated[int, Field(ge=10, le=50_000)] = 500, seed: int = 0,
        filters: Annotated[list[str] | None, Field(description="Parmi epkf, upkf, ppf, ukf, pf (modèles non linéaires). Ignoré pour un modèle linéaire (PKF).")] = None,
        sigma_set: Annotated[str, Field(description="Jeu de points sigma pour UPKF/UKF : wan2000, cpkf, lerner2002, ito2000.")] = "wan2000",
        n_particles: Annotated[int, Field(ge=10, le=10_000)] = 300,
        n_seeds: Annotated[int, Field(ge=1, le=50, description="Nombre de simulations (graines seed, seed+1, …) sur lesquelles moyenner ; ≥ 5 pour recommander une méthode.")] = 5,
    ) -> dict[str, Any]:
        """Simule le modèle sur n_seeds graines puis compare les filtres : MSE et RMSE moyennes sur l'état caché,
        écart-type entre graines, nombre de graines où chaque filtre est le meilleur, NEES (cohérence), temps de
        calcul. Un échec numérique d'un filtre est rapporté sans interrompre la comparaison."""
        return core.compare_filters(model, linear, N, seed, filters, sigma_set, n_particles, n_seeds)

    @mcp.tool(title="Lisser (six lisseurs linéaires)")
    @explain
    def pkf_smooth(
        model: ModelName = None, linear: Linear = None,
        N: Annotated[int, Field(ge=10, le=50_000)] = 500, seed: int = 0,
        methods: Annotated[list[str] | None, Field(description="Parmi RTS, BF, MBF, MF, DWY, VAR (tous par défaut).")] = None,
    ) -> dict[str, Any]:
        """Lissage hors ligne d'un modèle couple linéaire : MSE du filtre contre celle des lisseurs, gain du lissage et
        écart entre les variantes (équivalentes en théorie)."""
        return core.smooth(model, linear, N, seed, methods)

    @mcp.tool(title="Reproduire l'article TSP (filtres non linéaires)")
    @explain
    def pkf_reproduce_tsp(
        experience: Annotated[str, Field(description="'illustration' (Tables III et V, graine 42, puis MSE sur n_seeds graines), 'multiplicatif' (bruit multiplicatif, Table IV et Fig. 2) ou 'retroaction' (couplage b, Fig. 3).")] = "illustration",
        n_seeds: Annotated[int, Field(ge=1, le=30, description="Graines par point (30 dans l'article ; ≈ 30 à 40 s par expérience avec 30).")] = 30,
    ) -> dict[str, Any]:
        """Reproduit la section « Simulation Results » de l'article soumis à IEEE TSP (extensions non linéaires du
        filtre de Kalman couple) : EPKF, UPKF, PPF et filtres classiques sur modèle augmenté ou mal spécifié ; MSE,
        MAE, NEES, NIS, figure."""
        return core.reproduce_tsp(experience, n_seeds)

    @mcp.tool(title="Reproduire la lettre SPL (six lisseurs)")
    @explain
    def pkf_reproduce_spl(
        regime: Annotated[str, Field(description="'D' (loi a priori large), 'S' (bruit d'état évanescent), 'C' (bruits très corrélés) ou 'U' (pôles proches du cercle unité).")] = "D",
        points: Annotated[str, Field(description="'texte' (valeurs commentées dans la lettre, ≈ 30 s par valeur) ou 'balayage' (les 6 valeurs du régime ; avec n_seeds=1).")] = "texte",
        valeurs: Annotated[list[float] | None, Field(description="Valeurs précises du paramètre, prises dans la grille de la lettre (remplace « points »).")] = None,
        n_seeds: Annotated[int, Field(ge=1, le=3, description="Enregistrements par modèle (3 dans la lettre ; seules les erreurs sur la moyenne en dépendent).")] = 3,
        n_modeles: Annotated[int, Field(ge=1, le=20, description="Modèles par générateur et par q (20 dans la lettre, soit 80 modèles).")] = 20,
        famille: Annotated[str, Field(description="'couple' (modèles couples de la lettre, par défaut) ou 'classique' (modèles y = Hx + v du paragraphe « Classical models »).")] = "couple",
    ) -> dict[str, Any]:
        """Reproduit l'expérience de la lettre soumise à IEEE SPL (six lisseurs pour chaînes couples gaussiennes) :
        RTS, BF, MBF, 2F, DWY et VAR comparés à une référence exacte à 60 chiffres sur 80 modèles aléatoires, dans un
        régime de stress ; abandons, covariances indéfinies, erreurs de covariance et de moyenne, figure."""
        return core.reproduce_spl(regime, points, valeurs, n_seeds, n_modeles, famille)

    @mcp.tool(title="Lisseurs non linéaires")
    @explain
    def pkf_smooth_nonlinear(
        model: ModelName = None, linear: Linear = None,
        N: Annotated[int, Field(ge=10, le=20_000)] = 300, seed: int = 0,
        smoothers: Annotated[list[str] | None, Field(description="Parmi epks, upks, pps, uks (uks : modèles non couples seulement). Par défaut, tous ceux qui s'appliquent.")] = None,
        sigma_set: Annotated[str, Field(description="Jeu de points sigma (voir pkf_list_models).")] = "wan2000",
        n_particles: Annotated[int, Field(ge=10, le=5000, description="Particules du lisseur PPS (coût en N × n_particles²).")] = 200,
        n_seeds: Annotated[int, Field(ge=1, le=50, description="Nombre de simulations (graines seed, seed+1, …) sur lesquelles moyenner ; ≥ 5 pour recommander une méthode.")] = 5,
    ) -> dict[str, Any]:
        """Lissage hors ligne d'un modèle couple non linéaire simulé : compare EPKS, UPKS, le lisseur particulaire
        PPS (et UKS sur un modèle non couple) par la MSE du filtre et du lisseur, le gain du lissage et le temps.
        Un lissage qui dégrade l'estimation est signalé, un échec numérique aussi."""
        return core.smooth_nonlinear(model, linear, N, seed, smoothers, sigma_set, n_particles, n_seeds)


    @mcp.tool(title="Test de rétroaction de la mesure")
    @explain
    def pkf_backaction_test(
        A: Annotated[list[list[float]], Field(description="Matrice A (dz×dz) donnant A_xx et A_yx ; ses blocs A_xy et A_yy sont ignorés (appris).")],
        Q: Matrix,
        dim_x: int,
        dim_y: int,
        y: Annotated[list[float] | None, Field(description="Observations scalaires (dim_y = 1).")] = None,
        y_path: Annotated[str | None, Field(description="CSV avec des colonnes y1..")] = None,
        simulate_from_A: Annotated[list[list[float]] | None, Field(description="Pour un essai : matrice A vraie depuis laquelle simuler les données.")] = None,
        N: Annotated[int, Field(ge=50, le=50_000)] = 1000,
        seed: int = 0,
        max_iter: Annotated[int, Field(ge=10, le=2000)] = 200,
    ) -> dict[str, Any]:
        """Test du rapport de vraisemblance H0 : A_xy = 0 (l'observation n'agit pas sur l'état suivant), contre un
        modèle couple où A_xy est libre. A_yy (mémoire de l'observation) est appris dans les deux cas par EM partiel."""
        return core.backaction_test(A, Q, dim_x, dim_y, y, y_path, simulate_from_A, N, seed, max_iter)

    @mcp.tool(title="Filtrer des observations (PKF)")
    @explain
    def pkf_filter(
        model: ModelName = None, linear: Linear = None,
        y: Annotated[list[float | None] | None, Field(description="Observations scalaires (null = manquant).")] = None,
        y_path: Annotated[str | None, Field(description="Fichier .csv/.npy de la série.")] = None,
        y_column: Column = None,
        filter: Annotated[str, Field(description="'auto' (pkf si linéaire, upkf sinon), pkf, epkf, upkf, ppf.")] = "auto",
        sigma_set: str = "wan2000",
        n_particles: Annotated[int, Field(ge=10, le=10_000)] = 300,
    ) -> dict[str, Any]:
        """Filtre une série d'observations réelles (dim_y = 1) avec un modèle couple : E[X_n | Y_1..n]. Écrit un CSV."""
        return core.filter_observations(model, linear, y, y_path, y_column, filter, sigma_set, n_particles)

    @mcp.resource("markov://awesomepkf/readme", title="README de awesomePKF", mime_type="text/markdown")
    def pkf_readme() -> str:
        """README complet de awesomePKF : modèles, hypothèses, algorithmes, limites (source des explications)."""
        return package_readme(DISTRIBUTION)

    @mcp.resource("markov://awesomepkf/citation", title="Citer awesomePKF", mime_type="text/markdown")
    def pkf_citation() -> str:
        """Référence de l'article (HAL), travaux en préparation et DOI du logiciel."""
        return CITATION
