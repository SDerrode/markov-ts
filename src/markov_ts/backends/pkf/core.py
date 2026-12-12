"""Façade « agent » d'awesomePKF : filtres et lisseurs de Kalman couples, linéaires et non linéaires.

Import ``awesomepkf`` (distribution ``awesomepkf`` ≥ 2.19 ; le paquet s'appelait ``prg`` avant).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ... import figures as fg
from ...common import finish, guarded, load_observations, load_series, save_table, seeds_list, summarize_seeds, to_list
from . import tsp
from .tsp import param_from

LOGGERS = ("awesomepkf",)

PAPER_NL = (
    "C. Fernandes, Z. Bouyahia, S. Derrode. Nonlinear extensions of the Gaussian pairwise Kalman filter. "
    "Soumis à IEEE Transactions on Signal Processing (2026), en cours d'évaluation ; prépublication HAL hal-05645741"
)
PAPER_SPL = (
    "C. Fernandes, Z. Bouyahia, S. Derrode. Six Smoothers for Gaussian Pairwise Markov Chains, and How to Choose One. "
    "Soumis à IEEE Signal Processing Letters (2026), en cours d'évaluation : non publié, pas de DOI d'article."
)
PAPER_BACKACTION = (
    "C. Fernandes, Z. Bouyahia, S. Derrode. Article en préparation sur l'apprentissage et le test de la rétroaction "
    "de la mesure (EM partiel, test du rapport de vraisemblance) : non publié."
)
SOFTWARE = "Logiciel awesomePKF (DOI du logiciel, pas d'un article) : 10.5281/zenodo.23081320"
HYPOTHESES = (
    "Modèle couple (pairwise) : Z_n = (X_n, Y_n) est markovien, Z_{n+1} = A Z_n + B W_n (linéaire gaussien) ou "
    "Z_{n+1} = g(Z_n, W_n) (non linéaire). Contrairement au modèle d'état classique, Y_{n+1} peut dépendre de "
    "Y_n (mémoire de l'observation, bloc A_yy) et X_{n+1} de Y_n (rétroaction de la mesure, bloc A_xy). "
    "EPKF, UPKF et PPF sont des approximations du filtre optimal non linéaire ; PKF est exact dans le cas "
    "linéaire gaussien."
)

NONLINEAR_FILTERS = {
    "epkf": "Extended Pairwise Kalman Filter (linéarisation au premier ordre)",
    "upkf": "Unscented Pairwise Kalman Filter (points sigma)",
    "ppf": "Pairwise Particle Filter",
    "ukf": "Unscented Kalman Filter classique (modèles non couples seulement)",
    "pf": "Filtre particulaire classique (modèles non couples seulement)",
}
SMOOTHERS = ("RTS", "BF", "MBF", "MF", "DWY", "VAR")
NONLINEAR_SMOOTHERS = {
    "epks": "Extended Pairwise Kalman Smoother : EPKF puis passe arrière RTS sur la dynamique linéarisée",
    "upks": "Unscented Pairwise Kalman Smoother : UPKF puis passe arrière RTS, covariances par points sigma",
    "pps": "Pairwise Particle Smoother (FFBSm) : repondération arrière du nuage du PPF, coût O(N·n_p²)",
    "uks": "Unscented Kalman Smoother classique (modèles non couples seulement)",
}
NOTE_NL_SMOOTHING = (
    "Lisseurs non linéaires d'awesomePKF : décrits dans un rapport de travail des auteurs (C. Fernandes, Z. Bouyahia, "
    "S. Derrode), non publié. Les filtres sur lesquels ils reposent sont ceux de l'article soumis à IEEE TSP."
)


# --------------------------------------------------------------------------- modèles


def _from_factory(name: str):
    from awesomepkf.models.linear import ModelFactoryLinear
    from awesomepkf.models.nonlinear import ModelFactoryNonLinear

    for fac, kind in ((ModelFactoryLinear, "lineaire"), (ModelFactoryNonLinear, "non_lineaire")):
        if name in fac.list_models():
            return param_from(fac.create(name), linear=kind == "lineaire"), kind
    raise ValueError(f"Modèle inconnu : {name!r}. Voir pkf_list_models.")


def _custom_linear(A, Q, dim_x: int, dim_y: int):
    from awesomepkf.models.linear._amq import LinearAmQ

    A = np.asarray(A, dtype=float)
    Q = np.asarray(Q, dtype=float)
    dz = dim_x + dim_y
    if A.shape != (dz, dz) or Q.shape != (dz, dz):
        raise ValueError(f"A et Q doivent être des matrices {dz}×{dz} (dim_x + dim_y = {dz}).")
    if np.max(np.abs(np.linalg.eigvals(A))) >= 1:
        raise ValueError("A n'est pas stable (rayon spectral ≥ 1) : le modèle n'est pas stationnaire.")
    Qs = 0.5 * (Q + Q.T)
    eig = np.linalg.eigvalsh(Qs)
    if eig.min() < -1e-12 * max(1.0, np.abs(eig).max()):  # tolérance : une Q singulière valide donne ≈ -1e-18
        raise ValueError("Q n'est pas semi-définie positive.")
    m = LinearAmQ(dim_x, dim_y, A=A, mQ=Qs + 1e-9 * np.eye(dz), mz0=np.zeros((dz, 1)), Pz0=np.eye(dz), pairwiseModel=True)
    return param_from(m, linear=True)


def load_param(model: str | None, linear: dict[str, Any] | None):
    from awesomepkf.utils.exceptions import ParamError

    try:
        if linear is not None:
            try:
                return _custom_linear(linear["A"], linear["Q"], int(linear["dim_x"]), int(linear["dim_y"])), "lineaire", "personnalisé"
            except KeyError as exc:
                raise ValueError(f"Modèle linéaire personnalisé : clé {exc} manquante (attendu : A, Q, dim_x, dim_y).") from exc
        if model is None:
            raise ValueError("Donner un nom de modèle (pkf_list_models) ou un modèle linéaire {A, Q, dim_x, dim_y}.")
        p, kind = _from_factory(model)
        return p, kind, model
    except ParamError as exc:
        raise ValueError(f"Modèle invalide : {exc}") from exc


def list_models() -> dict[str, Any]:
    from awesomepkf.classes.sigma_points_set import SigmaPointsSet
    from awesomepkf.models.linear import ModelFactoryLinear
    from awesomepkf.models.nonlinear import ModelFactoryNonLinear

    return {
        "lineaires": sorted(ModelFactoryLinear.list_models()),
        "non_lineaires": sorted(ModelFactoryNonLinear.list_models()),
        "jeux_de_points_sigma": sorted(SigmaPointsSet.registry),
        "lecture_des_noms": (
            "model_x{dim_x}_y{dim_y}_<nom>_<variante> ; variante 'pairwise' = modèle couple, 'classic' = modèle "
            "d'état classique, 'augmented' = état augmenté."
        ),
        "filtres_non_lineaires": NONLINEAR_FILTERS,
        "lisseurs_lineaires": list(SMOOTHERS),
    }


def _simulate(p, kind: str, N: int, seed: int):
    from awesomepkf import Linear_PKF, NonLinear_EPKF

    sim = list((Linear_PKF if kind == "lineaire" else NonLinear_EPKF)(p, sKey=seed).simulate_N_data(N))
    X = np.vstack([np.asarray(s[1]).ravel() for s in sim])
    Y = np.vstack([np.asarray(s[2]).ravel() for s in sim])
    return sim, X, Y


def simulate(model: str | None = None, linear: dict[str, Any] | None = None, N: int = 500, seed: int = 0) -> dict[str, Any]:
    if not 2 <= N <= 200_000:
        raise ValueError("N doit être entre 2 et 200 000.")
    with guarded(LOGGERS) as col:
        p, kind, name = load_param(model, linear)
        _, X, Y = _simulate(p, kind, N, seed)
        cols = {f"x{i + 1}": X[:, i] for i in range(X.shape[1])} | {f"y{j + 1}": Y[:, j] for j in range(Y.shape[1])}
        res = {
            "fichier": save_table("pkf_simulation", cols), "modele": name, "type": kind, "N": N, "graine": seed,
            "dim_x": int(X.shape[1]), "dim_y": int(Y.shape[1]),
            "source": "awesomepkf simulate_N_data",
        }
        fg.attach(res, lambda: fg.timeseries("pkf_simulation", f"Chaîne couple simulée : {name}", [
            fg.Panel([fg.Line(X[:, i], f"x{i + 1}") for i in range(min(4, X.shape[1]))], ylabel="X (caché)"),
            fg.Panel([fg.Line(Y[:, j], f"y{j + 1}", color=fg.PALETTE[(j + 1) % len(fg.PALETTE)]) for j in range(min(4, Y.shape[1]))],
                     ylabel="Y (observé)"),
        ]), "Composantes simulées de l'état caché X (en haut) et de l'observation Y (en bas), quatre au plus.")
        return finish(res, col)


def _run_seeds(once, seeds: list[int]):
    """Exécute ``once`` sur chaque graine ; écarte celles dont la *simulation* échoue (le modèle lui-même
    déborde numériquement), en les signalant. Lève une erreur explicite si aucune ne réussit."""
    runs, dropped = [], {}
    for s in seeds:
        try:
            runs.append(once(s))
        except _SimulationError as exc:
            dropped[s] = str(exc.__cause__ or exc)[:160]
    if not runs:
        raise ValueError(f"La simulation du modèle échoue numériquement pour toutes les graines {seeds} : {next(iter(dropped.values()))}")
    return runs, dropped


class _SimulationError(Exception):
    pass


def _simulate_or_flag(p, kind: str, N: int, seed: int):
    try:
        return _simulate(p, kind, N, seed)
    except Exception as exc:
        raise _SimulationError(f"graine {seed}") from exc


def _nees(X: np.ndarray, E: np.ndarray, P: list[np.ndarray]) -> float | None:
    try:
        vals = [float(e @ np.linalg.solve(Pk, e)) for e, Pk in zip(X - E, P, strict=True)]
        return float(np.mean(vals) / X.shape[1])
    except Exception:
        return None


def compare_filters(
    model: str | None = None,
    linear: dict[str, Any] | None = None,
    N: int = 500,
    seed: int = 0,
    filters: list[str] | None = None,
    sigma_set: str = "wan2000",
    n_particles: int = 300,
    n_seeds: int = 5,
) -> dict[str, Any]:
    if not 10 <= N <= 50_000:
        raise ValueError("N doit être entre 10 et 50 000.")
    seeds = seeds_list(seed, n_seeds)
    with guarded(LOGGERS) as col:
        from awesomepkf import Linear_PKF, NonLinear_EPKF, NonLinear_PF, NonLinear_PPF, NonLinear_UKF, NonLinear_UPKF

        p, kind, name = load_param(model, linear)
        if kind == "lineaire":
            filters = ["pkf"]
        else:
            pairwise = bool(getattr(p, "pairwiseModel", False))
            filters = filters or (["epkf", "upkf", "ppf"] if pairwise else ["epkf", "upkf", "ppf", "ukf", "pf"])
            if pairwise and (classic := [f for f in filters if f in ("ukf", "pf")]):
                raise ValueError(f"Les filtres classiques {', '.join(classic)} ne s'appliquent pas à un modèle couple : "
                                 "utiliser epkf, upkf ou ppf.")
        if N * n_seeds * len(filters) > 1_000_000:
            raise ValueError("Comparaison trop longue : réduire N, n_seeds ou le nombre de filtres "
                             "(N × n_seeds × filtres ≤ 1 000 000).")
        if any(f in ("ppf", "pf") for f in filters) and N * n_particles * n_seeds > 10_000_000:
            raise ValueError("Filtre particulaire trop coûteux : réduire N, n_particles ou n_seeds "
                             "(N × n_particles × n_seeds ≤ 10 000 000).")
        makers = {
            "pkf": lambda s: Linear_PKF(p, sKey=s),
            "epkf": lambda s: NonLinear_EPKF(p, sKey=s),
            "upkf": lambda s: NonLinear_UPKF(p, sigmaSet=sigma_set, sKey=s),
            "ukf": lambda s: NonLinear_UKF(p, sigmaSet=sigma_set, sKey=s),
            "ppf": lambda s: NonLinear_PPF(p, n_particles=n_particles, sKey=s),
            "pf": lambda s: NonLinear_PF(p, n_particles=n_particles, sKey=s),
        }
        for fname in filters:
            if fname not in makers:
                raise ValueError(f"Filtre inconnu : {fname!r}. Choix : {', '.join(makers)}.")

        def once(s: int):
            sim, X, _ = _simulate_or_flag(p, kind, N, s)
            rows, estimates = [], {}
            for fname in filters:
                row: dict[str, Any] = {"filtre": fname, "description": NONLINEAR_FILTERS.get(fname, "Pairwise Kalman Filter (exact, linéaire gaussien)")}
                try:
                    f = makers[fname](s)
                    t0 = time.perf_counter()
                    out = f.process_N_data(None, data_generator=iter(sim))
                    row["temps_s"] = round(time.perf_counter() - t0, 3)
                    E = np.vstack([np.asarray(o[4]).ravel() for o in out])
                    estimates[fname] = E
                    row["mse_X"] = float(np.mean((X - E) ** 2))
                    if not np.isfinite(row["mse_X"]):
                        raise FloatingPointError("estimations non finies")
                    row["rmse_X"] = float(np.sqrt(row["mse_X"]))
                    try:
                        P = [np.atleast_2d(f.history[i]["PXXkp1_update"]) for i in range(len(out))]
                        row["nees_moyen"] = _nees(X, E, P)
                    except Exception:
                        pass
                except Exception as exc:  # échec numérique propre à un filtre : rapporté sans arrêter la comparaison
                    row.pop("mse_X", None)
                    estimates.pop(fname, None)
                    row["echec"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                rows.append(row)
            return rows, estimates, X

        runs, dropped = _run_seeds(once, seeds)
        rows = summarize_seeds([r for r, _, _ in runs], "filtre", "mse_X", mean_keys=("rmse_X", "nees_moyen", "temps_s"))
        res = {
            "modele": name, "type": kind, "N": N, "graines": seeds, "resultats": rows,
            "lecture": (
                f"MSE et RMSE sur l'état caché X (vérité simulée), moyennées sur {len(runs)} simulation(s) (graines "
                f"{seeds[0]} à {seeds[-1]}) ; « meilleur_sur_graines » compte les simulations où le filtre est le "
                "meilleur. Le NEES moyen est proche de 1 pour un filtre cohérent : au-dessus, le filtre sous-estime son "
                "incertitude. Un écart plus petit que l'écart-type entre graines n'est pas significatif."
                + (" Une seule simulation : le classement est indicatif, à confirmer avec n_seeds ≥ 5." if len(runs) == 1 else "")
            ),
            "hypotheses": HYPOTHESES,
            "source": "awesomepkf : Linear_PKF, NonLinear_EPKF/UPKF/PPF/UKF/PF",
            "articles": [PAPER_NL],
            "logiciel": SOFTWARE,
        }
        if dropped:
            res["graines_ecartees"] = {str(k): f"simulation du modèle en échec numérique : {v}" for k, v in dropped.items()}
        first_rows, estimates, X = runs[0]
        mse = {r["filtre"]: r.get("mse_X") for r in first_rows}
        fg.attach(res, lambda: fg.timeseries("pkf_comparaison", f"Filtres sur « {name} » (graine {seeds[0]})", [
            fg.Panel([fg.Line(X[:, 0], "vrai x1", color="black", width=2.0, alpha=0.35)]
                     + [fg.Line(E[:, 0], f"{f} (MSE {mse[f]:.3g})", color=fg.PALETTE[i % len(fg.PALETTE)], style="-" if i == 0 else "--",
                                width=1.0) for i, (f, E) in enumerate(estimates.items())], ylabel="x1"),
        ], max_points=300), "Première composante de l'état vrai et de son estimation par chaque filtre, pour la première "
            "simulation seulement (MSE de cette simulation dans la légende) ; seuls les 300 premiers instants sont tracés ; "
            "un filtre en échec n'est pas tracé.")
        return finish(res, col)


def smooth(
    model: str | None = None,
    linear: dict[str, Any] | None = None,
    N: int = 500,
    seed: int = 0,
    methods: list[str] | None = None,
) -> dict[str, Any]:
    if not 10 <= N <= 50_000:
        raise ValueError("N doit être entre 10 et 50 000.")
    with guarded(LOGGERS) as col:
        from awesomepkf.classes.linear_pks import Linear_PKS

        p, kind, name = load_param(model, linear)
        if kind != "lineaire":
            raise ValueError("Les six lisseurs exposés ici sont linéaires : choisir un modèle linéaire (ou {A, Q, dim_x, dim_y}).")
        sim, X, _ = _simulate(p, kind, N, seed)
        methods = methods or list(SMOOTHERS)
        rows, smoothed = [], {}
        E_filter = None
        for m in methods:
            if m not in SMOOTHERS:
                raise ValueError(f"Lisseur inconnu : {m!r}. Choix : {', '.join(SMOOTHERS)}.")
            t0 = time.perf_counter()
            out = Linear_PKS(p, sKey=seed, method=m).process_N_data_smoother(None, data_generator=iter(sim))
            dt = time.perf_counter() - t0
            Es = np.vstack([np.asarray(o[5]).ravel() for o in out])
            E_filter = np.vstack([np.asarray(o[4]).ravel() for o in out])
            smoothed[m] = Es
            rows.append({"lisseur": m, "mse_X_lisse": float(np.mean((X - Es) ** 2)), "temps_s": round(dt, 3)})
        ref = smoothed[methods[0]]
        for row in rows:
            row[f"ecart_max_a_{methods[0]}"] = float(np.max(np.abs(smoothed[row["lisseur"]] - ref)))
        mse_f = float(np.mean((X - E_filter) ** 2))
        res = {
            "modele": name, "N": N, "graine": seed,
            "mse_X_filtre": mse_f,
            "resultats": rows,
            "gain_du_lissage_pct": round(100 * (mse_f - rows[0]["mse_X_lisse"]) / mse_f, 2),
            "lecture": (
                "Les six lisseurs (RTS, Bryson-Frazier, Bryson-Frazier modifié, Mayne-Fraser à deux filtres, "
                "Desai-Weinert-Yusypchuk, variationnel) sont mathématiquement équivalents sur le modèle linéaire "
                "gaussien : leurs écarts doivent être de l'ordre de la précision machine."
            ),
            "hypotheses": HYPOTHESES,
            "source": "awesomepkf.classes.linear_pks.Linear_PKS",
            "articles": [PAPER_SPL],
            "logiciel": SOFTWARE,
        }
        fg.attach(res, lambda: fg.timeseries("pkf_lissage", f"Filtrage et lissage : {name}", [fg.Panel([
            fg.Line(X[:, 0], "vrai x1", color="black", width=2.0, alpha=0.35),
            fg.Line(E_filter[:, 0], f"filtré (MSE {mse_f:.3g})", color=fg.PALETTE[1], style="--"),
            fg.Line(ref[:, 0], f"lissé, {methods[0]} (MSE {rows[0]['mse_X_lisse']:.3g})", color=fg.PALETTE[0]),
        ], ylabel="x1")], max_points=300), "Première composante de l'état vrai, de l'estimation filtrée et de l'estimation "
            f"lissée par le seul lisseur {methods[0]} (les autres ne sont pas tracés : leurs écarts à celui-ci sont dans "
            "« resultats ») ; seuls les 300 premiers instants sont tracés.")
        return finish(res, col)


def smooth_nonlinear(
    model: str | None = None,
    linear: dict[str, Any] | None = None,
    N: int = 300,
    seed: int = 0,
    smoothers: list[str] | None = None,
    sigma_set: str = "wan2000",
    n_particles: int = 200,
    n_seeds: int = 5,
) -> dict[str, Any]:
    if not 10 <= N <= 20_000:
        raise ValueError("N doit être entre 10 et 20 000.")
    seeds = seeds_list(seed, n_seeds)
    with guarded(LOGGERS) as col:
        from awesomepkf.classes.nonlinear_epks import NonLinear_EPKS
        from awesomepkf.classes.nonlinear_pps import NonLinear_PPS
        from awesomepkf.classes.nonlinear_uks import NonLinear_UKS
        from awesomepkf.classes.nonlinear_upks import NonLinear_UPKS

        p, kind, name = load_param(model, linear)
        pairwise = bool(getattr(p, "pairwiseModel", kind == "lineaire"))
        smoothers = smoothers or (["epks", "upks", "pps"] if pairwise else ["epks", "upks", "pps", "uks"])
        for sm in smoothers:
            if sm not in NONLINEAR_SMOOTHERS:
                raise ValueError(f"Lisseur inconnu : {sm!r}. Choix : {', '.join(NONLINEAR_SMOOTHERS)}.")
        if "uks" in smoothers and pairwise:
            raise ValueError("Le lisseur UKS classique ne s'applique pas à un modèle couple : utiliser epks, upks ou pps.")
        if N * n_seeds * len(smoothers) > 500_000:
            raise ValueError("Comparaison trop longue : réduire N, n_seeds ou le nombre de lisseurs "
                             "(N × n_seeds × lisseurs ≤ 500 000).")
        if "pps" in smoothers and N * n_particles**2 * n_seeds > 100_000_000:
            raise ValueError("Lisseur particulaire trop coûteux (O(N·n_p²) par simulation) : réduire N, n_particles "
                             "ou n_seeds (N × n_particles² × n_seeds ≤ 100 000 000).")
        makers = {
            "epks": lambda s: NonLinear_EPKS(p, sKey=s),
            "upks": lambda s: NonLinear_UPKS(p, sigmaSet=sigma_set, sKey=s),
            "pps": lambda s: NonLinear_PPS(p, n_particles=n_particles, sKey=s),
            "uks": lambda s: NonLinear_UKS(p, sigmaSet=sigma_set, sKey=s),
        }

        def once(s: int):
            sim, X, _ = _simulate_or_flag(p, kind, N, s)
            rows, smoothed = [], {}
            for sm in smoothers:
                row: dict[str, Any] = {"lisseur": sm, "description": NONLINEAR_SMOOTHERS[sm]}
                try:
                    t0 = time.perf_counter()
                    out = makers[sm](s).process_N_data_smoother(None, data_generator=iter(sim))
                    row["temps_s"] = round(time.perf_counter() - t0, 3)
                    Ef = np.vstack([np.asarray(o[4]).ravel() for o in out])
                    Es = np.vstack([np.asarray(o[5]).ravel() for o in out])
                    mse_f, mse_s = float(np.mean((X - Ef) ** 2)), float(np.mean((X - Es) ** 2))
                    if not (np.isfinite(mse_f) and np.isfinite(mse_s)):
                        raise FloatingPointError("estimations non finies")
                    row |= {"mse_X_filtre": mse_f, "mse_X_lisse": mse_s, "degrade": mse_s > mse_f}
                    smoothed[sm] = Es
                except Exception as exc:  # échec numérique propre à un lisseur : rapporté sans arrêter la comparaison
                    row["echec"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                rows.append(row)
            return rows, smoothed, X

        runs, dropped = _run_seeds(once, seeds)
        rows = summarize_seeds([r for r, _, _ in runs], "lisseur", "mse_X_lisse", mean_keys=("mse_X_filtre", "temps_s"))
        n = len(runs)
        for row in rows:
            if "mse_X_lisse" not in row:
                continue
            mf, ms = row["mse_X_filtre"], row["mse_X_lisse"]
            row["gain_du_lissage_pct"] = round(100 * (mf - ms) / mf, 2) if mf > 0 else None
            k = sum(r.get("degrade", False) for run, _, _ in runs for r in run if r["lisseur"] == row["lisseur"])
            if ms > mf:
                row["alerte"] = (
                    ("Le lissage dégrade l'estimation en moyenne. Pour un lisseur particulaire, un petit écart peut venir "
                     "de la variabilité Monte-Carlo : augmenter n_particles." if row["lisseur"] == "pps" else
                     "Le lissage dégrade l'estimation en moyenne : l'approximation (linéarisation ou points sigma) est "
                     "inadaptée à ce modèle, ou le filtre a divergé.")
                    + (f" Dégradation sur {k} simulation(s) sur {n}." if n > 1 else ""))
            elif k:
                row["note"] = f"Le lissage dégrade l'estimation sur {k} simulation(s) sur {n}."
        ok = [r for r in rows if "mse_X_lisse" in r]
        res: dict[str, Any] = {
            "modele": name, "type": kind, "couple": pairwise, "N": N, "graines": seeds, "resultats": rows,
            "meilleur_lisseur": min(ok, key=lambda r: r["mse_X_lisse"])["lisseur"] if ok else None,
            "lecture": (
                f"MSE sur l'état caché X (vérité simulée), filtrage puis lissage pour chaque méthode, moyennées sur {n} "
                f"simulation(s) (graines {seeds[0]} à {seeds[-1]}) ; chaque lisseur a sa propre passe avant. Sur un "
                "modèle non linéaire, aucun lisseur n'est exact : EPKS linéarise, UPKS approche par points sigma, PPS "
                "converge quand le nombre de particules croît. Un écart plus petit que l'écart-type entre graines n'est "
                "pas significatif."
                + (" Une seule simulation : le classement est indicatif, à confirmer avec n_seeds ≥ 5." if n == 1 else "")
            ),
            "hypotheses": HYPOTHESES,
            "source": "awesomepkf.classes.nonlinear_epks / nonlinear_upks / nonlinear_pps / nonlinear_uks (awesomepkf)",
            "articles": [PAPER_NL],
            "note_articles": NOTE_NL_SMOOTHING,
            "logiciel": SOFTWARE,
        }
        if dropped:
            res["graines_ecartees"] = {str(k): f"simulation du modèle en échec numérique : {v}" for k, v in dropped.items()}
        first_rows, smoothed, X = runs[0]
        mse1 = {r["lisseur"]: r.get("mse_X_lisse") for r in first_rows}
        fg.attach(res, lambda: fg.timeseries("pkf_lissage_non_lineaire", f"Lisseurs non linéaires : {name} (graine {seeds[0]})", [fg.Panel(
            [fg.Line(X[:, 0], "vrai x1", color="black", width=2.0, alpha=0.35)]
            + [fg.Line(E[:, 0], f"{sm} (MSE lissée {mse1[sm]:.3g})", color=fg.PALETTE[i % len(fg.PALETTE)],
                       style="-" if i == 0 else "--", width=1.0) for i, (sm, E) in enumerate(smoothed.items())],
            ylabel="x1")], max_points=300),
            "Première composante de l'état vrai et de son estimation lissée par chaque lisseur, pour la première "
            "simulation seulement (MSE de cette simulation dans la légende) ; seuls les 300 premiers instants sont "
            "tracés ; un lisseur en échec n'est pas tracé.")
        return finish(res, col)


def backaction_test(
    A: list[list[float]],
    Q: list[list[float]],
    dim_x: int,
    dim_y: int,
    y: list[float] | None = None,
    y_path: str | None = None,
    simulate_from_A: list[list[float]] | None = None,
    N: int = 1000,
    seed: int = 0,
    max_iter: int = 200,
) -> dict[str, Any]:
    """Test du rapport de vraisemblance H0 : A_xy = 0 (pas de rétroaction de la mesure sur l'état)."""
    with guarded(LOGGERS) as col:
        from awesomepkf.learning import back_action_lrt

        dz = dim_x + dim_y
        A0 = np.asarray(A, dtype=float).copy()
        if A0.shape != (dz, dz):
            raise ValueError(f"A doit être {dz}×{dz}.")
        A0[:dim_x, dim_x:] = 0.0  # A_xy : initialisation classique
        A0[dim_x:, dim_x:] = 0.0  # A_yy : initialisation classique
        param0 = _custom_linear(A0, Q, dim_x, dim_y)
        sources = [v is not None for v in (y, y_path, simulate_from_A)]
        if sum(sources) != 1:
            raise ValueError("Donner exactement une source : y (dim_y = 1), y_path (CSV de colonnes y1..), ou simulate_from_A.")
        if simulate_from_A is not None:
            sim, _, _ = _simulate(_custom_linear(simulate_from_A, Q, dim_x, dim_y), "lineaire", N, seed)
            data = [(k, None, yk) for k, _, yk in sim]
            origin = f"simulation de {N} points depuis la matrice A fournie (graine {seed})"
        else:
            Y = load_observations(y, y_path, dim_y)
            if not np.isfinite(Y).all():
                raise ValueError("Valeurs manquantes non prises en charge par ce test.")
            data = [(k, None, Y[k].reshape(-1, 1)) for k in range(Y.shape[0])]
            origin = f"{Y.shape[0]} observations fournies"
        t0 = time.perf_counter()
        r = back_action_lrt(param0, data, max_iter=max_iter, tol=1e-4, sKey=seed)
        res = {
            "donnees": origin,
            "statistique": float(r.stat),
            "ddl": int(r.dof),
            "p_valeur": float(r.pvalue),
            "log_vraisemblance_libre": float(r.loglik_free),
            "log_vraisemblance_restreinte": float(r.loglik_restricted),
            "A_xy_estime": np.round(np.asarray(r.A_xy), 6).tolist(),
            "duree_s": round(time.perf_counter() - t0, 2),
            "decision": (
                "H0 rejetée au niveau 5 % : rétroaction de la mesure sur l'état significative (le modèle couple est nécessaire)."
                if r.pvalue < 0.05
                else "H0 non rejetée au niveau 5 % : pas de rétroaction détectée (ce n'est pas une preuve d'absence)."
            ),
            "hypotheses": (
                "Modèle couple linéaire gaussien. A_xx, A_yx et Q sont supposés connus et fixés ; A_xy (rétroaction) et "
                "A_yy (mémoire de l'observation) sont appris par EM partiel. Sous H0, la statistique suit "
                "asymptotiquement un χ² à dim_x·dim_y degrés de liberté."
            ),
            "source": "awesomepkf.learning.back_action_lrt (EM partiel + polissage BFGS)",
            "articles": [PAPER_BACKACTION],
            "logiciel": SOFTWARE,
        }
        return finish(res, col)


def filter_observations(
    model: str | None = None,
    linear: dict[str, Any] | None = None,
    y: list[float | None] | None = None,
    y_path: str | None = None,
    y_column: str | int | None = None,
    filter: str = "auto",
    sigma_set: str = "wan2000",
    n_particles: int = 300,
) -> dict[str, Any]:
    """Filtre des observations réelles 1D (dim_y = 1)."""
    with guarded(LOGGERS) as col:
        from awesomepkf import Linear_PKF, NonLinear_EPKF, NonLinear_PPF, NonLinear_UPKF

        p, kind, name = load_param(model, linear)
        if int(p.dim_y) != 1:
            raise ValueError("Cet outil ne filtre que des observations scalaires (dim_y = 1).")
        Y = load_series(y, y_path, y_column, "y")
        if filter == "auto":
            filter = "pkf" if kind == "lineaire" else "upkf"
        makers = {
            "pkf": lambda: Linear_PKF(p, sKey=0),
            "epkf": lambda: NonLinear_EPKF(p, sKey=0),
            "upkf": lambda: NonLinear_UPKF(p, sigmaSet=sigma_set, sKey=0),
            "ppf": lambda: NonLinear_PPF(p, n_particles=n_particles, sKey=0),
        }
        if filter not in makers:
            raise ValueError(f"Filtre inconnu : {filter!r}. Choix : {', '.join(makers)}.")
        if filter == "ppf" and Y.size * n_particles > 10_000_000:
            raise ValueError("Filtre particulaire trop coûteux : réduire la série ou n_particles "
                             "(longueur × n_particles ≤ 10 000 000).")
        n_nan = int(np.isnan(Y).sum())
        if n_nan and filter != "pkf":
            raise ValueError(
                f"{n_nan} valeur(s) manquante(s) : seul le filtre pkf, sur un modèle linéaire, les traite (par "
                f"prédiction seule). Le filtre {filter} demande une série complète : retirer ou combler ces valeurs."
            )
        data = [(k, None, np.array([[v]])) for k, v in enumerate(Y)]
        f = makers[filter]()
        out = f.process_N_data(None, data_generator=iter(data))
        E = np.vstack([np.asarray(o[4]).ravel() for o in out])
        cols = {f"E_x{i + 1}": E[:, i] for i in range(E.shape[1])}
        res = {
            "fichier": save_table("pkf_filtrage", cols), "modele": name, "filtre": filter, "N": int(len(Y)),
            "n_manquants": n_nan,
            "E_X_derniers": to_list(E[-5:].ravel()),
            "source": "awesomepkf",
            "articles": [PAPER_NL],
            "logiciel": SOFTWARE,
        }
        if n_nan:
            res["note"] = "Les valeurs manquantes (null) sont traitées par prédiction seule."
        fg.attach(res, lambda: fg.timeseries("pkf_filtrage", f"Filtrage ({filter}) : {name}", [
            fg.Panel([fg.Line(Y, color=fg.PALETTE[1])], ylabel="y (observé)"),
            fg.Panel([fg.Line(E[:, i], f"E[x{i + 1} | Y_1..n]", color=fg.PALETTE[i % len(fg.PALETTE)]) for i in range(min(4, E.shape[1]))],
                     ylabel="X estimé"),
        ]), "Observations et estimation filtrée des composantes de l'état caché (quatre au plus).")
        return finish(res, col)


# --------------------------------------------------------------------------- reproduction de la lettre SPL

# valeurs des paramètres commentées dans le texte de la lettre (les plus extrêmes, plus 1 − c = 1e-8)
SPL_TEXTE = {"D": [1e10], "S": [1e-10], "C": [1e-8, 1e-10], "U": [1e-4]}
SPL_TEXTE_CLASSIQUE = {"D": [1e10], "S": [1e-10], "C": [1e-10], "U": [1e-4]}


def _spl_seconds(n_cases: int, n_seeds: int, workers: int) -> float:
    return n_cases * (0.75 + 0.55 * n_seeds) / workers


def _spl_figure(regime: str, values: list[float], tables: dict[float, list[dict[str, Any]]], famille: str = "couple") -> str:
    from . import spl

    fig, axes = fg._figure(1, 2, height=3.4, width=11.0)
    a0, a1 = axes[0]
    names = list(spl.NAMES)
    pname = "delta" if (famille == "classique" and regime == "C") else spl.REGIMES[regime]["parametre"]
    if len(values) == 1:
        rows = tables[values[0]]
        x = np.arange(len(names))
        med = [r["erreur_cov_mediane"] or np.nan for r in rows]
        mx = [r["erreur_cov_max"] or np.nan for r in rows]
        a0.bar(x - 0.2, med, 0.4, color=fg.PALETTE[0], label="médiane")
        a0.bar(x + 0.2, mx, 0.4, color=fg.PALETTE[1], label="maximum")
        a0.set_xticks(x, names)
        ab = [r["abandons"] for r in rows]
        ind = [r["covariance_indefinie"] for r in rows]
        a1.bar(x - 0.2, ab, 0.4, color=fg.PALETTE[5], label="abandons")
        a1.bar(x + 0.2, ind, 0.4, color=fg.PALETTE[3], label="covariance indéfinie")
        a1.set_xticks(x, names)
        sub = f"{pname} = {values[0]:g}"
    else:
        lx = np.log10(values)
        for i, n in enumerate(names):
            med = [tables[v][i]["erreur_cov_mediane"] or np.nan for v in values]
            a0.plot(lx, med, "o-", color=fg.PALETTE[i], label=n)
            a1.plot(lx, [tables[v][i]["abandons"] + tables[v][i]["covariance_indefinie"] for v in values], "o-",
                    color=fg.PALETTE[i], label=n)
        for ax in (a0, a1):
            ax.set_xlabel(f"log10({pname})")
        sub = f"{pname} = " + ", ".join(f"{v:g}" for v in values)
    a0.set_yscale("log")
    a0.set_ylabel("erreur relative de covariance")
    a0.set_title("Erreur de covariance (modèles qui ont tourné)" + (" — médiane" if len(values) > 1 else ""), fontsize=10, loc="left")
    a1.set_ylabel(f"nombre de modèles (sur {tables[values[0]][0]['modeles']})")
    a1.set_title("Abandons" + (" + covariances indéfinies" if len(values) > 1 else " et covariances indéfinies"),
                 fontsize=10, loc="left")
    for ax in (a0, a1):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    nom = spl.REGIMES[regime]["nom"] if famille == "couple" else SPL_CLASSIQUE[regime].split(" (")[0].split(" ; ")[0]
    fam = "" if famille == "couple" else "modèles classiques, "
    fig.suptitle(f"Lettre SPL, {fam}régime {regime} ({nom}), {sub}", fontsize=11)
    return fg._save(fig, f"spl_{'classique_' if famille == 'classique' else ''}regime_{regime}")


SPL_CLASSIQUE = {
    "D": "loi a priori large : P0 = s I",
    "S": "bruit d'état évanescent : Q -> epsilon Q",
    "C": "mesures presque sans bruit : Rv -> delta Rv (la corrélation canonique des bruits de la forme couple tend vers 1, "
         "mais le paramètre est delta, pas 1 - c)",
    "U": "pôles proches du cercle unité : F -> (rho / rho(F)) F",
}


def reproduce_spl(regime: str = "D", points: str = "texte", valeurs: list[float] | None = None,
                  n_seeds: int = 3, n_modeles: int = 20, famille: str = "couple") -> dict[str, Any]:
    """Section « Accuracy against an exact reference » de la lettre SPL : six lisseurs contre une référence exacte."""
    import importlib.metadata as md
    import os

    from . import spl

    regime = regime.upper()
    if regime not in spl.REGIMES:
        raise ValueError(f"regime doit valoir {', '.join(spl.REGIMES)}.")
    if famille not in ("couple", "classique"):
        raise ValueError("famille doit valoir 'couple' (modèles couples de la lettre) ou 'classique' (y = Hx + v).")
    if points not in ("texte", "balayage"):
        raise ValueError("points doit valoir 'texte' (valeurs commentées dans la lettre) ou 'balayage' (toute la grille).")
    if not 1 <= n_seeds <= 3:
        raise ValueError("n_seeds doit être entre 1 et 3 (3 dans la lettre).")
    if not 1 <= n_modeles <= spl.N_MODELS:
        raise ValueError(f"n_modeles (par générateur et par q) doit être entre 1 et {spl.N_MODELS}.")
    grid = spl.REGIMES[regime]["valeurs"]
    if valeurs:
        bad = [v for v in valeurs if v not in grid]
        if bad:
            raise ValueError(f"Valeurs hors de la grille de la lettre pour le régime {regime} : {bad}. Grille : {grid}.")
        values = sorted(set(valeurs), key=grid.index)
    else:
        texte = SPL_TEXTE[regime] if famille == "couple" else SPL_TEXTE_CLASSIQUE[regime]
        values = list(texte) if points == "texte" else list(grid)
    workers = max(1, min(10, (os.cpu_count() or 2) - 1))
    n_cases = len(values) * 4 * n_modeles
    est = _spl_seconds(n_cases, n_seeds, workers)
    if est > 90:
        raise ValueError(
            f"Calcul estimé à {est:.0f} s ({n_cases} cas, {n_seeds} graine(s), {workers} processus) : trop long pour un "
            "appel. Réduire n_seeds (1 suffit pour les abandons, les covariances indéfinies et les erreurs de covariance, "
            "qui ne dépendent pas des données), le nombre de valeurs, ou n_modeles."
        )
    with guarded(LOGGERS) as col:
        t0 = time.perf_counter()
        tasks = [t for v in values for t in spl.tasks(regime, v, n_modeles, n_seeds, famille)]
        cases = tsp.run_parallel(spl.run_case, tasks, workers)
        dt = time.perf_counter() - t0
        tables = {v: spl.summarize([c for c in cases if c["valeur"] == v]) for v in values}

        def _r(x):
            return None if x is None else float(f"{x:.2g}")

        pname = "delta" if (famille == "classique" and regime == "C") else spl.REGIMES[regime]["parametre"]
        resultats = [
            {pname: v,
             "lisseurs": [{k: (_r(x) if k.startswith("erreur") else x) for k, x in row.items()} for row in tables[v]]}
            for v in values
        ]
        versions = {}
        for dist in ("awesomepkf", "numpy", "scipy", "mpmath"):
            try:
                versions[dist] = md.version(dist)
            except md.PackageNotFoundError:
                versions[dist] = None
        res: dict[str, Any] = {
            "experience": (
                "Lettre SPL, section « Accuracy against an exact reference » (Fig. 2, Table I) : six lisseurs linéaires "
                f"d'awesomePKF contre une référence exacte à {spl.DPS} chiffres, sur {4 * n_modeles} modèles "
                + ("couples aléatoires stables (générateurs G1 et G2" if famille == "couple" else
                   "classiques y = Hx + v écrits en chaîne couple, paragraphe « Classical models » (générateurs T1 et T2")
                + f", (p, q) = (2, 1) et (2, 2), {n_modeles} modèles chacun), "
                f"{n_seeds} enregistrement(s) de longueur N = {spl.N} par modèle."
            ),
            "famille": famille,
            "regime": {"code": regime, **spl.REGIMES[regime], "parametre": pname,
                       **({"nom": SPL_CLASSIQUE[regime]} if famille == "classique" else {})},
            "resultats": resultats,
            "definitions": {
                "erreur_cov": "max_n ||P_n − P_n^ref||₂ / ||P_n^ref||₂ sur la covariance brute (avant toute régularisation "
                              "par la bibliothèque) ; maximum sur les graines",
                "erreur_moyenne": "max_n ||x̂_n − x_n^ref||₂ / max_n ||x_n^ref||₂ ; maximum sur les graines",
                "abandons": "modèles sur lesquels le lisseur lève une exception (au moins une graine)",
                "covariance_indefinie": "modèles (parmi ceux qui ont tourné) où une covariance lissée brute a une valeur "
                                        "propre négative",
                "mediane, max": "sur les modèles qui ont tourné (les abandons sont exclus)",
                "lisseurs": "RTS ; BF = Bryson-Frazier ; MBF = BF modifié ; 2F = deux filtres (Mayne-Fraser, chaîne "
                            "arrière des moments a priori) ; DWY = Desai-Weinert-Yusypchuk ; VAR = variationnel (système relevé)",
            },
            "environnement": versions,
            "lecture": (
                "En arithmétique exacte, les six lisseurs donnent la même loi : ils ne diffèrent que par l'arrondi. Les "
                "erreurs proches de 1e-16 sont donc la précision machine ; une erreur de covariance d'ordre 1, un abandon "
                "ou une covariance indéfinie sont des échecs numériques. Les erreurs dues à l'arrondi dans des problèmes "
                "mal conditionnés dépendent de numpy, de la bibliothèque BLAS et de la version d'awesomePKF : un écart d'un "
                "facteur 2 à 3 sur un maximum, ou d'un ou deux modèles sur un comptage, par rapport au manuscrit est "
                "attendu ; les conclusions (qui échoue, où, et dans quel ordre de grandeur) doivent coïncider."
            ),
            "comparer_avec": (
                "Étape suivante obligatoire avant de conclure : lire la section « Accuracy against an exact reference » "
                "de la lettre (doc_search('accuracy exact reference broad prior') dans le document spl-six-lisseurs, puis "
                "doc_read" + (" ; pour les modèles classiques, le paragraphe « Classical models » de cette section"
                              if famille == "classique" else "") + ") et comparer chaque valeur citée pour ce régime (comptes d'abandons et de covariances "
                "indéfinies, médianes et maxima) à la valeur calculée ici. Sans accès au manuscrit, dire que la "
                "comparaison n'a pas été faite."
            ),
            "non_couvert": (
                "Nombres de conditionnement des matrices inversées, variante de Joseph du lisseur 2F et diagnostics du "
                "modèle de base : non reproduits par cet outil."
            ),
            "temps_s": round(dt, 1),
            "source": "markov_ts.backends.pkf.spl (réécriture fidèle du script de l'expérience des auteurs, "
                      "conditioning_exact.py et conditioning_exact_classical.py, restreinte aux familles aléatoires)",
            "articles": [PAPER_SPL],
            "logiciel": SOFTWARE,
        }
        refused = [c for c in cases if "refuse" in c]
        if refused:
            res["modeles_refuses"] = {
                "nombre": len(refused),
                "note": "Modèles que la bibliothèque refuse de construire (covariance jugée invalide) : exclus des comptes.",
                "exemples": [{k: c[k] for k in ("generateur", "q", "modele", "valeur", "cond_R", "refuse")} for c in refused[:5]],
            }
        fg.attach(res, lambda: _spl_figure(regime, values, tables, famille),
                  "À gauche : erreur relative de covariance (échelle logarithmique) de chaque lisseur, médiane et maximum "
                  "sur les modèles qui ont tourné" + (" ; médiane en fonction du paramètre du régime" if len(values) > 1 else "")
                  + ". À droite : nombre de modèles où le lisseur abandonne ou rend une covariance indéfinie"
                  + (" (somme des deux en fonction du paramètre)" if len(values) > 1 else "") + ".")
        return finish(res, col)


# --------------------------------------------------------------------------- reproduction de l'article TSP

TSP_EXPERIENCES = {
    "illustration": "modèle couple x1/y1 avec rétroaction, graine 42 (Table III ; Table V pour EKF/UKF sur le modèle "
                    "augmenté), puis MSE sur n_seeds graines",
    "multiplicatif": "bruit d'observation multiplicatif : MSE et NEES de l'EPKF, de l'UPKF et de l'UKF sur le modèle "
                     "augmenté en fonction de σ_{v^y} (Table IV, Fig. 2)",
    "retroaction": "force b de la rétroaction y -> x : EPKF et UPKF contre un EKF naïf sur le modèle de Markov mal "
                   "spécifié (Fig. 3)",
}


def _tsp_sweep(rows: list[dict[str, Any]], key: str, values, filters: tuple[str, ...]) -> list[dict[str, Any]]:

    out = []
    for v in values:
        rs = [r for r in rows if r[key] == v]
        ok = [r for r in rs if "echec" not in r]
        line: dict[str, Any] = {key: v}
        if key == "q_y":
            line = {"sigma_vy": round(float(np.sqrt(v)), 3), "q_y": v}
        for f in filters:
            for m, name in (("mse_total", "mse"), ("nees_mean", "nees")):
                s = tsp.mean_std([r[f][m] for r in ok])
                line[f"{name}_{f}"] = {"moyenne": _sig(s["moyenne"]), "ecart_type": _sig(s["ecart_type"])}
        line["graines"] = len(ok)
        if len(ok) < len(rs):
            line["graines_ecartees"] = [{"graine": r["graine"], "echec": r["echec"]} for r in rs if "echec" in r]
        out.append(line)
    return out


def _sig(x, n: int = 4):
    if x is None or isinstance(x, int):
        return x
    return float(f"{x:.{n}g}")


def _tsp_sweep_figure(stem: str, title: str, xs, table, xkey: str, xlabel: str, filters, log: bool) -> str:
    fig, axes = fg._figure(1, 2, height=3.4, width=11.0)
    for ax, m, lab in ((axes[0, 0], "mse", "MSE"), (axes[0, 1], "nees", "NEES moyen")):
        for i, f in enumerate(filters):
            mean = np.array([row[f"{m}_{f}"]["moyenne"] or np.nan for row in table], dtype=float)
            sd = np.array([row[f"{m}_{f}"]["ecart_type"] or np.nan for row in table], dtype=float)
            ax.plot(xs, mean, "o-", color=fg.PALETTE[i], label=f, linewidth=1.5,
                    linestyle="--" if f == "UPKF" else "-")
            if not log:
                ax.fill_between(xs, mean - sd, mean + sd, color=fg.PALETTE[i], alpha=0.15, linewidth=0)
        if m == "nees":
            ax.axhline(1.0, color="black", linestyle=":", linewidth=1, label="idéal (1)")
        if log:
            ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(lab + (" (échelle log)" if log else ""))
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=11)
    return fg._save(fig, stem)


def reproduce_tsp(experience: str = "illustration", n_seeds: int = 30) -> dict[str, Any]:
    """Section « Simulation Results » de l'article soumis à IEEE TSP (filtres couples non linéaires)."""
    import os


    if experience not in TSP_EXPERIENCES:
        raise ValueError(f"experience doit valoir {', '.join(TSP_EXPERIENCES)}.")
    if not 1 <= n_seeds <= 30:
        raise ValueError("n_seeds doit être entre 1 et 30 (30 dans l'article).")
    workers = max(1, min(10, (os.cpu_count() or 2) - 1))
    with guarded(LOGGERS) as col:
        t0 = time.perf_counter()
        res: dict[str, Any] = {"experience": experience, "description": TSP_EXPERIENCES[experience], "N": tsp.N,
                               "points_sigma": f"{tsp.SIGMA_SET} (UPKF et UKF)"}
        if experience == "illustration":
            one = tsp.illustration_one(tsp.SEED_ILLUSTRATION)
            table = {f: {k: _sig(v) for k, v in one[f].items()} if "echec" not in one[f] else one[f]
                     for f in ("EPKF", "UPKF", "PPF")}
            res["modele"] = ("model_x1_y1_pairwise : g_x = 0.5x + 3 tanh(y) + v^x, g_y = 0.4y + 2 sin(x/20) + v^y, "
                             "bruits corrélés ; PPF à 500 particules")
            res[f"table_graine_{tsp.SEED_ILLUSTRATION}"] = table
            res["modele_augmente"] = {f: ({k: _sig(v) for k, v in one[f].items() if k in ("mse_total", "mae_total")}
                                          if "echec" not in one[f] else one[f]) for f in ("EKF-aug", "UKF-aug")}
            seeds = list(range(n_seeds))
            runs = tsp.run_parallel(tsp.illustration_seed, seeds, workers)
            res["mse_sur_graines"] = {
                "graines": f"0 à {n_seeds - 1}",
                **{f: {k: _sig(v) for k, v in tsp.mean_std([r[f]["mse_total"] for r in runs if f in r]).items()}
                   for f in ("EPKF", "UPKF", "PPF")},
                "toutes_confondues": {k: _sig(v) for k, v in tsp.mean_std(
                    [r[f]["mse_total"] for r in runs for f in ("EPKF", "UPKF", "PPF") if f in r]).items()},
                "note": "Le manuscrit ne précise pas quelles graines il répète : ici 0 à n_seeds − 1. Un écart à la "
                        "troisième décimale avec la valeur publiée peut venir de ce choix.",
            }
            x, y, xh = one["_x"], one["_y"], one["_xhat_EPKF"]
            fg.attach(res, lambda: fg.timeseries("tsp_illustration", "Article TSP, Fig. 1 : modèle couple non linéaire, graine 42", [
                fg.Panel([fg.Line(y, "y observé", color=fg.PALETTE[1])], ylabel="y"),
                fg.Panel([fg.Line(x, "x vrai", color="black", width=2.0, alpha=0.35),
                          fg.Line(xh, "x̂ EPKF", color=fg.PALETTE[0])], ylabel="x"),
            ], max_points=300), "En haut : observations simulées ; en bas : état vrai et estimation filtrée de l'EPKF "
                "(l'UPKF et le PPF donnent des courbes indiscernables, voir « table_graine_42 ») ; 300 premiers instants.")
        elif experience == "multiplicatif":
            rows = tsp.run_parallel(tsp.multip_one, [(q, s) for q in tsp.QY_MULTIP for s in range(n_seeds)], workers)
            filters = ("EPKF", "UPKF", "UKF-aug")
            table = _tsp_sweep(rows, "q_y", tsp.QY_MULTIP, filters)
            res["modele"] = ("model_x1_y1_multiplicative : g_y = 0.4y + 2 sin(x/20) + (1 + x²) v^y, q_x = 0.04 ; UKF-aug "
                             "= UKF sur le modèle augmenté (points sigma dans R⁴ au lieu de R³ pour l'UPKF)")
            res["resultats"] = table
            res["lecture"] = "Un filtre bien calibré a un NEES moyen proche de 1 (dimension de x) ; NEES ≫ 1 : filtre trop confiant."
            res["ecart_manuscrit"] = (
                "Écart attendu avec la Table IV du manuscrit, pour l'UKF augmenté seulement : le manuscrit donne un NEES "
                "moyen de 2,106 / 1,614 / 1,151 / 1,078 (σ_{v^y} = 0,1 / 0,316 / 0,707 / 1), ici ≈ 1 comme l'EPKF et "
                "l'UPKF. Cause : jusqu'à awesomePKF 2.18, NonLinear_UKF traitait tout bruit comme additif et perdait le "
                "facteur (1 + x²) du bruit de y (variance prédite de y environ 100 fois trop petite) ; awesomePKF 2.19 "
                "applique l'UKF augmenté exact sur les bruits non additifs. Les valeurs publiées de l'UKF augmenté "
                "viennent de ce défaut et non du modèle : ce n'est pas une erreur de reproduction. Les valeurs de l'EPKF "
                "et de l'UPKF, elles, doivent concorder avec le manuscrit."
            )
            fg.attach(res, lambda: _tsp_sweep_figure(
                "tsp_multiplicatif", f"Article TSP, Fig. 2 : bruit multiplicatif ({n_seeds} graines, N = {tsp.N})",
                [r["sigma_vy"] for r in table], table, "sigma_vy", r"$\sigma_{v^y}$", filters, log=False),
                "À gauche la MSE, à droite le NEES moyen, en fonction de l'écart type σ_{v^y} du bruit d'observation ; "
                "bandes : ± 1 écart type sur les graines ; pointillé : NEES idéal 1. Les trois filtres sont superposés "
                "(voir « ecart_manuscrit » pour l'UKF augmenté).")
        else:
            rows = tsp.run_parallel(tsp.backaction_one, [(b, s) for b in tsp.B_VALUES for s in range(n_seeds)], workers)
            filters = ("EPKF", "UPKF", "EKF-naif")
            table = _tsp_sweep(rows, "b", tsp.B_VALUES, filters)
            res["modele"] = ("model_x1_y1_pairwise_param : g_x = 0.5x + b tanh(y) + v^x, g_y = 0.4y + 2 sin(x/20) + v^y, "
                             f"q_x = {tsp.Q_X}, q_y = {tsp.Q_Y} ; EKF naïf : f(x) = 0.5x, h(x) = 2 sin(x/20) "
                             "(ignore la rétroaction et la mémoire de y)")
            res["resultats"] = table
            ref = next((r for r in table if r["b"] == 3.0), None)
            if ref and ref["mse_EPKF"]["moyenne"]:
                res["rapport_mse_naif_sur_EPKF_b3"] = _sig(ref["mse_EKF-naif"]["moyenne"] / ref["mse_EPKF"]["moyenne"], 3)
            fg.attach(res, lambda: _tsp_sweep_figure(
                "tsp_retroaction", f"Article TSP, Fig. 3 : rétroaction y -> x ({n_seeds} graines, N = {tsp.N})",
                list(tsp.B_VALUES), table, "b", "coefficient de couplage b", filters, log=True),
                "À gauche la MSE, à droite le NEES moyen (échelles logarithmiques), en fonction du couplage b ; "
                "pointillé : NEES idéal 1. EPKF et UPKF sont superposés.")
        res["temps_s"] = round(time.perf_counter() - t0, 1)
        res["comparer_avec"] = (
            "Étape suivante obligatoire avant de conclure : lire la section « Simulation Results » de l'article "
            "(doc_search('simulation results EPKF UPKF NEES') dans le document tsp-pkf-non-lineaire, puis doc_read) et "
            "comparer chaque valeur publiée (tableaux et valeurs citées dans le texte) à la valeur calculée ici. Sans "
            "accès au manuscrit, dire que la comparaison n'a pas été faite."
        )
        res["non_couvert"] = (
            "Données réelles S&P 500 (section « Real Data Experiment » : téléchargement Yahoo Finance et apprentissage "
            "d'un réseau de neurones), modèles de dimension supérieure du supplément (Sec. S-V) et temps de calcul par "
            "pas (Table II, dépendants de la machine) : non reproduits par cet outil."
        )
        res["source"] = ("markov_ts.backends.pkf.tsp (réécriture des scripts des auteurs livrés avec awesomePKF : "
                         "experiments/paper_tsp/run_paper_section4.py, …_multip.py, …_backaction.py)")
        res["article"] = PAPER_NL
        res["logiciel"] = SOFTWARE
        return finish(res, col)
