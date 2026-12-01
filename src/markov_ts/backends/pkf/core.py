"""Façade « agent » d'awesomePKF : filtres et lisseurs de Kalman couples, linéaires et non linéaires.

Import ``prg`` (distribution ``awesomepkf``).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ... import figures as fg
from ...common import finish, guarded, load_series, save_table, to_list

LOGGERS = ("prg", "awesomepkf")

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


# --------------------------------------------------------------------------- modèles


def _from_factory(name: str):
    from prg import ParamLinear, ParamNonLinear
    from prg.models.linear import ModelFactoryLinear
    from prg.models.nonlinear import ModelFactoryNonLinear

    for fac, P, kind in ((ModelFactoryLinear, ParamLinear, "lineaire"), (ModelFactoryNonLinear, ParamNonLinear, "non_lineaire")):
        if name in fac.list_models():
            kw = fac.create(name).get_params().copy()
            dx, dy = kw.pop("dim_x"), kw.pop("dim_y")
            return P(0, dx, dy, **kw), kind
    raise ValueError(f"Modèle inconnu : {name!r}. Voir pkf_list_models.")


def _custom_linear(A, Q, dim_x: int, dim_y: int):
    from prg import ParamLinear
    from prg.models.linear._amq import LinearAmQ

    A = np.asarray(A, dtype=float)
    Q = np.asarray(Q, dtype=float)
    dz = dim_x + dim_y
    if A.shape != (dz, dz) or Q.shape != (dz, dz):
        raise ValueError(f"A et Q doivent être des matrices {dz}×{dz} (dim_x + dim_y = {dz}).")
    if np.max(np.abs(np.linalg.eigvals(A))) >= 1:
        raise ValueError("A n'est pas stable (rayon spectral ≥ 1) : le modèle n'est pas stationnaire.")
    Qs = 0.5 * (Q + Q.T)
    if np.min(np.linalg.eigvalsh(Qs)) < 0:
        raise ValueError("Q n'est pas semi-définie positive.")
    m = LinearAmQ(dim_x, dim_y, A=A, mQ=Qs + 1e-9 * np.eye(dz), mz0=np.zeros((dz, 1)), Pz0=np.eye(dz), pairwiseModel=True)
    kw = m.get_params().copy()
    kw.pop("dim_x")
    kw.pop("dim_y")
    return ParamLinear(0, dim_x, dim_y, **kw)


def load_param(model: str | None, linear: dict[str, Any] | None):
    from prg.utils.exceptions import ParamError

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
    from prg.classes.sigma_points_set import SigmaPointsSet
    from prg.models.linear import ModelFactoryLinear
    from prg.models.nonlinear import ModelFactoryNonLinear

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
    from prg import Linear_PKF, NonLinear_EPKF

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
            "source": "prg (awesomepkf) simulate_N_data",
        }
        fg.attach(res, lambda: fg.timeseries("pkf_simulation", f"Chaîne couple simulée : {name}", [
            fg.Panel([fg.Line(X[:, i], f"x{i + 1}") for i in range(min(4, X.shape[1]))], ylabel="X (caché)"),
            fg.Panel([fg.Line(Y[:, j], f"y{j + 1}", color=fg.PALETTE[(j + 1) % len(fg.PALETTE)]) for j in range(min(4, Y.shape[1]))],
                     ylabel="Y (observé)"),
        ]), "Composantes simulées de l'état caché X (en haut) et de l'observation Y (en bas), quatre au plus.")
        return finish(res, col)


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
) -> dict[str, Any]:
    if not 10 <= N <= 50_000:
        raise ValueError("N doit être entre 10 et 50 000.")
    with guarded(LOGGERS) as col:
        from prg import Linear_PKF, NonLinear_EPKF, NonLinear_PF, NonLinear_PPF, NonLinear_UKF, NonLinear_UPKF

        p, kind, name = load_param(model, linear)
        sim, X, _ = _simulate(p, kind, N, seed)
        if kind == "lineaire":
            filters = ["pkf"]
        else:
            filters = filters or (["epkf", "upkf", "ppf"] if getattr(p, "pairwiseModel", False) else ["epkf", "upkf", "ppf", "ukf", "pf"])
        if any(f in ("ppf", "pf") for f in filters) and N * n_particles > 5_000_000:
            raise ValueError("Filtre particulaire trop coûteux : réduire N ou n_particles (N × n_particles ≤ 5 000 000).")
        makers = {
            "pkf": lambda: Linear_PKF(p, sKey=seed),
            "epkf": lambda: NonLinear_EPKF(p, sKey=seed),
            "upkf": lambda: NonLinear_UPKF(p, sigmaSet=sigma_set, sKey=seed),
            "ukf": lambda: NonLinear_UKF(p, sigmaSet=sigma_set, sKey=seed),
            "ppf": lambda: NonLinear_PPF(p, n_particles=n_particles, sKey=seed),
            "pf": lambda: NonLinear_PF(p, n_particles=n_particles, sKey=seed),
        }
        rows, estimates = [], {}
        for fname in filters:
            if fname not in makers:
                raise ValueError(f"Filtre inconnu : {fname!r}. Choix : {', '.join(makers)}.")
            row: dict[str, Any] = {"filtre": fname, "description": NONLINEAR_FILTERS.get(fname, "Pairwise Kalman Filter (exact, linéaire gaussien)")}
            try:
                f = makers[fname]()
                t0 = time.perf_counter()
                out = f.process_N_data(None, data_generator=iter(sim))
                row["temps_s"] = round(time.perf_counter() - t0, 3)
                E = np.vstack([np.asarray(o[4]).ravel() for o in out])
                estimates[fname] = E
                row["mse_X"] = float(np.mean((X - E) ** 2))
                row["rmse_X"] = float(np.sqrt(row["mse_X"]))
                try:
                    P = [np.atleast_2d(f.history[i]["PXXkp1_update"]) for i in range(len(out))]
                    row["nees_moyen"] = _nees(X, E, P)
                except Exception:
                    pass
            except Exception as exc:  # échec numérique propre à un filtre : on le rapporte sans arrêter la comparaison
                row["echec"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            rows.append(row)
        res = {
            "modele": name, "type": kind, "N": N, "graine": seed, "resultats": rows,
            "lecture": (
                "MSE et RMSE sur l'état caché X (vérité simulée). Le NEES moyen est proche de 1 pour un filtre "
                "cohérent : au-dessus, le filtre sous-estime son incertitude. Un résultat dépend de la graine : "
                "pour conclure, répéter sur plusieurs graines."
            ),
            "hypotheses": HYPOTHESES,
            "source": "prg (awesomepkf) : Linear_PKF, NonLinear_EPKF/UPKF/PPF/UKF/PF",
            "articles": [PAPER_NL],
            "logiciel": SOFTWARE,
        }
        mse = {r["filtre"]: r.get("mse_X") for r in rows}
        fg.attach(res, lambda: fg.timeseries("pkf_comparaison", f"Filtres sur « {name} » (graine {seed})", [
            fg.Panel([fg.Line(X[:, 0], "vrai x1", color="black", width=2.0, alpha=0.35)]
                     + [fg.Line(E[:, 0], f"{f} (MSE {mse[f]:.3g})", color=fg.PALETTE[i % len(fg.PALETTE)], style="-" if i == 0 else "--",
                                width=1.0) for i, (f, E) in enumerate(estimates.items())], ylabel="x1"),
        ], max_points=300), "Première composante de l'état vrai et de son estimation par chaque filtre (MSE sur toutes les "
            "composantes et toute la série dans la légende) ; seuls les 300 premiers instants sont tracés ; un filtre en échec n'est pas tracé.")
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
        from prg.classes.linear_pks import Linear_PKS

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
            "source": "prg.classes.linear_pks.Linear_PKS",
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
        from prg.learning import back_action_lrt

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
            if y is not None:
                Y = np.asarray(y, dtype=float).reshape(-1, 1)
            else:
                import pandas as pd

                df = pd.read_csv(y_path)
                ycols = [c for c in df.columns if str(c).lower().startswith("y")] or list(df.select_dtypes("number").columns[-dim_y:])
                Y = df[ycols].to_numpy(dtype=float)
            if Y.shape[1] != dim_y:
                raise ValueError(f"Les observations ont {Y.shape[1]} colonne(s), dim_y = {dim_y}.")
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
            "source": "prg.learning.back_action_lrt (EM partiel + polissage BFGS)",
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
        from prg import Linear_PKF, NonLinear_EPKF, NonLinear_PPF, NonLinear_UPKF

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
        data = [(k, None, np.array([[v]])) for k, v in enumerate(Y)]
        f = makers[filter]()
        out = f.process_N_data(None, data_generator=iter(data))
        E = np.vstack([np.asarray(o[4]).ravel() for o in out])
        cols = {f"E_x{i + 1}": E[:, i] for i in range(E.shape[1])}
        res = {
            "fichier": save_table("pkf_filtrage", cols), "modele": name, "filtre": filter, "N": int(len(Y)),
            "n_manquants": int(np.isnan(Y).sum()),
            "E_X_derniers": to_list(E[-5:].ravel()),
            "note": "Les valeurs manquantes (null) sont traitées par prédiction seule.",
            "source": "prg (awesomepkf)",
            "articles": [PAPER_NL],
            "logiciel": SOFTWARE,
        }
        fg.attach(res, lambda: fg.timeseries("pkf_filtrage", f"Filtrage ({filter}) : {name}", [
            fg.Panel([fg.Line(Y, color=fg.PALETTE[1])], ylabel="y (observé)"),
            fg.Panel([fg.Line(E[:, i], f"E[x{i + 1} | Y_1..n]", color=fg.PALETTE[i % len(fg.PALETTE)]) for i in range(min(4, E.shape[1]))],
                     ylabel="X estimé"),
        ]), "Observations et estimation filtrée des composantes de l'état caché (quatre au plus).")
        return finish(res, col)
