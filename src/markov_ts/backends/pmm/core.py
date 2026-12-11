"""Façade « agent » de pmmforecast (chaînes de Markov couples gaussiennes 1D).

Chaque fonction renvoie un dictionnaire JSON-sérialisable, avec :
- les résultats numériques calculés par la bibliothèque (jamais « de tête ») ;
- une ``interpretation`` courte et prudente ;
- les ``hypotheses`` du modèle, pour que l'agent les rappelle ;
- la ``source`` (fonction de la bibliothèque et article) à citer.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pmmforecast.analysis import TheoreticalMSE
from pmmforecast.inference import (
    PMMFilter1D,
    PMMPredictor1D,
    aic_bic,
    bootstrap_lrt_p_value,
    compute_standard_errors,
    confidence_intervals,
    estimate_pmm_from_moments,
    estimate_pmm_mle,
    estimate_pmm_mle_y_only,
    jarque_bera_test,
    likelihood_ratio_test_hmm_vs_pmm,
    ljung_box_test,
    neg_log_likelihood_xy,
    neg_log_likelihood_y_only,
    pmm_goodness_of_fit,
    standardise,
)
from pmmforecast.models import REFERENCE_MODELS, ParamPMM, PMMSimulator1D
from pmmforecast.utils.exceptions import ParamPMMError
from scipy import stats

from ... import figures as fg
from ...common import finish, guarded, load_series, maybe_inline, save_table, standardize_nan, to_list

PAPER = (
    "M. Escudier, I. Abdelkefi, C. Fernandes, W. Pieczynski. Forecasting with Pairwise Gaussian "
    "Markov Models. IEEE CMCSI 2023. doi:10.1109/MCSI60294.2023.00009 (HAL hal-04450999, arXiv 2402.07532)"
)
HYPOTHESES = (
    "Modèle PMM 1D gaussien stationnaire, de moyenne nulle et de variance unité : (X, Y) est conjointement "
    "markovien, de covariance de (X1, Y1, X2, Y2) entièrement fixée par (a, b, c, d, e). "
    "Les séries fournies sont centrées-réduites avant traitement. Cas HMM : c = a·b², d = e = a·b."
)
X_NON_INTERPRETABLE = (
    "Non renvoyé : les paramètres ont été estimés sur Y seul. Ils ne sont identifiables qu'à une famille "
    "de dimension 2 près, donc l'estimation et la prévision de X n'ont pas de sens. Seul Y est interprétable."
)
X_VALID_IF = (
    "Les valeurs de X n'ont de sens que si les paramètres sont connus ou ont été estimés avec X observé "
    "(pmm_fit en méthode 'mle' ou 'moments'). S'ils viennent de 'mle_y_only', relancer avec "
    "params_from_y_only=true."
)
PARAM_NAMES = ("a", "b", "c", "d", "e")
PARAM_MEANING = {
    "a": "Cov(X_n, X_{n+1})",
    "b": "Cov(X_n, Y_n)",
    "c": "Cov(Y_n, Y_{n+1})",
    "d": "Cov(X_n, Y_{n+1})",
    "e": "Cov(Y_n, X_{n+1})",
}


# --------------------------------------------------------------------------- helpers


def _params(a: float, b: float, c: float, d: float, e: float) -> ParamPMM:
    try:
        return ParamPMM(float(a), float(b), float(c), float(d), float(e))
    except ParamPMMError as exc:
        raise ValueError(f"Tuple (a, b, c, d, e) = {(a, b, c, d, e)} invalide : {exc}") from exc


def _fmt(p: ParamPMM) -> str:
    return "(" + ", ".join(f"{v:.3g}" for v in p.get_abcde()) + ")"


def _hmm_projection(p: ParamPMM) -> ParamPMM | None:
    a, b = p.get_a(), p.get_b()
    try:
        return ParamPMM(a, b, a * b * b, a * b, a * b)
    except ParamPMMError:
        return None


def _describe(p: ParamPMM) -> dict[str, Any]:
    A = p.get_a_matrix()
    eig = np.linalg.eigvals(A)
    rho = float(np.max(np.abs(eig)))
    bbt = p.get_bbt()
    a, b, c, d, e = p.get_abcde()
    dist_hmm = float(np.sqrt((c - a * b * b) ** 2 + (d - a * b) ** 2 + (e - a * b) ** 2))
    return {
        "parametres": dict(zip(PARAM_NAMES, (round(float(v), 6) for v in p.get_abcde()), strict=True)),
        "est_un_hmm": bool(p.is_hmm()) or dist_hmm < 1e-9,
        "distance_a_la_variete_hmm": round(dist_hmm, 6),
        "matrice_transition_A": np.round(A, 6).tolist(),
        "rayon_spectral_A": round(rho, 6),
        "covariance_bruit_BBt": np.round(bbt, 6).tolist(),
        "det_BBt": float(np.linalg.det(bbt)),
        "melange_lent": rho > 0.95,
    }


def _xy(
    x: list[float | None] | None,
    x_path: str | None,
    x_column: str | int | None,
    y: list[float | None] | None,
    y_path: str | None,
    y_column: str | int | None,
) -> tuple[np.ndarray | None, np.ndarray]:
    yy = load_series(y, y_path, y_column, "y")
    xx = None
    if x is not None or x_path is not None:
        xx = load_series(x, x_path, x_column, "x")
        if xx.shape != yy.shape:
            raise ValueError(f"x et y doivent avoir la même longueur ({xx.size} ≠ {yy.size}).")
    return xx, yy


def _require_complete(arr: np.ndarray, name: str) -> None:
    if np.isnan(arr).any():
        raise ValueError(
            f"{name} contient des valeurs manquantes : cette méthode exige (X, Y) complets. "
            "Utiliser l'estimation à partir de Y seul (méthode 'mle_y_only'), qui tolère les trous."
        )


# --------------------------------------------------------------------------- outils


def reference_models() -> dict[str, Any]:
    """Modèles de référence de la bibliothèque (tuples canoniques et leur justification)."""
    out = []
    for m in REFERENCE_MODELS.values() if isinstance(REFERENCE_MODELS, dict) else REFERENCE_MODELS:
        out.append({"nom": m.name, "parametres": dict(zip(PARAM_NAMES, m.tuple, strict=True)), "justification": m.rationale})
    return {"modeles": out, "source": "pmmforecast.models.reference_models"}


def check_model(a: float, b: float, c: float, d: float, e: float) -> dict[str, Any]:
    with guarded() as col:
        p = _params(a, b, c, d, e)
        res = _describe(p)
        h = _hmm_projection(p)
        res["projection_hmm"] = None if h is None else dict(zip(PARAM_NAMES, (round(v, 6) for v in h.get_abcde()), strict=True))
        res["signification_parametres"] = PARAM_MEANING
        res["hypotheses"] = HYPOTHESES
        res["source"] = "pmmforecast.models.ParamPMM"
        return finish(res, col, [p.get_abcde()])


def simulate(
    a: float, b: float, c: float, d: float, e: float, n_samples: int = 500, seed: int | None = 0
) -> dict[str, Any]:
    if not 2 <= n_samples <= 5_000_000:
        raise ValueError("n_samples doit être entre 2 et 5 000 000.")
    with guarded() as col:
        p = _params(a, b, c, d, e)
        sim = PMMSimulator1D(p, n_samples, seed=seed)
        z = np.array(list(sim.simulate_generator()), dtype=float).reshape(n_samples, -1)
        x, y = z[:, 0], z[:, 1]
        path = save_table("pmm_simulation", {"x": x, "y": y})
        lag1 = lambda u, v: float(np.mean(u[:-1] * v[1:]))  # noqa: E731
        emp = {"a": lag1(x, x), "b": float(np.mean(x * y)), "c": lag1(y, y), "d": lag1(x, y), "e": lag1(y, x)}
        res = {
            "fichier": path,
            "graine": sim.get_seed(),
            "n_samples": n_samples,
            "x": maybe_inline(x),
            "y": maybe_inline(y),
            "covariances_empiriques": {k: round(v, 4) for k, v in emp.items()},
            "parametres_vrais": dict(zip(PARAM_NAMES, p.get_abcde(), strict=True)),
            "source": "pmmforecast.models.PMMSimulator1D",
        }
        fg.attach(res, lambda: fg.timeseries("pmm_simulation", f"PMM simulé, (a,b,c,d,e) = {_fmt(p)}", [
            fg.Panel([fg.Line(x, color=fg.PALETTE[0])], ylabel="X (caché)"),
            fg.Panel([fg.Line(y, color=fg.PALETTE[1])], ylabel="Y (observé)"),
        ]), "Trajectoires simulées de l'état caché X (en haut) et de l'observation Y (en bas).")
        return finish(res, col, [p.get_abcde()])


def fit(
    y: list[float | None] | None = None,
    y_path: str | None = None,
    y_column: str | int | None = None,
    x: list[float | None] | None = None,
    x_path: str | None = None,
    x_column: str | int | None = None,
    method: str = "auto",
    n_restarts: int = 5,
    alpha: float = 0.05,
) -> dict[str, Any]:
    with guarded() as col:
        xx, yy = _xy(x, x_path, x_column, y, y_path, y_column)
        x_ignored = None
        if method == "auto":
            method = "mle" if xx is not None and not np.isnan(xx).any() and not np.isnan(yy).any() else "mle_y_only"
            if xx is not None and method == "mle_y_only":
                n_nan = int(np.isnan(xx).sum() + np.isnan(yy).sum())
                x_ignored = (
                    f"X fourni mais NON utilisé : x et y ont {n_nan} valeur(s) manquante(s) en tout, et seule la "
                    "méthode mle_y_only (Y seul) les traite. Pour estimer avec X, fournir des séries complètes "
                    "(method='mle')."
                )
        res: dict[str, Any] = {"methode": method, "n_obs": int(np.isfinite(yy).sum())}
        if x_ignored:
            res["x_ignore"] = x_ignored
        if method in ("moments", "mle"):
            if xx is None:
                raise ValueError(f"La méthode '{method}' exige X observé. Fournir x, ou choisir 'mle_y_only'.")
            _require_complete(xx, "x")
            _require_complete(yy, "y")
            if method == "moments":
                p = estimate_pmm_from_moments(xx, yy)
                res["source"] = "pmmforecast.inference.estimate_pmm_from_moments"
            else:
                p, opt = estimate_pmm_mle(xx, yy)
                xs, ys = standardise(xx), standardise(yy)
                theta = np.array(p.get_abcde())
                nll = float(neg_log_likelihood_xy(theta, xs, ys))
                try:
                    se, _ = compute_standard_errors(neg_log_likelihood_xy, theta, (xs, ys))
                    ci = confidence_intervals(theta, se, alpha=alpha)
                    res["erreurs_standard"] = dict(zip(PARAM_NAMES, to_list(se), strict=True))
                    res[f"intervalles_confiance_{100 * (1 - alpha):g}pct"] = {
                        k: to_list(ci[i]) for i, k in enumerate(PARAM_NAMES)
                    }
                except np.linalg.LinAlgError:
                    res["erreurs_standard"] = "Hessien singulier : modèle mal identifié sur ces données."
                aic, bic = aic_bic(-nll, 5, xs.size)
                res.update(log_vraisemblance=-nll, aic=aic, bic=bic, convergence=bool(opt.success))
                res["source"] = "pmmforecast.inference.estimate_pmm_mle (+ compute_standard_errors)"
        elif method == "mle_y_only":
            p, opt = estimate_pmm_mle_y_only(yy, n_restarts=n_restarts)
            ys, _, _ = standardize_nan(yy)
            nll = float(neg_log_likelihood_y_only(np.array(p.get_abcde()), ys))
            aic, bic = aic_bic(-nll, 5, int(np.isfinite(ys).sum()))
            res.update(log_vraisemblance=-nll, aic=aic, bic=bic, convergence=bool(opt.success))
            res["identifiabilite"] = (
                "FAIBLE : à partir de Y seul, la loi ne dépend que de c, tr(A) et det(A). Un ensemble de "
                "dimension 2 de tuples (dont (b,d,e)→−(b,d,e) et d↔e) a la même vraisemblance. Le tuple "
                "estimé n'est PAS interprétable en soi ; seules les prévisions de Y le sont."
            )
            res["consigne_suite"] = "Pour pmm_filter et pmm_forecast avec ces paramètres, passer params_from_y_only=true."
            res["source"] = "pmmforecast.inference.estimate_pmm_mle_y_only (vraisemblance de Kalman)"
        else:
            raise ValueError("method doit valoir 'auto', 'moments', 'mle' ou 'mle_y_only'.")
        res["modele"] = _describe(p)
        if method == "mle_y_only":  # non identifiable : ne pas suggérer de conclusion HMM / PMM
            res["modele"].pop("distance_a_la_variete_hmm", None)
            res["modele"]["est_un_hmm"] = "non déterminable à partir de Y seul (utiliser pmm_lrt_hmm_vs_pmm avec X observé)"
        res["hypotheses"] = HYPOTHESES
        res["article"] = PAPER
        return finish(res, col, [p.get_abcde()])


def lrt_hmm_vs_pmm(
    x: list[float | None] | None = None,
    y: list[float | None] | None = None,
    x_path: str | None = None,
    y_path: str | None = None,
    x_column: str | int | None = None,
    y_column: str | int | None = None,
    n_bootstrap: int = 0,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    with guarded() as col:
        xx, yy = _xy(x, x_path, x_column, y, y_path, y_column)
        if xx is None:
            raise ValueError(
                "Le test HMM contre PMM de pmmforecast exige X et Y observés conjointement. "
                "Avec Y seul, les paramètres sont faiblement identifiables : le test n'est pas disponible."
            )
        _require_complete(xx, "x")
        _require_complete(yy, "y")
        if n_bootstrap * xx.size > 20_000_000:
            raise ValueError(f"Bootstrap trop long : {n_bootstrap} tirages sur {xx.size} points (longueur × n_bootstrap "
                             "≤ 20 000 000, soit quelques minutes) ; réduire n_bootstrap ou se fier au χ² (série longue).")
        r = likelihood_ratio_test_hmm_vs_pmm(xx, yy)
        res: dict[str, Any] = {
            "statistique": r.statistic,
            "ddl": r.df,
            "p_valeur_asymptotique_chi2": r.p_value,
            "log_vraisemblance_pmm": r.log_likelihood_pmm,
            "log_vraisemblance_hmm": r.log_likelihood_hmm,
            "aic": {"pmm": r.aic_pmm, "hmm": r.aic_hmm, "prefere": r.preferred_by_aic},
            "bic": {"pmm": r.bic_pmm, "hmm": r.bic_hmm, "prefere": r.preferred_by_bic},
            "modele_pmm_estime": _describe(r.pmm_params),
            "modele_hmm_estime": _describe(r.hmm_params),
            "n_obs": r.n_obs,
        }
        p_used = r.p_value
        if n_bootstrap > 0:
            t_obs, p_boot, _ = bootstrap_lrt_p_value(xx, yy, n_bootstrap=n_bootstrap, seed=seed)
            res["p_valeur_bootstrap"] = p_boot
            res["n_bootstrap"] = n_bootstrap
            p_used = p_boot
        elif r.n_obs < 200:
            res["conseil"] = "Série courte (< 200) : relancer avec n_bootstrap ≥ 200, l'approximation χ² y est fragile."
        rejet = p_used < alpha
        res["decision"] = (
            f"H0 (HMM) rejetée au niveau {alpha} : la chaîne couple apporte une dépendance significative."
            if rejet
            else f"H0 (HMM) non rejetée au niveau {alpha} : rien n'indique qu'il faille un PMM (ce n'est pas une preuve que le HMM est vrai)."
        )
        res["hypotheses"] = HYPOTHESES + " Test de Wilks : H0 = HMM (2 paramètres), H1 = PMM (5 paramètres), χ²(3)."
        res["source"] = "pmmforecast.inference.likelihood_ratio_test_hmm_vs_pmm / bootstrap_lrt_p_value"
        res["article"] = PAPER
        return finish(res, col, [r.pmm_params.get_abcde(), r.hmm_params.get_abcde()])


def diagnostics(
    a: float,
    b: float,
    c: float,
    d: float,
    e: float,
    x: list[float | None] | None = None,
    y: list[float | None] | None = None,
    x_path: str | None = None,
    y_path: str | None = None,
    x_column: str | int | None = None,
    y_column: str | int | None = None,
    n_lags: int = 10,
    alpha: float = 0.05,
) -> dict[str, Any]:
    with guarded() as col:
        p = _params(a, b, c, d, e)
        xx, yy = _xy(x, x_path, x_column, y, y_path, y_column)
        if xx is None:
            raise ValueError("Les diagnostics d'innovations exigent X et Y. Pour Y seul, utiliser pmm_normality_check.")
        _require_complete(xx, "x")
        _require_complete(yy, "y")
        g = pmm_goodness_of_fit(xx, yy, p, n_lags=n_lags)
        res = {
            "ljung_box_p": {"x": g.ljung_box_x_p, "y": g.ljung_box_y_p},
            "jarque_bera_p": {"x": g.jarque_bera_x_p, "y": g.jarque_bera_y_p},
            "n_lags": n_lags,
            "bien_specifie": bool(g.is_well_specified(alpha)),
            "lecture": (
                "Ljung-Box faible → innovations autocorrélées (dynamique mal décrite). "
                "Jarque-Bera faible → innovations non gaussiennes (envisager un modèle à copules : awesomePMC)."
            ),
            "source": "pmmforecast.inference.pmm_goodness_of_fit",
        }
        return finish(res, col, [p.get_abcde()])


def normality_check(
    y: list[float | None] | None = None,
    y_path: str | None = None,
    y_column: str | int | None = None,
    n_lags: int = 10,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Tests rapides sur une série seule : normalité marginale et autocorrélation."""
    with guarded() as col:
        yy = load_series(y, y_path, y_column, "y")
        obs = yy[np.isfinite(yy)]
        jb = float(jarque_bera_test(obs))
        lb = float(ljung_box_test(obs, n_lags=n_lags))
        res = {
            "n_obs": int(obs.size),
            "n_manquants": int(np.isnan(yy).sum()),
            "asymetrie": float(stats.skew(obs)),
            "kurtosis_exces": float(stats.kurtosis(obs)),
            "jarque_bera_p": jb,
            "ljung_box_p": lb,
            "autocorrelation_lag1": float(np.corrcoef(obs[:-1], obs[1:])[0, 1]),
            "marginale_compatible_gaussienne": jb >= alpha,
            "lecture": (
                "La normalité marginale est nécessaire, mais pas suffisante, pour un PMM gaussien. "
                "Une série très non gaussienne relève plutôt des chaînes à copules (awesomePMC). "
                "Une forte autocorrélation, ou une tendance, peut aussi exiger une stationnarisation "
                "préalable (différenciation, désaisonnalisation)."
            ),
            "source": "pmmforecast.inference.jarque_bera_test / ljung_box_test",
        }
        fg.attach(res, lambda: fg.normality("pmm_normalite", f"Examen de la série ({obs.size} observations)", obs, max(n_lags, 20)),
                  "Histogramme et gaussienne ajustée, droite de Henry (points alignés = marginale gaussienne), "
                  "autocorrélations avec la bande ±1,96/√n d'un bruit blanc.")
        return finish(res, col)


def filter_series(
    a: float,
    b: float,
    c: float,
    d: float,
    e: float,
    y: list[float | None] | None = None,
    y_path: str | None = None,
    y_column: str | int | None = None,
    params_from_y_only: bool = False,
) -> dict[str, Any]:
    with guarded() as col:
        p = _params(a, b, c, d, e)
        yy = load_series(y, y_path, y_column, "y")
        z, mu, sd = standardize_nan(yy)
        st = PMMFilter1D(None, p, z.size).filter_state(z)
        ex, vx = st.mean[:, 0], st.cov[:, 0, 0]
        y_hat = st.mean[:, 1] * sd + mu  # = y observé, ou prédiction si manquant
        table = {"y": yy, "y_complete": y_hat, "observe": st.observed}
        if not params_from_y_only:
            table |= {"E_X_sachant_Y": ex, "Var_X_sachant_Y": vx}
        path = save_table("pmm_filtrage", table)
        res: dict[str, Any] = {
            "fichier": path,
            "n": int(z.size),
            "n_manquants": int((~st.observed).sum()),
        }
        if params_from_y_only:
            res["x"] = X_NON_INTERPRETABLE
        else:
            res["E_X_sachant_Y"] = maybe_inline(ex)
            res["Var_X_sachant_Y"] = maybe_inline(vx)
            res["x_valable_si"] = X_VALID_IF
        res |= {
            "valeurs_manquantes_predites": {
                int(i): round(float(y_hat[i]), 6) for i in np.where(~st.observed)[0][:200]
            },
            "log_vraisemblance": -st.nll,
            "echelle": f"X est en unités réduites (variance 1). Y est restitué à son échelle (moyenne {mu:.4g}, écart-type {sd:.4g}).",
            "source": "pmmforecast.inference.PMMFilter1D.filter_state",
        }

        def _fig() -> str:
            miss = np.where(~st.observed, y_hat, np.nan)
            panels = [fg.Panel([fg.Line(yy, "Y observé", color=fg.PALETTE[1]),
                                fg.Line(miss, "valeurs manquantes prédites", kind="dots", color=fg.PALETTE[3])], ylabel="Y")]
            if not params_from_y_only:
                sx = 2 * np.sqrt(vx)
                panels.insert(0, fg.Panel([fg.Line((ex - sx, ex + sx), "± 2 écarts-types", kind="band", color=fg.PALETTE[0]),
                                           fg.Line(ex, "E[X_n | Y_1..n]", color=fg.PALETTE[0])], ylabel="X (réduit)"))
            return fg.timeseries("pmm_filtrage", f"Filtrage PMM, (a,b,c,d,e) = {_fmt(p)}", panels)

        fg.attach(res, _fig, ("Observations Y, valeurs manquantes prédites" + (
            "." if params_from_y_only else ", et estimation filtrée de X avec sa bande à ± 2 écarts-types.")))
        return finish(res, col, [p.get_abcde()])


def forecast(
    a: float,
    b: float,
    c: float,
    d: float,
    e: float,
    horizon: int,
    y: list[float | None] | None = None,
    y_path: str | None = None,
    y_column: str | int | None = None,
    level: float = 0.95,
    params_from_y_only: bool = False,
) -> dict[str, Any]:
    if not 1 <= horizon <= 10_000:
        raise ValueError("horizon doit être entre 1 et 10 000.")
    with guarded() as col:
        p = _params(a, b, c, d, e)
        yy = load_series(y, y_path, y_column, "y")
        z, mu, sd = standardize_nan(yy)
        mean, cov = PMMFilter1D(None, p, z.size).forecast(z, horizon)
        q = float(stats.norm.ppf(0.5 + level / 2))
        y_m = mean[:, 1] * sd + mu
        y_s = np.sqrt(cov[:, 1, 1]) * sd
        table = {"pas": np.arange(1, horizon + 1), "y_prevu": y_m, "y_ecart_type": y_s,
                 "y_bas": y_m - q * y_s, "y_haut": y_m + q * y_s}
        if not params_from_y_only:
            table |= {"x_prevu": mean[:, 0], "x_ecart_type": np.sqrt(cov[:, 0, 0])}
        path = save_table("pmm_prevision", table)
        res: dict[str, Any] = {
            "fichier": path,
            "horizon": horizon,
            "niveau": level,
            "y_prevu": to_list(y_m[:200]),
            "y_intervalle": [[round(float(lo), 6), round(float(hi), 6)] for lo, hi in zip(y_m - q * y_s, y_m + q * y_s, strict=True)][:200],
        }
        if horizon > 200:
            res["tronque"] = (f"Seuls les 200 premiers pas (sur {horizon}) figurent ici : la prévision complète, "
                              "jusqu'au dernier pas, est dans le fichier.")
            res["y_prevu_dernier_pas"] = round(float(y_m[-1]), 6)
        if params_from_y_only:
            res["x"] = X_NON_INTERPRETABLE
        else:
            res["x_prevu_reduit"] = to_list(mean[:200, 0])
            res["x_valable_si"] = X_VALID_IF
        res["note"] = (
            "Intervalles gaussiens conditionnels aux paramètres : ils ignorent l'incertitude d'estimation. "
            "À long horizon, la prévision revient vers la moyenne de la série."
        )
        res["source"] = "pmmforecast.inference.PMMFilter1D.forecast"

        def _fig() -> str:
            n = yy.size
            L = min(n, max(60, 4 * horizon))
            xf = np.arange(n, n + horizon)
            return fg.timeseries("pmm_prevision", f"Prévision PMM à {horizon} pas, (a,b,c,d,e) = {_fmt(p)}", [fg.Panel([
                fg.Line(yy[n - L:], "historique", x=np.arange(n - L, n), color=fg.PALETTE[5]),
                fg.Line((y_m - q * y_s, y_m + q * y_s), f"intervalle à {level:.0%}", kind="band", x=xf, color=fg.PALETTE[0]),
                fg.Line(y_m, "prévision", x=xf, color=fg.PALETTE[0], width=1.8),
            ], ylabel="Y", extra={"vline": (n - 0.5, "début de la prévision")})], max_points=10_000)

        fg.attach(res, _fig, f"Fin de l'historique de Y, prévision à 1..{horizon} pas et intervalle de prévision à {level:.0%}.")
        return finish(res, col, [p.get_abcde()])


def theoretical_mse(
    a: float,
    b: float,
    c: float,
    d: float,
    e: float,
    n_samples: int = 80,
    start_predict_index: int = 40,
    compare_with_hmm: bool = True,
) -> dict[str, Any]:
    """MSE théorique exacte (forme fermée) du filtre-prédicteur, et surcoût d'un filtre HMM mal spécifié."""
    if not 2 <= n_samples <= 200_000 or not 0 <= start_predict_index < n_samples:
        raise ValueError("Il faut 2 ≤ n_samples ≤ 200 000 et 0 ≤ start_predict_index < n_samples.")
    with guarded() as col:
        p = _params(a, b, c, d, e)
        t = TheoreticalMSE(p, n_samples, start_predict_index)
        th, th_s = t.compute_th_mse_for_pmm()
        s = start_predict_index + 1
        res: dict[str, Any] = {
            "mse_filtrage_X_moyenne": float(th[:s].mean()),
            "mse_filtrage_X_asymptotique": float(th[s - 1]),
            "mse_prediction_X_moyenne": float(th[s:].mean()) if s < n_samples else None,
            "mse_prediction_Y_moyenne": float(th_s[s:, 1, 1].mean()) if s < n_samples else None,
            "mse_X_par_instant": maybe_inline(th),
        }
        h = None
        if compare_with_hmm and not p.is_hmm():
            h = _hmm_projection(p)
            if h is None:
                res["comparaison_hmm"] = "La projection HMM (c=ab², d=e=ab) de ce modèle n'est pas un modèle valide."
            else:
                diff = t.compute_instant_mse_diff_vs(h)
                res["comparaison_hmm"] = {
                    "modele_hmm": dict(zip(PARAM_NAMES, h.get_abcde(), strict=True)),
                    "mse_prediction_X_moyenne_filtre_hmm": float((th + diff)[s:].mean()) if s < n_samples else None,
                    "surcout_moyen_prediction": float(diff[s:].mean()) if s < n_samples else None,
                    "surcout_moyen_filtrage": float(diff[:s].mean()),
                }
        res["path_fichier"] = save_table("pmm_mse_theorique", {"mse_X": th, "mse_Y": th_s[:, 1, 1]})
        res["source"] = "pmmforecast.analysis.TheoreticalMSE (éq. 18–24 de l'article)"
        res["article"] = PAPER
        lines = [fg.Line(th, "PMM (bien spécifié)", color=fg.PALETTE[0], width=1.8)]
        if h is not None:
            lines.append(fg.Line(th + diff, "filtre HMM mal spécifié", color=fg.PALETTE[1], style="--", width=1.8))
        fg.attach(res, lambda: fg.timeseries("pmm_mse_theorique", f"MSE théorique sur X, (a,b,c,d,e) = {_fmt(p)}", [
            fg.Panel(lines, ylabel="MSE de X", extra={"vline": (start_predict_index + 0.5, "début de la prévision")})
        ], max_points=10_000), "MSE théorique exacte sur X à chaque instant : filtrage avant la ligne pointillée, prédiction après"
            + (" ; en tirets, le filtre HMM mal spécifié." if h is not None else "."))
        return finish(res, col, [p.get_abcde()] + ([h.get_abcde()] if h is not None else []))


def reproduce_table1(n_exp: int = 1000, seed0: int = 0) -> dict[str, Any]:
    """Reproduit la Table 1 de l'article CMCSI 2023 : forme fermée + Monte-Carlo."""
    if not 0 <= n_exp <= 100_000:
        raise ValueError("n_exp doit être entre 0 et 100 000.")
    a, b = 0.9, -0.2
    paper = {"hmm": 0.817, "pmm": 0.575}
    n, s = 80, 40
    with guarded() as col:
        pmm = _params(a, b, a * b * b, a * b - 0.2, a * b - 0.4)
        hmm = _hmm_projection(pmm)
        assert hmm is not None
        t = TheoreticalMSE(pmm, n, s)
        th, _ = t.compute_th_mse_for_pmm()
        diff = t.compute_instant_mse_diff_vs(hmm)
        theo = {"pmm": float(th[s + 1 :].mean()), "hmm": float((th + diff)[s + 1 :].mean())}
        res: dict[str, Any] = {
            "modele": {"a": a, "b": b, "c": a * b * b, "d": a * b - 0.2, "e": a * b - 0.4},
            "protocole": f"n_samples={n}, prévision à partir de l'indice {s}, MSE de prédiction de X moyennée sur la zone de prévision",
            "article_table1": paper,
            "forme_fermee": theo,
        }
        if n_exp > 0:
            mp, mh = np.zeros(n_exp), np.zeros(n_exp)
            for k in range(n_exp):
                ph = PMMPredictor1D(pmm, hmm, hmm, n, s)
                ph.set_seed(seed0 + k)
                mh[k] = ph.run(exp_id=k)[0]
                pp = PMMPredictor1D(pmm, pmm, pmm, n, s)
                pp.set_seed(seed0 + k)
                mp[k] = pp.run(exp_id=k)[0]
            res["monte_carlo"] = {
                "n_exp": n_exp,
                "pmm": float(mp.mean()),
                "hmm": float(mh.mean()),
                "erreur_standard_pmm": float(mp.std(ddof=1) / np.sqrt(n_exp)) if n_exp > 1 else None,
                "erreur_standard_hmm": float(mh.std(ddof=1) / np.sqrt(n_exp)) if n_exp > 1 else None,
            }
        gain = 100 * (theo["hmm"] - theo["pmm"]) / theo["hmm"]
        res["conclusion"] = (
            f"Le prédicteur PMM bien spécifié réduit la MSE de prédiction de {gain:.1f} % (forme fermée) "
            "par rapport au prédicteur HMM sur ce modèle."
        )
        res["source"] = "pmmforecast.inference.PMMPredictor1D, pmmforecast.analysis.TheoreticalMSE ; test pmmforecast/tests/test_paper_reproduction.py"
        res["article"] = PAPER
        vals = {"PMM forme fermée": theo["pmm"], "HMM forme fermée": theo["hmm"]}
        if n_exp > 0:
            vals |= {"PMM Monte-Carlo": res["monte_carlo"]["pmm"], "HMM Monte-Carlo": res["monte_carlo"]["hmm"]}
        fg.attach(res, lambda: fg.bars("pmm_table1", "Table 1 de l'article CMCSI 2023 : MSE de prédiction de X", vals,
                                       "MSE de prédiction", ref={"PMM forme fermée": paper["pmm"], "HMM forme fermée": paper["hmm"]},
                                       ref_label="valeurs publiées"),
                  "MSE de prédiction PMM et HMM, en forme fermée" + (" et par Monte-Carlo" if n_exp > 0 else "")
                  + " ; losanges : valeurs publiées dans la Table 1.")
        return finish(res, col, [pmm.get_abcde(), hmm.get_abcde()])
