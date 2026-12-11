"""Façade « agent » d'awesomePMC : chaînes de Markov couples et cachées à copules, états discrets.

Un modèle se désigne par le nom d'un modèle fourni (pmc_list_models), par un texte TOML ou par un chemin.
"""

from __future__ import annotations

import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np

from ... import figures as fg
from ...common import finish, guarded, out_path, save_table, to_list

LOGGERS = ("pmcprg",)

PAPERS = [
    "S. Derrode, W. Pieczynski. Unsupervised data classification using pairwise Markov chains with automatic "
    "copulas selection. Computational Statistics & Data Analysis 63 (2013) 81–98. doi:10.1016/j.csda.2013.01.027",
    "S. Derrode, W. Pieczynski. Unsupervised classification using hidden Markov chain with unknown noise copulas "
    "and margins. Signal Processing 128 (2016) 8–17. doi:10.1016/j.sigpro.2016.03.008",
]
HYPOTHESES = (
    "Chaîne de Markov couple (PMC) ou cachée (HMC) à K états discrets. La loi de y_n sachant les états est "
    "donnée par des marges (lois scipy.stats), et la dépendance entre observations consécutives par des copules "
    "bivariées (variantes HMC-DN et PMC). Variantes : HMC-IN, HMC-IN2, HMC-DN, PMC-IN, PMC. L'estimation "
    "non supervisée (ICE, SEM) part d'un modèle initial : le résultat dépend de ce point de départ, et les "
    "étiquettes des classes ne sont définies qu'à une permutation près."
)


def _models_dir() -> Path:
    import pmcprg.pmc as pm

    return Path(pm.__file__).parent / "models"


def _load(model: str | None, model_toml: str | None):
    from pmcprg.exceptions import CopulaError, PMCError
    from pmcprg.pmc import PMCModel

    given = [v is not None for v in (model, model_toml)]
    if sum(given) != 1:
        raise ValueError("Donner exactement un modèle : 'model' (nom fourni ou chemin .toml) ou 'model_toml' (texte TOML).")
    try:
        if model_toml is not None:
            return PMCModel.from_dict(tomllib.loads(model_toml)), "TOML fourni"
        candidate = _models_dir() / f"{model}.toml"
        if candidate.exists():
            return PMCModel(candidate), model
        p = Path(model).expanduser()
        if p.suffix == ".toml" and p.exists():
            return PMCModel(p), str(p)
    except (tomllib.TOMLDecodeError, PMCError, CopulaError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Modèle invalide : {exc}") from exc
    names = ", ".join(sorted(q.stem for q in _models_dir().glob("*.toml")))
    raise ValueError(f"Modèle inconnu : {model!r}. Modèles fournis : {names} (ou un chemin vers un .toml).")


def _y(y: list[float | None] | None, y_path: str | None, d: int) -> np.ndarray:
    if (y is None) == (y_path is None):
        raise ValueError("Fournir soit y (liste de valeurs, null = manquant), soit y_path (CSV).")
    if y is not None:
        arr = np.array([np.nan if v is None else v for v in y], dtype=float)
        if d != 1:
            arr = np.atleast_2d(arr)
            if arr.shape[1] != d:
                raise ValueError(f"Le modèle est de dimension d={d} : donner y_path (CSV avec d colonnes Y).")
        return arr
    import pandas as pd

    df = pd.read_csv(Path(y_path).expanduser())
    ycols = [c for c in df.columns if str(c).upper() == "Y" or str(c).lower().startswith("y")]
    if not ycols:
        ycols = list(df.select_dtypes("number").columns[-d:])
    arr = df[ycols].to_numpy(dtype=float)
    if arr.shape[1] != d:
        raise ValueError(f"Le modèle attend d={d} colonne(s) d'observation, le fichier en fournit {arr.shape[1]} ({ycols}).")
    return arr.ravel() if d == 1 else arr


def _x_true(x_true: list[int] | None, x_path: str | None, n: int) -> np.ndarray | None:
    if x_true is None and x_path is None:
        return None
    if x_true is not None:
        X = np.asarray(x_true, dtype=int)
    else:
        import pandas as pd

        df = pd.read_csv(Path(x_path).expanduser())
        # colonne « X » (sans casse), ou la seule colonne du fichier ; jamais une colonne d'index comme « n »
        col = next((c for c in df.columns if str(c).lower() == "x"), df.columns[0] if df.shape[1] == 1 else None)
        if col is None:
            raise ValueError(f"x_path : colonne « X » des classes vraies absente ; colonnes : {list(df.columns)}")
        X = df[col].to_numpy(dtype=int)
    if X.size != n:
        raise ValueError(f"x_true a {X.size} valeurs, les observations {n}.")
    return X


def _first(Y) -> np.ndarray:
    """Première composante des observations (pour les figures)."""
    Y = np.asarray(Y, dtype=float)
    return Y.reshape(len(Y), -1)[:, 0]


def _summary(m) -> dict[str, Any]:
    raw = m.raw
    out: dict[str, Any] = {
        "nom": raw.get("model", {}).get("name"),
        "variante": str(getattr(m.variant, "value", m.variant)),
        "K": int(m.K), "d": int(m.d),
        "marges": [{k: v for k, v in b.items() if k in ("i", "j", "dist", "params")} for b in raw.get("margins", [])],
    }
    if raw.get("copulas"):
        out["copules"] = [{k: v for k, v in c.items() if k in ("i", "j", "name", "tau")} for c in raw["copulas"]]
    prior = raw.get("prior", {})
    out["loi_a_priori"] = prior
    return out


def list_models() -> dict[str, Any]:
    from pmcprg.pmc import PMCModel

    out = []
    for p in sorted(_models_dir().glob("*.toml")):
        try:
            m = PMCModel(p)
            out.append({"nom": p.stem, "titre": m.raw.get("model", {}).get("name"), "variante": str(getattr(m.variant, "value", m.variant)), "K": int(m.K), "d": int(m.d)})
        except Exception as exc:  # un fichier défectueux ne doit pas masquer les autres
            out.append({"nom": p.stem, "erreur": str(exc)})
    return {
        "modeles": out,
        "note": "pmc_get_model renvoie le TOML d'un modèle : on peut le modifier et le repasser en 'model_toml'.",
        "source": "pmcprg/pmc/models/*.toml",
    }


def get_model(model: str) -> dict[str, Any]:
    with guarded(LOGGERS) as col:
        m, name = _load(model, None)
        import tomli_w

        res = {"modele": name, "resume": _summary(m), "toml": tomli_w.dumps(m.raw), "hypotheses": HYPOTHESES}
        return finish(res, col)


def simulate(model: str | None = None, model_toml: str | None = None, N: int = 1000, seed: int | None = 0) -> dict[str, Any]:
    if not 2 <= N <= 1_000_000:
        raise ValueError("N doit être entre 2 et 1 000 000.")
    with guarded(LOGGERS) as col:
        from pmcprg.pmc import simulate as pmc_sim

        m, name = _load(model, model_toml)
        X, Y = pmc_sim(m, N, seed=seed)
        Y2 = np.asarray(Y, dtype=float)
        cols: dict[str, Any] = {"n": np.arange(N), "X": X}
        if Y2.ndim == 1:
            cols["Y"] = Y2
        else:
            cols |= {f"Y{j + 1}": Y2[:, j] for j in range(Y2.shape[1])}
        res = {
            "fichier": save_table("pmc_simulation", cols),
            "modele": name, "N": N, "graine": seed,
            "frequence_classes": {int(k): float(np.mean(X == k)) for k in range(m.K)},
            "source": "pmcprg.pmc.simulate",
        }
        fg.attach(res, lambda: fg.timeseries("pmc_simulation", f"PMC simulée : {name}", [
            fg.Panel([fg.Line(X, kind="step", color=fg.PALETTE[5])], ylabel="classe X"),
            fg.Panel([fg.Line(_first(Y2), "classe", kind="classes", labels=X)], ylabel="Y" if Y2.ndim == 1 else "Y (1re composante)"),
        ]), "Classes cachées simulées (en haut) et observations Y colorées par classe (en bas).")
        return finish(res, col)


def classify(
    model: str | None = None, model_toml: str | None = None,
    y: list[float | None] | None = None, y_path: str | None = None,
    x_true: list[int] | None = None, x_path: str | None = None,
) -> dict[str, Any]:
    with guarded(LOGGERS) as col:
        from pmcprg.pmc import classify as pmc_classify
        from pmcprg.pmc import error_rate

        m, name = _load(model, model_toml)
        Y = _y(y, y_path, m.d)
        X_hat, gamma, ll = pmc_classify(m, Y)
        cols = {"X_hat": X_hat} | {f"P_classe{k}": gamma[:, k] for k in range(gamma.shape[1])}
        res: dict[str, Any] = {
            "fichier": save_table("pmc_classification", cols),
            "modele": name,
            "N": int(len(X_hat)),
            "n_manquants": int(np.isnan(np.asarray(Y, dtype=float)).any(axis=-1).sum()) if np.ndim(Y) > 1 else int(np.isnan(Y).sum()),
            "log_vraisemblance": float(ll),
            "frequence_classes_estimees": {int(k): float(np.mean(X_hat == k)) for k in range(m.K)},
            "methode": "MPM (maximum des marginales a posteriori), valeurs manquantes intégrées exactement",
        }
        X = _x_true(x_true, x_path, len(X_hat))
        if X is not None:
            res["taux_erreur"] = float(error_rate(X, X_hat))
            res["note_taux_erreur"] = "Taux d'erreur invariant par permutation des étiquettes (appariement hongrois)."
        res["source"] = "pmcprg.pmc.classify"
        res["articles"] = PAPERS

        def _fig() -> str:
            panels = [
                fg.Panel([fg.Line(_first(Y), "classe estimée", kind="classes", labels=X_hat)], ylabel="Y"),
                fg.Panel([fg.Line(gamma[:, k], f"P(X_n = {k} | Y)", color=fg.PALETTE[k % len(fg.PALETTE)]) for k in range(gamma.shape[1])],
                         ylabel="probabilité a posteriori", ylim=(-0.05, 1.05)),
            ]
            if X is not None:
                panels.append(fg.Panel([fg.Line(X, "vraie classe", kind="step", color=fg.PALETTE[5], width=2.2, alpha=0.5),
                                        fg.Line(X_hat, "classe estimée (MPM)", kind="step", color=fg.PALETTE[1])],
                                       ylabel="classe", title=f"taux d'erreur {res['taux_erreur']:.2%}"))
            return fg.timeseries("pmc_classification", f"Classification MPM : {name}", panels)

        fg.attach(res, _fig, "Observations colorées par classe estimée, probabilités a posteriori des classes"
                  + (", et classes vraies contre estimées." if X is not None else "."))
        return finish(res, col)


def estimate(
    model: str | None = None, model_toml: str | None = None,
    y: list[float | None] | None = None, y_path: str | None = None,
    algorithm: str = "ice",
    max_iter: int = 30,
    fit_margins: bool | None = None,
    copula_candidates: list[str] | None = None,
    x_true: list[int] | None = None, x_path: str | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    if algorithm not in ("ice", "sem"):
        raise ValueError("algorithm doit valoir 'ice' ou 'sem'.")
    if not 1 <= max_iter <= 500:
        raise ValueError("max_iter doit être entre 1 et 500.")
    with guarded(LOGGERS) as col:
        import tomli_w
        from pmcprg.pmc import classify as pmc_classify
        from pmcprg.pmc import error_rate, ice, sem

        m, name = _load(model, model_toml)
        Y = _y(y, y_path, m.d)
        n = len(Y)
        if n > 200_000:
            raise ValueError("Série trop longue pour un appel interactif (> 200 000 points).")
        cfg: dict[str, Any] = {"max_iter": max_iter}
        if fit_margins is not None:
            cfg["fit_margins"] = fit_margins
            margins_fitted, margins_from = bool(fit_margins), "argument fit_margins"
        else:
            # Même ordre de résolution que pmcprg (_parse_ice_cfg / _parse_sem_cfg) :
            # section [ice] du TOML, puis [sem] pour SEM, sinon False.
            toml_cfg = dict(m.ice_config())
            if algorithm == "sem":
                toml_cfg.update(m.sem_config())
            margins_fitted = bool(toml_cfg.get("fit_margins", False))
            margins_from = "TOML" if "fit_margins" in toml_cfg else "défaut de pmcprg (False)"
        if copula_candidates:
            cfg["candidates"] = copula_candidates
        if algorithm == "sem":
            cfg["sem_seed"] = seed
        t0 = time.perf_counter()
        fitted, trace = (ice if algorithm == "ice" else sem)(m, Y, cfg)
        dt = time.perf_counter() - t0
        toml_text = tomli_w.dumps(fitted.raw)
        path = out_path("pmc_modele_estime", ".toml")
        path.write_text(toml_text, encoding="utf-8")
        n_it = len(trace.log_liks)
        res: dict[str, Any] = {
            "algorithme": algorithm.upper(),
            "modele_initial": name,
            "iterations": n_it,
            "arret_avant_max_iter": n_it < max_iter,
            "log_vraisemblance_trajectoire": to_list(np.asarray(trace.log_liks), 3)[-10:],
            "duree_s": round(dt, 2),
            "modele_estime": _summary(fitted),
            "marges_reestimees": margins_fitted,
            "marges_reestimees_selon": margins_from,
            "fichier_toml": str(path),
            "toml": toml_text if len(toml_text) < 6000 else "(voir fichier_toml)",
        }
        fam = trace.family_history[-1] if len(trace.family_history) else None
        if fam is not None and any(str(f) for row in fam for f in row):
            res["copules_selectionnees"] = [[str(f) for f in row] for row in fam]
        if getattr(trace, "degenerate", None):
            res["degenerescences"] = [str(d) for d in trace.degenerate][:5]
        X = _x_true(x_true, x_path, n)
        if X is not None:
            X_hat, _, _ = pmc_classify(fitted, Y)
            res["taux_erreur_apres_estimation"] = float(error_rate(X, X_hat))
        res["avertissement"] = (
            f"À dire à l'utilisateur : estimation non supervisée partie du modèle initial « {name} » ; le résultat "
            "(classes, copules, marges) dépend de ce point de départ et peut correspondre à un optimum local. "
            "Pour s'en assurer, relancer depuis un autre modèle initial et comparer les log-vraisemblances."
        )
        if not margins_fitted:
            res["avertissement_marges"] = (
                "Marges figées : leurs paramètres sont ceux du modèle initial, seules la loi a priori (et les "
                "copules, selon la variante) ont été réestimées. Relancer avec fit_margins=true pour réestimer "
                "aussi les marges."
            )
        res["hypotheses"] = HYPOTHESES
        res["source"] = f"pmcprg.pmc.{algorithm}"
        res["articles"] = PAPERS
        fg.attach(res, lambda: fg.timeseries("pmc_estimation", f"Estimation {algorithm.upper()} depuis « {name} »", [
            fg.Panel([fg.Line(np.asarray(trace.log_liks, dtype=float), x=np.arange(1, n_it + 1), color=fg.PALETTE[0], width=1.8)],
                     ylabel="log-vraisemblance"),
        ], xlabel="itération"), f"Log-vraisemblance au fil des itérations de {algorithm.upper()}.")
        return finish(res, col)


def forecast(
    model: str | None = None, model_toml: str | None = None,
    y: list[float | None] | None = None, y_path: str | None = None,
    horizon: int = 5,
) -> dict[str, Any]:
    if not 1 <= horizon <= 1000:
        raise ValueError("horizon doit être entre 1 et 1 000.")
    with guarded(LOGGERS) as col:
        from pmcprg.pmc import forecast as pmc_forecast

        m, name = _load(model, model_toml)
        Y = _y(y, y_path, m.d)
        f = pmc_forecast(m, Y, horizon)
        res = {
            "modele": name, "horizon": horizon,
            "moyenne": to_list(np.asarray(f.mean).ravel()),
            "ecart_type": to_list(np.asarray(f.sd).ravel()),
            "probabilites_classes": np.round(np.asarray(f.state_probs), 4).tolist(),
            "note": "Prévision exacte de la loi de y_{N+h} sachant les observations (mélange sur les classes futures).",
            "source": "pmcprg.pmc.forecast",
            "articles": PAPERS,
        }

        def _fig() -> str:
            y1 = _first(Y)
            n = y1.size
            L = min(n, max(60, 4 * horizon))
            mu = np.asarray(f.mean, dtype=float).reshape(horizon, -1)[:, 0]
            sd = np.asarray(f.sd, dtype=float).reshape(horizon, -1)[:, 0]
            xf = np.arange(n, n + horizon)
            return fg.timeseries("pmc_prevision", f"Prévision PMC à {horizon} pas : {name}", [fg.Panel([
                fg.Line(y1[n - L:], "historique", x=np.arange(n - L, n), color=fg.PALETTE[5]),
                fg.Line((mu - 2 * sd, mu + 2 * sd), "moyenne ± 2 écarts-types", kind="band", x=xf, color=fg.PALETTE[0]),
                fg.Line(mu, "moyenne prévue", x=xf, color=fg.PALETTE[0], width=1.8),
            ], ylabel="Y", extra={"vline": (n - 0.5, "début de la prévision")})], max_points=10_000)

        fg.attach(res, _fig, "Fin de l'historique, moyenne prévue et bande à ± 2 écarts-types (la loi prévue est un "
                  "mélange : elle n'est pas gaussienne, la bande n'est donc qu'indicative).")
        return finish(res, col)
