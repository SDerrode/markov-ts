"""Reproduction des simulations de l'article TSP « Nonlinear extensions of the Gaussian pairwise Kalman filter ».

Trois expériences de la section « Simulation Results », réécrites d'après les scripts des auteurs livrés avec
awesomePKF (``experiments/paper_tsp/run_paper_section4.py``, ``…_multip.py``, ``…_backaction.py``) : mêmes modèles de la bibliothèque,
mêmes graines, mêmes jeux de points sigma, mêmes métriques (``awesomepkf.utils.metrics.compute_errors``). Les scripts
eux-mêmes ne sont pas importés : ils créent un dossier de figures à l'import.

- ``illustration`` : modèle couple x1/y1 avec rétroaction (Table III, et Table V pour EKF/UKF sur le modèle augmenté),
  graine 42, N = 1000, PPF à 500 particules ; option : répétition sur plusieurs graines (MSE moyenne ± écart type).
- ``multiplicatif`` : bruit d'observation multiplicatif, EPKF / UPKF / UKF sur le modèle augmenté, NEES et MSE en
  fonction de σ_{v^y} (Table IV, Fig. 2), 30 graines.
- ``retroaction`` : couplage b de la rétroaction y -> x, EPKF / UPKF contre un EKF « naïf » sur le modèle de Markov
  mal spécifié (Fig. 3), 30 graines.

Aucune valeur du manuscrit n'est stockée ici : l'agent compare avec le texte (outils doc_*).
"""

from __future__ import annotations

import contextlib
import logging
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

N = 1000
SIGMA_SET = "wan2000"
N_PARTICLES = 500
SEED_ILLUSTRATION = 42
# variances q_y du script ; le manuscrit tabule σ_{v^y} = sqrt(q_y)
QY_MULTIP = (0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
Q_X, Q_Y = 0.04, 0.025
B_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)


@contextlib.contextmanager
def _quiet():
    """Fait taire awesomepkf le temps d'un calcul, puis rétablit l'état : les autres outils gardent leurs avertissements.

    S'emploie aussi en décorateur (``@_quiet()``).
    """
    logger = logging.getLogger("awesomepkf")
    level = logger.level
    logger.setLevel(logging.CRITICAL)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # moyenne vide du NIS pour le PPF, sans conséquence
            yield
    finally:
        logger.setLevel(level)


def _param(model):
    from awesomepkf.classes.param_nonlinear import ParamNonLinear

    p = model.get_params().copy()
    dx, dy = p.pop("dim_x"), p.pop("dim_y")
    return ParamNonLinear(0, dx, dy, **p)


def _factory_param(name):
    from awesomepkf.classes.param_linear import ParamLinear
    from awesomepkf.classes.param_nonlinear import ParamNonLinear
    from awesomepkf.models.linear import ModelFactoryLinear
    from awesomepkf.models.nonlinear import ModelFactoryNonLinear

    if name in ModelFactoryNonLinear.list_models():
        p = ModelFactoryNonLinear.create(name).get_params().copy()
        dx, dy = p.pop("dim_x"), p.pop("dim_y")
        return ParamNonLinear(0, dx, dy, **p)
    p = ModelFactoryLinear.create(name).get_params().copy()
    dx, dy = p.pop("dim_x"), p.pop("dim_y")
    return ParamLinear(0, dx, dy, **p)


def _run(filt, data=None):
    xt, xh, pp, ii, ss = [], [], [], [], []
    kw: dict[str, Any] = {"N": N}
    if data is not None:
        kw["data_generator"] = iter(data)
    for _ in filt.process_filter(**kw):
        step = filt.history.last()
        if step["xkp1"] is not None:
            xt.append(step["xkp1"])
        xh.append(step["Xkp1_update"])
        pp.append(step["PXXkp1_update"])
        if step.get("ikp1") is not None:
            ii.append(step["ikp1"].ravel())
        if step.get("Skp1") is not None:
            ss.append(step["Skp1"])
    return xt, xh, pp, (np.array(ii) if ii else None), (ss or None)


def _errors(filt, xt, xh, pp, ii=None, ss=None, dim_x=None):
    from awesomepkf.utils.metrics import compute_errors

    if dim_x is not None:  # modèle augmenté [x, y] : seule la composante x compte
        xh = [v[:dim_x] for v in xh]
        pp = [p[:dim_x, :dim_x] for p in pp]
    e = compute_errors(filt, xt, xh, pp, ii, ss)
    return {k: (float(e[k]) if isinstance(e[k], (int, float, np.floating)) else None)
            for k in ("mse_total", "mae_total", "nees_mean", "nis_mean")}


def _shared(filt):
    return [(s["k"], s["xkp1"], s["ykp1"]) for s in filt.history._history]


# --------------------------------------------------------------------------- expériences élémentaires (une graine)

@_quiet()
def illustration_one(seed: int, with_ppf: bool = True, with_aug: bool = True) -> dict[str, Any]:
    """Modèle couple x1/y1 avec rétroaction : EPKF simule, UPKF et PPF filtrent la même trajectoire ; EKF et UKF sur
    le modèle augmenté (Table V)."""
    from awesomepkf.classes.nonlinear_epkf import NonLinear_EPKF
    from awesomepkf.classes.nonlinear_ppf import NonLinear_PPF
    from awesomepkf.classes.nonlinear_ukf import NonLinear_UKF
    from awesomepkf.classes.nonlinear_upkf import NonLinear_UPKF

    p_pw = _factory_param("model_x1_y1_pairwise")
    out: dict[str, Any] = {"graine": seed}
    epkf = NonLinear_EPKF(param=p_pw, sKey=seed, verbose=0)
    r = _run(epkf)
    out["EPKF"] = _errors(epkf, *r)
    data = _shared(epkf)
    out["_x"] = [float(np.ravel(v)[0]) for v in r[0]]
    out["_y"] = [float(np.ravel(s[2])[0]) for s in data]
    out["_xhat_EPKF"] = [float(np.ravel(v)[0]) for v in r[1]]
    upkf = NonLinear_UPKF(param=p_pw, sigmaSet=SIGMA_SET, sKey=seed, verbose=0)
    out["UPKF"] = _errors(upkf, *_run(upkf, data))
    if with_ppf:
        ppf = NonLinear_PPF(param=p_pw, n_particles=N_PARTICLES, sKey=seed, verbose=0)
        xt, xh, pp, _, _ = _run(ppf, data)
        out["PPF"] = _errors(ppf, xt, xh, pp)  # pas de NIS pour le PPF (pas de matrice S analytique)
    if with_aug:
        p_aug = _factory_param("model_x1_y1_augmented")
        dx = p_pw.dim_x
        for name, cls, kw in (("EKF-aug", NonLinear_EPKF, {}), ("UKF-aug", NonLinear_UKF, {"sigmaSet": SIGMA_SET})):
            try:
                f = cls(param=p_aug, sKey=seed, verbose=0, **kw)
                xt, xh, pp, _, _ = _run(f, data)
                out[name] = _errors(f, xt, xh, pp, dim_x=dx)
            except Exception as exc:  # noqa: BLE001
                out[name] = {"echec": f"{type(exc).__name__}: {str(exc)[:160]}"}
    return out


@_quiet()
def multip_one(task) -> dict[str, Any]:
    """Bruit d'observation multiplicatif (1 + x²) v^y : EPKF, UPKF et UKF sur le modèle augmenté, une graine."""
    q_y, seed = task
    from awesomepkf.classes.nonlinear_epkf import NonLinear_EPKF
    from awesomepkf.classes.nonlinear_ukf import NonLinear_UKF
    from awesomepkf.classes.nonlinear_upkf import NonLinear_UPKF
    from awesomepkf.models.nonlinear.model_x1_y1_multiplicative import Model_x1_y1_multiplicative
    from awesomepkf.models.nonlinear.model_x1_y1_multiplicative_augmented import Model_x1_y1_multiplicative_augmented

    try:
        mod = Model_x1_y1_multiplicative(q_y=q_y)
        p_pw, p_aug = _param(mod), _param(Model_x1_y1_multiplicative_augmented(q_y=q_y))
        epkf = NonLinear_EPKF(param=p_pw, sKey=seed, verbose=0)
        e = _errors(epkf, *_run(epkf))
        data = _shared(epkf)
        upkf = NonLinear_UPKF(param=p_pw, sigmaSet=SIGMA_SET, sKey=seed, verbose=0)
        u = _errors(upkf, *_run(upkf, data))
        ukf = NonLinear_UKF(param=p_aug, sigmaSet=SIGMA_SET, sKey=seed, verbose=0)
        xt, xh, pp, _, _ = _run(ukf, data)
        a = _errors(ukf, xt, xh, pp, dim_x=mod.dim_x)
    except Exception as exc:  # noqa: BLE001 — le script des auteurs écarte aussi la graine
        return {"q_y": q_y, "graine": seed, "echec": f"{type(exc).__name__}: {str(exc)[:160]}"}
    return {"q_y": q_y, "graine": seed, "EPKF": e, "UPKF": u, "UKF-aug": a}


@_quiet()
def backaction_one(task) -> dict[str, Any]:
    """Rétroaction de force b : EPKF et UPKF sur le vrai modèle couple, EKF sur le modèle de Markov naïf, une graine."""
    b, seed = task
    from awesomepkf.classes.nonlinear_epkf import NonLinear_EPKF
    from awesomepkf.classes.nonlinear_upkf import NonLinear_UPKF
    from awesomepkf.models.nonlinear.model_x1_y1_markov_naive import Model_x1_y1_markov_naive
    from awesomepkf.models.nonlinear.model_x1_y1_pairwise_param import Model_x1_y1_pairwise_param

    try:
        p_pw = _param(Model_x1_y1_pairwise_param(b=b, q_x=Q_X, q_y=Q_Y))
        p_naive = _param(Model_x1_y1_markov_naive(a=0.5, d=2.0, q_x=Q_X, q_y=Q_Y))
        epkf = NonLinear_EPKF(param=p_pw, sKey=seed, verbose=0)
        e = _errors(epkf, *_run(epkf))
        data = _shared(epkf)
        upkf = NonLinear_UPKF(param=p_pw, sigmaSet=SIGMA_SET, sKey=seed, verbose=0)
        u = _errors(upkf, *_run(upkf, data))
        naive = NonLinear_EPKF(param=p_naive, sKey=seed, verbose=0)
        n = _errors(naive, *_run(naive, data))
    except Exception as exc:  # noqa: BLE001
        return {"b": b, "graine": seed, "echec": f"{type(exc).__name__}: {str(exc)[:160]}"}
    return {"b": b, "graine": seed, "EPKF": e, "UPKF": u, "EKF-naif": n}


def illustration_seed(seed: int) -> dict[str, Any]:
    r = illustration_one(seed, with_ppf=True, with_aug=False)
    return {k: v for k, v in r.items() if not k.startswith("_")}


def run_parallel(fn, tasks: list, workers: int | None = None) -> list[dict[str, Any]]:
    workers = workers or max(1, min(10, (os.cpu_count() or 2) - 1))
    if workers == 1 or len(tasks) == 1:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, tasks, chunksize=1))


def mean_std(values: list[float | None]) -> dict[str, Any]:
    a = np.array([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if not a.size:
        return {"moyenne": None, "ecart_type": None, "n": 0}
    # écart type de population (np.std), comme dans les scripts des auteurs
    return {"moyenne": float(a.mean()), "ecart_type": float(a.std()), "n": int(a.size)}
