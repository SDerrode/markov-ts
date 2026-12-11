"""Façade « agent » d'awesomeTMC : chaînes de Markov triplets, systèmes gaussiens à sauts.

Toutes les fonctions renvoient des dictionnaires JSON-sérialisables, avec source, article et hypothèses.
"""

from __future__ import annotations

import time
import types
from typing import Any

import numpy as np

from ... import figures as fg
from ...common import finish, guarded, save_table, seeds_list, summarize_seeds, to_list

LOGGERS = ("awesomeTMC", "awesometmc")

PAPER = (
    "S. Derrode, C. Fernandes, U. Hubert-Almuzara, F. Lehmann, W. Pieczynski. On a New Family of Models for "
    "Exact Fast Filtering in Gaussian Markov Switching Systems. Soumis à IEEE Transactions on Automatic Control (2026), en cours d'évaluation : non publié, pas de DOI d'article."
)
SOFTWARE = "Logiciel awesomeTMC (DOI du logiciel, pas de l'article) : 10.5281/zenodo.23081190"
AB_DEFINITION = (
    "Contrainte AB (pour chaque régime k) : A_k = Δ_k Σ_V,k⁻¹ C_k et B_k = Δ_k Σ_V,k⁻¹ D_k, où A_k, B_k sont les "
    "blocs de la dynamique de X (X_{n+1} dépend de X_n via A, de Y_n via B), C_k, D_k ceux de Y, Δ_k la "
    "covariance croisée des bruits d'état et d'observation et Σ_V,k la covariance du bruit d'observation. "
    "Les modèles qui la vérifient (CGOMSM2 ; CGOMSM1 si C = 0) admettent un filtre exact en temps linéaire."
)
PAPER_EXACTNESS = (
    "F. Lehmann, S. Derrode. When Are the IMM and GPB2 Filters Exact? A Complete Characterization in Pairwise "
    "Markov Switching Models (en préparation, 2026)"
)
HYPOTHESES = (
    "Système gaussien à sauts (chaîne triplet) : régime R_n markovien à K états, Z_n=(X_n,Y_n) avec "
    "Z_{n+1} = F(R_{n+1}) Z_n + W_{n+1}, W gaussien de covariance Σ_W(R_{n+1}). Le filtre exact rapide (temps "
    "linéaire) exige la contrainte AB (modèles CGOMSM2) ; hors de cette contrainte, le filtre optimal a un coût "
    "exponentiel et l'on utilise des approximations (GPB2, IMM, filtre particulaire). " + AB_DEFINITION
)

PAPER_MODELS = {"M1": "Modèle M1 de l'article (K=2, q=1, s=1)", "M2": "Modèle M2 (K=2, q=2, s=2)", "M3": "Modèle M3 (K=3, q=1, s=1)"}


# --------------------------------------------------------------------------- modèles


def _presets() -> dict[str, Any]:
    from awesometmc.models.presets import PRESETS

    return {p.module_name: p for p in PRESETS if getattr(p, "p", 0) == 0}  # sans entrée exogène


def _as_model(d: dict[str, Any]) -> types.SimpleNamespace:
    return types.SimpleNamespace(get_params=lambda: d)


def _params_from_dict(d: dict[str, Any]):
    from awesometmc.classes.GSSParams import GSSParams, NGHMSMParams
    from awesometmc.utils.ab_constraint import validate_ngh_msm

    g = GSSParams.from_model(_as_model(d))
    return NGHMSMParams.from_model(_as_model(d)) if not validate_ngh_msm(g) else g


MAX_K = 20  # régimes d'un modèle personnalisé
MAX_DIM = 50  # dimensions q (état) et s (observation)


def _custom_dict(custom: dict[str, Any]) -> dict[str, Any]:
    """Modèle fourni par l'utilisateur : blocs libres (C, D, Σ_U, Δ, Σ_V) et, en option, A et B."""
    try:
        K, q, s = int(custom["K"]), int(custom["q"]), int(custom["s"])
        # contrôles de taille AVANT toute allocation : un K, q ou s démesuré épuiserait la mémoire du serveur
        if not (1 <= K <= MAX_K and 1 <= q <= MAX_DIM and 1 <= s <= MAX_DIM):
            raise ValueError(f"Il faut 1 ≤ K ≤ {MAX_K} régimes et 1 ≤ q, s ≤ {MAX_DIM} (reçu K={K}, q={q}, s={s}).")
        lists = ["C_list", "D_list", "Sigma_U_list", "Delta_list", "Sigma_V_list"]
        lists += [k for k in ("A_list", "B_list") if k in custom]
        for key in lists:
            if not isinstance(custom[key], list) or len(custom[key]) != K:
                raise ValueError(f"{key} doit être une liste de K = {K} matrices.")
        if np.shape(custom["P"]) != (K, K):
            raise ValueError(f"P doit être une matrice K × K = {K} × {K} (reçu {np.shape(custom['P'])}).")
        arr = lambda key: [np.atleast_2d(np.asarray(m, dtype=float)) for m in custom[key]]  # noqa: E731
        d: dict[str, Any] = {
            "K": K, "q": q, "s": s, "P": np.asarray(custom["P"], dtype=float),
            "C_list": arr("C_list"), "D_list": arr("D_list"),
            "Sigma_U_list": arr("Sigma_U_list"), "Delta_list": arr("Delta_list"), "Sigma_V_list": arr("Sigma_V_list"),
            "pi0": None,
            "mu_z0_list": [np.zeros((q + s, 1)) for _ in range(K)],
            "Sigma_z0_list": [np.eye(q + s) for _ in range(K)],
        }
    except KeyError as exc:
        raise ValueError(
            f"Modèle personnalisé incomplet : clé {exc} manquante. Clés attendues : K, q, s, P, C_list, D_list, "
            "Sigma_U_list, Delta_list, Sigma_V_list (listes de K matrices), et en option A_list, B_list."
        ) from exc
    if "A_list" in custom and "B_list" in custom:
        d["A_list"], d["B_list"] = arr("A_list"), arr("B_list")
    else:  # A et B déduits par la contrainte AB : A = Δ Σ_V⁻¹ C, B = Δ Σ_V⁻¹ D
        from awesometmc.utils.ab_constraint import compute_AB

        AB = [compute_AB(C, D, Dt, SV) for C, D, Dt, SV in zip(d["C_list"], d["D_list"], d["Delta_list"], d["Sigma_V_list"], strict=True)]
        d["A_list"], d["B_list"] = [a for a, _ in AB], [b for _, b in AB]
    return d


def load_params(model: str | None, custom: dict[str, Any] | None):
    from awesometmc.utils.exceptions import CovarianceError, ParamError

    try:
        if custom is not None:
            return _params_from_dict(_custom_dict(custom)), "personnalisé"
        if model is None:
            raise ValueError("Donner un nom de modèle (voir tmc_list_models) ou un modèle personnalisé.")
        if model in PAPER_MODELS:
            from awesometmc.experiments.models_paper import get_params

            return _params_from_dict(get_params(model)), model
        presets = _presets()
        if model in presets:
            return _params_from_dict(presets[model].load().get_params()), model
        raise ValueError(f"Modèle inconnu : {model!r}. Modèles disponibles : {', '.join([*PAPER_MODELS, *presets])}.")
    except (ParamError, CovarianceError) as exc:
        raise ValueError(f"Modèle invalide : {exc}") from exc


def list_models() -> dict[str, Any]:
    out = [{"nom": k, "description": v, "source": "awesometmc.experiments.models_paper"} for k, v in PAPER_MODELS.items()]
    for name, p in _presets().items():
        out.append({"nom": name, "description": p.label, "K": p.K, "q": p.q, "s": p.s, "source": "awesometmc.models.presets"})
    return {"modeles": out, "note": "q = dimension de l'état caché X, s = dimension de l'observation Y, K = nombre de régimes."}


def _exactness(params) -> dict[str, Any]:
    from awesometmc.utils.ab_constraint import ab_residual_max, validate_ngh_msm
    from awesometmc.utils.exactness import exactness_domains, gpb2_domain_residual, imm_domain_residual

    dom = exactness_domains(params)
    ab, (k, blk) = ab_residual_max(params)
    return {
        "contrainte_AB_satisfaite": not validate_ngh_msm(params),
        "residu_AB_max": float(ab),
        "residu_AB_ou": {"regime": int(k), "bloc": blk},
        "filtre_exact_rapide_disponible": not validate_ngh_msm(params),
        "IMM_exact": bool(dom["imm"]),
        "GPB2_exact": bool(dom["gpb2"]),
        "gain_constant": bool(dom["constant_gain"]),
        "hypothese_G": bool(dom["assumption_g"]),
        "residu_domaine_IMM": float(imm_domain_residual(params)),
        "residu_domaine_GPB2": float(gpb2_domain_residual(params)),
    }


def describe_model(model: str | None = None, custom: dict[str, Any] | None = None) -> dict[str, Any]:
    with guarded(LOGGERS) as col:
        p, name = load_params(model, custom)
        res = {
            "modele": name,
            "K": p.K, "q": p.q, "s": p.s,
            "P": np.round(np.asarray(p.P), 6).tolist(),
            "classe": type(p).__name__,
            "exactitude": _exactness(p),
            "hypotheses": HYPOTHESES,
            "source": "awesometmc.utils.ab_constraint, awesometmc.utils.exactness",
            "articles": [PAPER, PAPER_EXACTNESS],
            "logiciel": SOFTWARE,
        }
        return finish(res, col)


def _simulate(p, N: int, seed: int | None):
    from awesometmc.classes import GSSSimulator

    rows = list(GSSSimulator(p, N, seed=seed))
    R = np.array([r[1] for r in rows], dtype=int)
    X = np.vstack([np.asarray(r[2]).ravel() for r in rows])
    Y = np.vstack([np.asarray(r[3]).ravel() for r in rows])
    return R, X, Y


def simulate(model: str | None = None, custom: dict[str, Any] | None = None, N: int = 1000, seed: int | None = 0) -> dict[str, Any]:
    if not 2 <= N <= 1_000_000:
        raise ValueError("N doit être entre 2 et 1 000 000.")
    with guarded(LOGGERS) as col:
        p, name = load_params(model, custom)
        R, X, Y = _simulate(p, N, seed)
        cols = {"r": R} | {f"x{i + 1}": X[:, i] for i in range(X.shape[1])} | {f"y{j + 1}": Y[:, j] for j in range(Y.shape[1])}
        res = {
            "fichier": save_table("tmc_simulation", cols),
            "modele": name, "N": N, "graine": seed,
            "frequence_regimes": {int(k): float(np.mean(R == k)) for k in range(p.K)},
            "colonnes": list(cols),
            "source": "awesometmc.classes.GSSSimulator",
        }
        fg.attach(res, lambda: fg.timeseries("tmc_simulation", f"Chaîne triplet simulée : {name}", [
            fg.Panel([fg.Line(R, kind="step", color=fg.PALETTE[5])], ylabel="régime R"),
            fg.Panel([fg.Line(X[:, 0], "régime", kind="classes", labels=R)], ylabel="x1 (caché)"),
            fg.Panel([fg.Line(Y[:, 0], color=fg.PALETTE[1])], ylabel="y1 (observé)"),
        ]), "Régimes simulés, première composante de l'état X colorée par régime, première composante de Y.")
        return finish(res, col)


def _run_filter(method: str, p, Y: np.ndarray, R: np.ndarray | None, n_particles: int, seed: int):
    from awesometmc.experiments import reference_filters as rf
    from awesometmc.filter import GSSFilter

    # Les filtres de référence partent de la même loi initiale (stationnaire) que le filtre exact :
    # sans cela, ils diffèrent pendant le transitoire même quand ils sont exacts.
    p_ref = rf.with_stationary_init(p)
    t0 = time.perf_counter()
    pi = None
    if method in ("exact", "ngh_kf", "gpb2_online", "cgo"):
        mode = {"exact": "ngh_kf"}.get(method, method).replace("gpb2_online", "gpb2")
        f = GSSFilter(p, mode=mode)
        steps = [f.step(y) for y in Y]
        E = np.vstack([s.E_x.ravel() for s in steps])
        pi = np.vstack([s.pi for s in steps])
    elif method == "imm":
        E, _, pi, _ = rf.imm_filter(p_ref, Y)
    elif method == "gpb2":
        E, _, pi, _ = rf.gpb2_filter(p_ref, Y)
    elif method == "rbpf":
        E, _, pi, _ = rf.rbpf_filter(p_ref, Y, n_particles=n_particles, seed=seed)
    elif method == "kalman":
        E, _ = rf.single_kalman_filter(p_ref, Y)
    elif method == "oracle":
        if R is None:
            raise ValueError("Le filtre oracle exige les vrais régimes : il n'est disponible qu'en simulation.")
        E, _ = rf.oracle_filter(p_ref, R, Y)
    else:
        raise ValueError(f"Filtre inconnu : {method!r}. Choix : exact, gpb2, imm, rbpf, kalman, oracle.")
    return np.asarray(E), (None if pi is None else np.asarray(pi)), time.perf_counter() - t0


FILTER_LABELS = {
    "exact": "filtre exact rapide (contrainte AB, temps linéaire)",
    "gpb2": "GPB2 (approximation par collapse d'ordre 2)",
    "imm": "IMM (Interacting Multiple Model)",
    "rbpf": "filtre particulaire Rao-Blackwellisé",
    "kalman": "Kalman unique (ignore les sauts)",
    "oracle": "Kalman connaissant les vrais régimes (borne inférieure, inaccessible en pratique)",
}


def compare_filters(
    model: str | None = None,
    custom: dict[str, Any] | None = None,
    N: int = 1000,
    seed: int = 0,
    methods: list[str] | None = None,
    n_particles: int = 200,
    n_seeds: int = 5,
) -> dict[str, Any]:
    if not 10 <= N <= 100_000:
        raise ValueError("N doit être entre 10 et 100 000.")
    seeds = seeds_list(seed, n_seeds)
    with guarded(LOGGERS) as col:
        p, name = load_params(model, custom)
        exact_ok = _exactness(p)["contrainte_AB_satisfaite"]
        methods = methods or (["exact", "gpb2", "imm", "kalman", "oracle"] if exact_ok else ["gpb2", "imm", "kalman", "oracle"])
        if "exact" in methods and not exact_ok:
            raise ValueError("Ce modèle ne vérifie pas la contrainte AB : le filtre exact rapide n'est pas applicable.")
        if "rbpf" in methods and N * n_particles * n_seeds > 5_000_000:
            raise ValueError("rbpf trop coûteux : réduire N, n_particles ou n_seeds (N × n_particles × n_seeds ≤ 5 000 000).")

        def once(s: int):
            R, X, Y = _simulate(p, N, s)
            rows, E_by = [], {}
            for m in methods:
                E, pi, dt = _run_filter(m, p, Y, R, n_particles, s)
                E_by[m] = E
                row = {"filtre": m, "description": FILTER_LABELS.get(m, m), "mse_X": float(np.mean((X - E) ** 2)), "temps_s": round(dt, 4)}
                if pi is not None:
                    row["taux_erreur_regime_MAP"] = float(np.mean(np.argmax(pi, axis=1) != R))
                rows.append(row)
            if "exact" in E_by:
                for row in rows:
                    row["ecart_max_au_filtre_exact"] = float(np.max(np.abs(E_by[row["filtre"]] - E_by["exact"])))
            return rows, E_by, R, X

        runs = [once(s) for s in seeds]
        rows = summarize_seeds([r for r, _, _, _ in runs], "filtre", "mse_X", mean_keys=("taux_erreur_regime_MAP", "temps_s"),
                               max_keys=("ecart_max_au_filtre_exact",), not_competing=("oracle",),
                               count_wins="exact" not in methods)
        n = len(seeds)
        res = {
            "modele": name, "N": N, "graines": seeds,
            "resultats": rows,
            "exactitude": _exactness(p),
            "lecture": (
                f"MSE et taux d'erreur moyennés sur {n} simulation(s) (graines {seeds[0]} à {seeds[-1]}) ; l'écart au "
                "filtre exact est le maximum sur toutes les simulations. Sur un modèle AB, le filtre exact donne "
                "E[X_n|Y_1..n] exactement : un filtre approché est exact sur ce modèle si son écart au filtre exact est "
                "de l'ordre de la précision machine (tous les filtres partent de la loi stationnaire). L'oracle connaît "
                "les régimes : c'est une borne inférieure de la MSE, pas un filtre utilisable (il n'entre pas dans "
                "« meilleur_sur_graines »). Quand le filtre exact est présent, il est optimal par construction : "
                "les filtres ne sont pas classés par graine (un filtre approché ne le bat que par fluctuation)."
                + (" Une seule simulation : le classement des MSE est indicatif, à confirmer avec n_seeds ≥ 5." if n == 1 else "")
            ),
            "hypotheses": HYPOTHESES,
            "source": "awesometmc.filter.GSSFilter, awesometmc.experiments.reference_filters",
            "articles": [PAPER, PAPER_EXACTNESS],
            "logiciel": SOFTWARE,
        }
        rows1, E_by, R, X = runs[0]
        fg.attach(res, lambda: fg.timeseries("tmc_comparaison", f"Filtres sur « {name} » (graine {seeds[0]})", [
            fg.Panel([fg.Line(X[:, 0], "vrai x1", color="black", width=2.0, alpha=0.35)]
                     + [fg.Line(E_by[m][:, 0], f"{m} (MSE {r['mse_X']:.3g})", color=fg.PALETTE[i % len(fg.PALETTE)],
                                style="-" if i == 0 else "--", width=1.0) for i, (m, r) in enumerate(zip(methods, rows1, strict=True))],
                     ylabel="x1"),
            fg.Panel([fg.Line(R, kind="step", color=fg.PALETTE[5])], ylabel="vrai régime"),
        ], max_points=300), "Première composante de l'état vrai et de son estimation par chaque filtre, et régimes vrais, "
            "pour la première simulation seulement (MSE de cette simulation dans la légende) ; seuls les 300 premiers "
            "instants sont tracés.")
        return finish(res, col)


def filter_data(
    model: str | None = None,
    custom: dict[str, Any] | None = None,
    y: list[list[float]] | None = None,
    y_path: str | None = None,
    method: str = "auto",
) -> dict[str, Any]:
    with guarded(LOGGERS) as col:
        p, name = load_params(model, custom)
        if (y is None) == (y_path is None):
            raise ValueError("Fournir soit y (liste de vecteurs de dimension s), soit y_path (CSV avec des colonnes y1..ys).")
        if y is not None:
            Y = np.atleast_2d(np.asarray(y, dtype=float))
            if Y.shape[0] == 1 and p.s == 1:
                Y = Y.T
        else:
            import pandas as pd

            df = pd.read_csv(y_path)
            ycols = [c for c in df.columns if str(c).lower().startswith("y")] or list(df.select_dtypes("number").columns[-p.s :])
            Y = df[ycols].to_numpy(dtype=float)
        if Y.shape[1] != p.s:
            raise ValueError(f"Les observations ont {Y.shape[1]} composante(s), le modèle en attend s={p.s}.")
        if not np.isfinite(Y).all():
            raise ValueError("Valeurs manquantes ou infinies dans Y : non prises en charge par ce filtre.")
        exact_ok = _exactness(p)["contrainte_AB_satisfaite"]
        if method == "auto":
            method = "exact" if exact_ok else "gpb2"
        if method in ("exact", "ngh_kf") and not exact_ok:
            raise ValueError("Ce modèle ne vérifie pas la contrainte AB : le filtre exact rapide n'est pas applicable.")
        E, pi, dt = _run_filter(method, p, Y, None, 200, 0)
        cols = {f"E_x{i + 1}": E[:, i] for i in range(E.shape[1])}
        if pi is not None:
            cols |= {f"P_regime{k}": pi[:, k] for k in range(pi.shape[1])}
        res = {
            "fichier": save_table("tmc_filtrage", cols),
            "modele": name, "filtre": method, "description": FILTER_LABELS.get(method, method),
            "exact": method == "exact",
            "N": int(Y.shape[0]), "temps_s": round(dt, 4),
            "E_X_derniers": to_list(E[-5:].ravel()),
            "regime_le_plus_probable_derniers": None if pi is None else np.argmax(pi[-5:], axis=1).tolist(),
            "source": "awesometmc.filter.GSSFilter / reference_filters",
            "article": PAPER,
            "logiciel": SOFTWARE,
        }
        panels = [fg.Panel([fg.Line(Y[:, 0], color=fg.PALETTE[1])], ylabel="y1 (observé)"),
                  fg.Panel([fg.Line(E[:, 0], "E[x1 | Y_1..n]", color=fg.PALETTE[0])], ylabel="x1 estimé")]
        if pi is not None:
            panels.append(fg.Panel([fg.Line(pi[:, k], f"P(R_n = {k} | Y_1..n)", color=fg.PALETTE[k % len(fg.PALETTE)])
                                    for k in range(pi.shape[1])], ylabel="probabilité", ylim=(-0.05, 1.05)))
        fg.attach(res, lambda: fg.timeseries("tmc_filtrage", f"Filtrage ({method}) : {name}", panels),
                  "Observations, estimation filtrée de la première composante de X"
                  + (" et probabilités filtrées des régimes." if pi is not None else "."))
        return finish(res, col)


# --------------------------------------------------------------------------- reproduction de l'article TAC

TAC_MODELS = {
    "R1": "CGOMSM1 (c_j := 0)",
    "R2": "CGOMSM2 (a_j := M_j c_j, b_j := M_j d_j)",
    "R1p": "CGOMSM1 sans autorégression (c_j := 0, a_j := 0)",
    "R0": "référence sans mémoire λ y_3",
    "ER": "erreur optimale (filtre exact du THGMSM G)",
}


def reproduce_tac(famille: str = "toutes", points: str = "tous") -> dict[str, Any]:
    """Sections V-A à V-C de l'article TAC : THGMSM stationnaire G approché par un CGOMSM1 et par un CGOMSM2."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    if famille not in ("M", "N", "toutes"):
        raise ValueError("famille doit valoir 'M', 'N' ou 'toutes'.")
    if points not in ("tous", "extremites"):
        raise ValueError("points doit valoir 'tous' ou 'extremites'.")
    with guarded(LOGGERS) as col:
        from awesometmc.experiments import tac_stationary as ts

        fams = list(ts.FAMILIES) if famille == "toutes" else [famille]
        pts = []
        for f in fams:
            grid = list(ts.FAMILIES[f]["grid"])
            pts += [(f, x) for x in (grid if points == "tous" else [grid[0], grid[-1]])]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=min(len(pts), os.cpu_count() or 4)) as ex:
            out = list(ex.map(lambda fx: ts.converge(ts.family_model(*fx)), pts))
        dt = time.perf_counter() - t0
        rows = []
        for (f, x), r in zip(pts, out, strict=True):
            rows.append({
                "famille": f, "parametre": "gamma" if f == "M" else "r", "valeur": x,
                "ER": round(r["ER"], 4), "R1": round(r["R1"], 4), "R2": round(r["R2"], 4),
                "R1p": round(r["R1p"], 4), "R0": round(r["R0"], 4),
                "cent_delta": round(100 * r["delta"], 2),
                "meilleure_approximation": "CGOMSM1" if r["delta"] < 0 else "CGOMSM2",
                "decomposition_cent_delta": {
                    "regression": round(100 * (r["reg1"] - r["reg2"]), 1),
                    "poids": round(100 * (r["wgt1"] - r["wgt2"]), 1),
                    "interaction": round(100 * (r["int1"] - r["int2"]), 1),
                },
                "quadrature": {"ordre": r["order"], "convergee": r["converged"], "controle": r["check"]},
            })
        res: dict[str, Any] = {
            "experience": "Article TAC, sections V-A à V-C (Fig. 4) : THGMSM stationnaire G, K = 2 régimes, q = s = 1, "
                          "estimation de X_3 à partir de y_{1:3}",
            "familles": {f: {k: (list(v) if isinstance(v, tuple) else v) for k, v in ts.FAMILIES[f].items()} for f in fams},
            "chi": ts.CHI,
            "modeles": TAC_MODELS,
            "resultats": rows,
            "temps_s": round(dt, 1),
            "lecture": (
                "R1, R2, R1p : erreurs quadratiques moyennes de l'estimation de X_3 dans chaque modèle approché, sous G ; "
                "ER : erreur optimale ; R0 : référence sans mémoire. 100Δ = 100(τ1 − τ2) : négatif quand le CGOMSM1 est "
                "la meilleure approximation, positif quand c'est le CGOMSM2. Sa décomposition (terme de régression, de "
                "poids et d'interaction, CGOMSM1 moins CGOMSM2) correspond à la Fig. 4(c). Aucun tirage aléatoire : "
                "intégration de Gauss-Hermite raffinée jusqu'à stabilité à 1e-7, les valeurs doivent donc coïncider avec "
                "celles du manuscrit à la précision affichée."
            ),
            "comparer_avec": (
                "Étape suivante obligatoire avant de conclure : lire la section « Experiments — Results » (Fig. 4) du "
                "manuscrit avec doc_search('family results CGOMSM1 CGOMSM2') puis doc_read, et comparer chaque valeur "
                "publiée à la valeur calculée ici. Sans accès au manuscrit, dire que la comparaison n'a pas été faite."
            ),
            "non_couvert": "Section V-D (débits de rivières, données USGS) : non reproduite par cet outil.",
            "source": "awesometmc.experiments.tac_stationary (réécriture de l'étude d'U. Hubert-Almuzara)",
            "article": PAPER,
            "logiciel": SOFTWARE,
        }
        if not all(r["quadrature"]["convergee"] for r in rows):
            res["alerte"] = "La quadrature n'a pas convergé pour certains points (voir « quadrature »)."
        labels = {"R1": "CGOMSM1", "R2": "CGOMSM2", "R1p": "CGOMSM1 sans autorégression", "R0": "référence λy₃", "ER": "optimal (ER)"}
        styles = {"R1": "-", "R2": "-", "R1p": "--", "R0": ":", "ER": "-."}

        def _fig() -> str:
            panels = []
            for f in fams:
                fr = [r for r in rows if r["famille"] == f]
                xs = [r["valeur"] for r in fr]
                panels.append(fg.Panel(
                    [fg.Line([r[k] for r in fr], labels[k], x=xs, style=styles[k], color=fg.PALETTE[i], width=1.6)
                     for i, k in enumerate(labels)],
                    ylabel="erreur quadratique", title=f"famille {f} ({'γ' if f == 'M' else 'r'} en abscisse)"))
            return fg.timeseries("tac_reproduction", "Article TAC, Fig. 4 (a)-(b) reproduite", panels,
                                 xlabel="paramètre de la famille (γ pour M, r pour N)", sharex=False)

        fg.attach(res, _fig, "Erreurs quadratiques moyennes de l'estimation de X_3 (CGOMSM1, CGOMSM2, CGOMSM1 sans "
                  "autorégression, référence sans mémoire, erreur optimale) le long de chaque famille, un panneau par "
                  "famille (M en haut, N en bas si les deux sont demandées), comme la Fig. 4 (a)-(b) de l'article.")
        return finish(res, col)
