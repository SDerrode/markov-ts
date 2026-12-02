"""Reproduction de l'expérience de la lettre SPL « Six Smoothers for Gaussian Pairwise Markov Chains ».

Les six lisseurs linéaires d'awesomePKF (RTS, BF, MBF, 2F, DWY, VAR) sont comparés à une référence exacte
(système relevé J x = η résolu à 60 chiffres avec mpmath) sur 80 modèles couples aléatoires stables, dans quatre
régimes de stress (D, S, C, U). Les générateurs de modèles, les graines et les métriques sont ceux du script de
l'expérience des auteurs (``conditioning_exact.py``), réduits à ce qui sert aux résultats de la lettre ; la
référence est la même (balayage de Thomas par blocs pour la moyenne, récursion de Takahashi pour les covariances).

Ce module ne contient aucune valeur du manuscrit : il calcule, l'agent compare avec le texte (outils doc_*).
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

P = 2                      # dimension de l'état
N = 400                    # longueur des enregistrements
DPS = 60                   # chiffres significatifs de la référence
QS = (1, 2)
GENS = ("G1", "G2")
N_MODELS = 20              # modèles par (générateur, q)
C_BASE = 0.5
NAMES = ("RTS", "BF", "MBF", "2F", "DWY", "VAR")
CLASSES = {"RTS": "Linear_PKS_RTS", "BF": "Linear_PKS_BF", "MBF": "Linear_PKS_MBF", "2F": "Linear_PKS_MF",
           "DWY": "Linear_PKS_DWY", "VAR": "Linear_PKS_VAR"}
REGIMES = {
    "D": {"parametre": "s", "nom": "loi a priori large : P0 = s I",
          "valeurs": [1.0, 1e2, 1e4, 1e6, 1e8, 1e10]},
    "S": {"parametre": "epsilon", "nom": "bruit d'état évanescent : Rxx -> eps Rxx, Rxy -> sqrt(eps) Rxy",
          "valeurs": [1.0, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10]},
    "C": {"parametre": "1-c", "nom": "bruits fortement corrélés (corrélation canonique c)",
          "valeurs": [1e-1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10]},
    "U": {"parametre": "1-rho", "nom": "pôles proches du cercle unité : rayon spectral rho(A) -> 1",
          "valeurs": [0.1, 0.03, 0.01, 0.003, 0.001, 0.0001]},
}


# --------------------------------------------------------------------------- modèles aléatoires

def spectral_radius(A):
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def _henrici(A):
    F = np.linalg.norm(A, "fro")
    return float(np.sqrt(max(0.0, F ** 2 - np.sum(np.abs(np.linalg.eigvals(A)) ** 2))) / F)


def _sym_sqrt(S):
    w, V = np.linalg.eigh(S)
    return (V * np.sqrt(w)) @ V.T


def _random_corr(rng, k):
    G = rng.standard_normal((k, k + 2))
    W = G @ G.T
    d = 1.0 / np.sqrt(np.diag(W))
    C = d[:, None] * W * d[None, :]
    return 0.5 * (C + C.T)


def _haar(rng, k):
    Qm, Rm = np.linalg.qr(rng.standard_normal((k, k)))
    return Qm * np.sign(np.diag(Rm))[None, :]


def _random_corr_spectrum(rng, k):
    if k == 1:
        return np.ones((1, 1))
    V = _haar(rng, k)
    W = (V * rng.uniform(0.2, 1.8, k)) @ V.T
    d = 1.0 / np.sqrt(np.diag(W))
    C = d[:, None] * W * d[None, :]
    return 0.5 * (C + C.T)


def model_g1(q, j):
    """G1 : A gaussienne remise à l'échelle (rho dans [0.6, 0.9]), ||A^xy|| = 0.3, non normale ; variances unité."""
    rng = np.random.default_rng(50_000 + 100 * q + j)
    d = P + q
    while True:
        A = rng.standard_normal((d, d))
        A *= rng.uniform(0.6, 0.9) / spectral_radius(A)
        A[:P, P:] *= 0.3 / np.linalg.norm(A[:P, P:], 2)
        if spectral_radius(A) < 0.95 and _henrici(A) > 0.3:
            break
    Cxx, Cyy = _random_corr(rng, P), _random_corr(rng, q)
    K = rng.standard_normal((P, q))
    K /= np.linalg.norm(K, 2)
    return {"A": A, "Cxx": Cxx, "Cyy": Cyy, "K": K, "sd": np.ones(d)}


def model_g2(q, j):
    """G2 : forme de Schur, valeurs propres réelles dans [-0.85, 0.85], ||A^xy|| dans [0.2, 0.4] ; écarts types log-uniformes."""
    rng = np.random.default_rng(70_000 + 100 * q + j)
    d = P + q
    while True:
        lam = rng.uniform(-0.85, 0.85, d)
        T = np.diag(lam) + np.triu(rng.standard_normal((d, d)), 1) * rng.uniform(0.3, 1.0)
        U = _haar(rng, d)
        A = U @ T @ U.T
        nxy = np.linalg.norm(A[:P, P:], 2)
        if 0.2 <= nxy <= 0.4 and np.max(np.abs(lam)) >= 0.5:
            break
    Cxx, Cyy = _random_corr_spectrum(rng, P), _random_corr_spectrum(rng, q)
    Ux, Uy = _haar(rng, P), _haar(rng, q)
    sv = np.zeros((P, q))
    sv[0, 0] = 1.0
    if q > 1:
        sv[1, 1] = rng.uniform(0.0, 1.0)
    K = Ux @ sv @ Uy.T
    sd = np.exp(rng.uniform(np.log(0.5), np.log(2.0), d))
    return {"A": A, "Cxx": Cxx, "Cyy": Cyy, "K": K, "sd": sd}


GENERATORS = {"G1": model_g1, "G2": model_g2}


def model_t1(q, j):
    """T1 (modèle classique) : F gaussienne remise à l'échelle (rho dans [0.6, 0.9], non normale), H gaussienne,
    Q et Rv matrices de corrélation aléatoires."""
    rng = np.random.default_rng(90_000 + 100 * q + j)
    while True:
        F = rng.standard_normal((P, P))
        F *= rng.uniform(0.6, 0.9) / spectral_radius(F)
        if _henrici(F) > 0.3:
            break
    H = rng.standard_normal((q, P))
    return {"F": F, "H": H, "Q": _random_corr(rng, P), "Rv": _random_corr(rng, q)}


def model_t2(q, j):
    """T2 (modèle classique) : F en forme de Schur, H à colonnes d'échelles log-uniformes, Q et Rv à spectre et écarts
    types aléatoires."""
    rng = np.random.default_rng(95_000 + 100 * q + j)
    while True:
        lam = rng.uniform(-0.85, 0.85, P)
        if np.max(np.abs(lam)) >= 0.5:
            break
    T = np.diag(lam) + np.triu(rng.standard_normal((P, P)), 1) * rng.uniform(0.3, 1.0)
    U = _haar(rng, P)
    F = U @ T @ U.T
    H = rng.standard_normal((q, P)) * np.exp(rng.uniform(np.log(0.5), np.log(2.0), P))[None, :]
    sq = np.exp(rng.uniform(np.log(0.5), np.log(2.0), P))
    sv = np.exp(rng.uniform(np.log(0.5), np.log(2.0), q))
    Q = sq[:, None] * _random_corr_spectrum(rng, P) * sq[None, :]
    Rv = sv[:, None] * _random_corr_spectrum(rng, q) * sv[None, :]
    return {"F": F, "H": H, "Q": 0.5 * (Q + Q.T), "Rv": 0.5 * (Rv + Rv.T)}


TEXTBOOK = {"T1": model_t1, "T2": model_t2}
FAMILIES = {"couple": ("G1", "G2"), "classique": ("T1", "T2")}


def _stationary(A, R):
    from scipy.linalg import solve_discrete_lyapunov

    S = solve_discrete_lyapunov(A, R)
    return 0.5 * (S + S.T)


def build_textbook(regime, q, value, gen, j):
    """x_{n+1} = F x_n + w, y_n = H x_n + v écrit en chaîne couple : A = [[F, 0], [HF, 0]], R = [[Q, QHᵀ], [HQ, HQHᵀ + Rv]].
    Régimes sur les paramètres physiques : S : Q -> eps Q ; C : Rv -> delta Rv (mesures presque sans bruit) ;
    U : F -> (rho / rho(F)) F ; D : P0 = s I."""
    sp = TEXTBOOK[gen](q, j)
    F, H, Q, Rv = sp["F"], sp["H"], sp["Q"], sp["Rv"]
    if regime == "S":
        Q = value * Q
    elif regime == "C":
        Rv = value * Rv
    elif regime == "U":
        F = F * ((1.0 - value) / spectral_radius(F))
    A = np.block([[F, np.zeros((P, q))], [H @ F, np.zeros((q, q))]])
    R = np.block([[Q, Q @ H.T], [H @ Q, H @ Q @ H.T + Rv]])
    R = 0.5 * (R + R.T)
    S = _stationary(A, R)
    Pz0 = value * np.eye(P + q) if regime == "D" else S.copy()
    return {"A": A, "R": R, "Pz0": Pz0, "Pz0_data": S}


def build_model(regime, q, value, gen, j):
    if gen in TEXTBOOK:
        return build_textbook(regime, q, value, gen, j)
    sp = GENERATORS[gen](q, j)
    A = sp["A"]
    c, eps = C_BASE, 1.0
    if regime == "S":
        eps = value
    elif regime == "C":
        c = 1.0 - value
    elif regime == "U":
        A = A * ((1.0 - value) / spectral_radius(A))
    cxy = c * _sym_sqrt(sp["Cxx"]) @ sp["K"] @ _sym_sqrt(sp["Cyy"])
    Cm = np.block([[sp["Cxx"], cxy], [cxy.T, sp["Cyy"]]])
    Cm = 0.5 * (Cm + Cm.T)
    dd = np.r_[np.full(P, np.sqrt(eps)), np.ones(q)] * sp["sd"]
    R = dd[:, None] * Cm * dd[None, :]
    R = 0.5 * (R + R.T)
    S = _stationary(A, R)
    Pz0 = value * np.eye(P + q) if regime == "D" else S.copy()
    return {"A": A, "R": R, "Pz0": Pz0, "Pz0_data": S}


def _param(model, q):
    from awesomepkf.classes.param_linear import ParamLinear
    from awesomepkf.models.linear._amq import LinearAmQ

    m = LinearAmQ(P, q, A=model["A"], mQ=model["R"], mz0=np.zeros((P + q, 1)), Pz0=model["Pz0"], pairwiseModel=True)
    pp = m.get_params().copy()
    pp.pop("dim_x")
    pp.pop("dim_y")
    return ParamLinear(0, P, q, **pp)


def simulate(model, q, seed):
    rng = np.random.default_rng(1000 * q + seed)
    d = P + q
    xi = rng.standard_normal((N + 1, d))
    L0 = np.linalg.cholesky(model["Pz0_data"])
    LR = np.linalg.cholesky(model["R"])
    Z = np.empty((N + 1, d))
    Z[0] = L0 @ xi[0]
    for n in range(N):
        Z[n + 1] = model["A"] @ Z[n] + LR @ xi[n + 1]
    return Z[:, :P].copy(), Z[:, P:].copy()


# --------------------------------------------------------------------------- référence exacte (mpmath)

def _to_mp(M):
    import mpmath as mp

    M = np.atleast_2d(np.asarray(M, dtype=float))
    out = np.empty(M.shape, dtype=object)
    for idx, v in np.ndenumerate(M):
        out[idx] = mp.mpf(float(v))
    return out


def _mp_zeros(shape):
    import mpmath as mp

    out = np.empty(shape, dtype=object)
    out[...] = mp.mpf(0)
    return out


def _mp_inv(M):
    import mpmath as mp

    n = M.shape[0]
    a = [list(M[i]) + [mp.mpf(1) if i == j else mp.mpf(0) for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if a[piv][col] == 0:
            raise ZeroDivisionError("matrice singulière (référence)")
        a[col], a[piv] = a[piv], a[col]
        ip = 1 / a[col][col]
        a[col] = [v * ip for v in a[col]]
        for r in range(n):
            if r != col:
                f = a[r][col]
                if f != 0:
                    a[r] = [vr - f * vc for vr, vc in zip(a[r], a[col], strict=True)]
    out = np.empty((n, n), dtype=object)
    for i in range(n):
        out[i, :] = a[i][n:]
    return out


def _dd(M):
    """Partage double-double (hi, lo) d'un tableau mpf : les erreurs sont formées comme (est - hi) - lo."""
    import mpmath as mp

    M = np.asarray(M, dtype=object)
    hi = M.astype(float)
    lo = np.empty(M.shape, dtype=float)
    for idx, v in np.ndenumerate(M):
        lo[idx] = float(v - mp.mpf(hi[idx]))
    return hi, lo


class LiftedReference:
    """Système relevé J x = η sur la trajectoire latente ; blocs diagonaux de J^{-1} par Takahashi (60 chiffres)."""

    def __init__(self, A, R, Pz0, q):
        import mpmath as mp

        with mp.workdps(DPS):
            p = P
            self.A = _to_mp(A)
            Rinv = _mp_inv(_to_mp(R))
            P0 = _to_mp(Pz0)
            M = self.A[:, :p]
            self.Axy, self.Ayy = self.A[:p, p:], self.A[p:, p:]
            EtRinvE = Rinv[:p, :p]
            MtRinvM = M.T.dot(Rinv).dot(M)
            self.Loff = -(Rinv[:p, :].dot(M))
            self.MtRinv = M.T.dot(Rinv)
            self.EtRinv = Rinv[:p, :]
            self.P0yy_inv = _mp_inv(P0[p:, p:])
            self.P0xy = P0[:p, p:]
            self.P00inv = _mp_inv(P0[:p, :p] - self.P0xy.dot(self.P0yy_inv).dot(P0[p:, :p]))
            D = []
            for n in range(N + 1):
                Dn = _mp_zeros((p, p))
                if n == 0:
                    Dn = Dn + self.P00inv
                if n >= 1:
                    Dn = Dn + EtRinvE
                if n <= N - 1:
                    Dn = Dn + MtRinvM
                D.append(Dn)
            self.Dinv = [None] * (N + 1)
            self.T = [None] * (N + 1)
            self.Dinv[0] = _mp_inv(D[0])
            for n in range(1, N + 1):
                self.T[n] = self.Loff.dot(self.Dinv[n - 1])
                self.Dinv[n] = _mp_inv(D[n] - self.T[n].dot(self.Loff.T))
            Pn = [None] * (N + 1)
            Pn[N] = self.Dinv[N]
            for n in range(N - 1, -1, -1):
                W = self.Dinv[n].dot(self.Loff.T)
                Pn[n] = self.Dinv[n] + W.dot(Pn[n + 1]).dot(W.T)
            parts = [_dd(x) for x in Pn]
            self.P = np.array([h for h, _ in parts])
            self.P_lo = np.array([lo for _, lo in parts])

    def mean_dd(self, y):
        import mpmath as mp

        with mp.workdps(DPS):
            p = P
            ym = [_to_mp(np.asarray(y[n], dtype=float).reshape(-1, 1)) for n in range(N + 1)]
            mu0 = self.P0xy.dot(self.P0yy_inv).dot(ym[0])
            c = [None] + [np.vstack([-(self.Axy.dot(ym[n - 1])), ym[n] - self.Ayy.dot(ym[n - 1])])
                          for n in range(1, N + 1)]
            ct = [None] * (N + 1)
            for n in range(N + 1):
                e = _mp_zeros((p, 1))
                if n == 0:
                    e = e + self.P00inv.dot(mu0)
                if n >= 1:
                    e = e - self.EtRinv.dot(c[n])
                if n <= N - 1:
                    e = e + self.MtRinv.dot(c[n + 1])
                ct[n] = e if n == 0 else e - self.T[n].dot(ct[n - 1])
            x = [None] * (N + 1)
            x[N] = self.Dinv[N].dot(ct[N])
            for n in range(N - 1, -1, -1):
                x[n] = self.Dinv[n].dot(ct[n] - self.Loff.T.dot(x[n + 1]))
            parts = [_dd(np.asarray(v, dtype=object).ravel()) for v in x]
        return np.array([h for h, _ in parts]), np.array([lo for _, lo in parts])


# --------------------------------------------------------------------------- lisseurs de la bibliothèque

def _recording(cls):
    """Sous-classe qui garde la covariance lissée AVANT la régularisation en place de la bibliothèque."""

    def _check_covariance(self, mat, k, name=""):
        if name == "PXXkp1_smooth":
            self._raw[int(k)] = np.array(mat, dtype=float, copy=True)
        return cls._check_covariance(self, mat, k, name)

    return type(f"Recording{cls.__name__}", (cls,), {"_check_covariance": _check_covariance})


def _run(cls, param, X, Y, q):
    s = cls(param, sKey=0)
    s._raw = {}
    gen = ((k, X[k].reshape(P, 1).copy(), Y[k].reshape(q, 1).copy()) for k in range(N + 1))
    try:
        s.process_N_data_smoother(N=N, data_generator=gen)
    except Exception as e:  # noqa: BLE001 — un abandon de la bibliothèque est un résultat
        return None, f"{type(e).__name__} : {str(e).splitlines()[0][:160]}" if str(e) else type(e).__name__
    return s, None


def run_case(task) -> dict[str, Any]:
    """Un modèle à un point de balayage : six lisseurs sur n_seeds enregistrements contre la référence exacte."""
    import logging

    import awesomepkf.classes.linear_pks as lpk
    import mpmath as mp

    logging.getLogger("awesomepkf").setLevel(logging.CRITICAL)
    regime, q, value, gen, j, n_seeds = task
    mp.mp.dps = DPS
    model = build_model(regime, q, value, gen, j)
    try:
        param = _param(model, q)
    except ValueError as e:  # la bibliothèque refuse de construire le modèle (covariance jugée invalide)
        return {"regime": regime, "q": q, "valeur": value, "generateur": gen, "modele": j,
                "refuse": str(e).splitlines()[0][:200], "cond_R": float(np.linalg.cond(model["R"])), "lisseurs": {}}
    ref = LiftedReference(param.A, param.mQ, param.Pz0, q)
    den = np.linalg.norm(ref.P, ord=2, axis=(1, 2))
    classes = {name: _recording(getattr(lpk, CLASSES[name])) for name in NAMES}
    out = {name: {"abandon": None, "cov": [], "moy": [], "indefinie": False, "regularisations": 0} for name in NAMES}
    for seed in range(n_seeds):
        X, Y = simulate(model, q, seed)
        xref, xref_lo = ref.mean_dd(Y)
        nx = np.linalg.norm(xref, axis=1).max()
        for name in NAMES:
            o = out[name]
            inst, err = _run(classes[name], param, X, Y, q)
            if err is not None:
                o["abandon"] = o["abandon"] or err
                continue
            H = inst.history
            xs = np.array([np.asarray(H[n]["Xkp1_smooth"], dtype=float).ravel() for n in range(N + 1)])
            Pret = np.array([np.atleast_2d(H[n]["PXXkp1_smooth"]) for n in range(N + 1)])
            Praw = np.array([inst._raw.get(n, Pret[n]) for n in range(N + 1)])
            o["moy"].append(float(np.linalg.norm((xs - xref) - xref_lo, axis=1).max() / nx))
            o["cov"].append(float((np.linalg.norm((Praw - ref.P) - ref.P_lo, ord=2, axis=(1, 2)) / den).max()))
            mins = np.linalg.eigvalsh(0.5 * (Praw + np.transpose(Praw, (0, 2, 1))))[:, 0]
            o["indefinie"] |= bool((mins < 0).any())
            o["regularisations"] += len(getattr(inst, "covariance_regularisations", []) or [])
    return {"regime": regime, "q": q, "valeur": value, "generateur": gen, "modele": j,
            "rho_A": spectral_radius(model["A"]), "cond_R": float(np.linalg.cond(model["R"])),
            "lisseurs": {k: {"abandon": v["abandon"], "indefinie": v["indefinie"],
                             "erreur_cov": max(v["cov"]) if v["cov"] else None,
                             "erreur_moyenne": max(v["moy"]) if v["moy"] else None,
                             "regularisations": v["regularisations"]} for k, v in out.items()}}


def tasks(regime: str, value: float, n_models: int, n_seeds: int, family: str = "couple") -> list[tuple]:
    return [(regime, q, value, gen, j, n_seeds) for gen in FAMILIES[family] for q in QS for j in range(n_models)]


def run_all(task_list: list[tuple], workers: int | None = None) -> list[dict[str, Any]]:
    workers = workers or max(1, min(10, (os.cpu_count() or 2) - 1))
    if workers == 1:
        return [run_case(t) for t in task_list]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(run_case, task_list, chunksize=1))


def summarize(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Par lisseur : nombre d'abandons, de covariances indéfinies, médiane et maximum des erreurs (modèles qui ont tourné)."""
    rows = []
    cases = [c for c in cases if "refuse" not in c]
    for name in NAMES:
        ds = [c["lisseurs"][name] for c in cases]
        ok = [d for d in ds if d["erreur_cov"] is not None]
        cov = [d["erreur_cov"] for d in ok]
        moy = [d["erreur_moyenne"] for d in ok]
        causes: dict[str, int] = {}
        for d in ds:
            if d["abandon"]:
                k = d["abandon"].split(" : ")[0]
                causes[k] = causes.get(k, 0) + 1
        rows.append({
            "lisseur": name, "modeles": len(ds), "abandons": len(ds) - len(ok),
            "covariance_indefinie": sum(d["indefinie"] for d in ok),
            "erreur_cov_mediane": float(np.median(cov)) if cov else None,
            "erreur_cov_max": float(np.max(cov)) if cov else None,
            "erreur_moyenne_mediane": float(np.median(moy)) if moy else None,
            "erreur_moyenne_max": float(np.max(moy)) if moy else None,
            "modeles_regularises": sum(d["regularisations"] > 0 for d in ok),
            "causes_abandon": causes,
        })
    return rows
