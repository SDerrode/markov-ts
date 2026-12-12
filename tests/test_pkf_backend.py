"""Backend awesomePKF — questions types Q4, Q9, Q10, Q17 (filtres couples, lisseurs, rétroaction)."""

from __future__ import annotations

import re

import pytest
from conftest import call_tool, read_resource

from markov_ts.backends import pkf as pkf_backend

_ok, _why = pkf_backend.available()
pytestmark = pytest.mark.skipif(not _ok, reason=f"backend awesomepkf indisponible : {_why}")

from markov_ts.server import mcp  # noqa: E402

Q = [[0.10, 0.05], [0.05, 0.10]]
CLASSICAL = [[0.6, 0.0], [0.3, 0.0]]


def call(name, args=None):
    return call_tool(mcp, name, args)


def test_liste_des_modeles():
    r = call("pkf_list_models")
    assert "model_x1_y1_AQ_pairwise" in r["lineaires"] and "model_x1_y1_LotkaVolterra_pairwise" in r["non_lineaires"]
    assert "wan2000" in r["jeux_de_points_sigma"]


def test_q9_comparaison_des_filtres_non_lineaires():
    r = call("pkf_compare_filters", {"model": "model_x2_y2_pairwise", "N": 300, "seed": 1, "n_particles": 200})
    rows = {row["filtre"]: row for row in r["resultats"]}
    assert set(rows) == {"epkf", "upkf", "ppf"}
    for row in rows.values():
        assert "echec" in row or row["mse_X"] > 0


def test_q9_echec_numerique_rapporte_sans_planter():
    """Sur Lotka-Volterra, graine 1, l'UPKF échoue (sous-dépassement de exp) : c'est signalé, pas une erreur d'outil."""
    r = call("pkf_compare_filters", {"model": "model_x1_y1_LotkaVolterra_pairwise", "N": 500, "seed": 1, "filters": ["epkf", "upkf"]})
    rows = {row["filtre"]: row for row in r["resultats"]}
    assert "mse_X" in rows["epkf"]
    assert "echec" in rows["upkf"] or "mse_X" in rows["upkf"]


def test_q10_q17_six_lisseurs_equivalents():
    r = call("pkf_smooth", {"model": "model_x1_y1_AQ_pairwise", "N": 400, "seed": 2})
    assert len(r["resultats"]) == 6
    assert all(row["ecart_max_a_RTS"] < 1e-12 for row in r["resultats"])
    assert r["gain_du_lissage_pct"] > 0


def test_q4_retroaction_detectee():
    r = call("pkf_backaction_test", {"A": CLASSICAL, "Q": Q, "dim_x": 1, "dim_y": 1,
                                     "simulate_from_A": [[0.6, 0.4], [0.3, 0.4]], "N": 1500, "seed": 7})
    assert r["p_valeur"] < 0.01 and r["ddl"] == 1
    assert abs(r["A_xy_estime"][0][0] - 0.4) < 0.1


def test_q4_pas_de_retroaction():
    r = call("pkf_backaction_test", {"A": CLASSICAL, "Q": Q, "dim_x": 1, "dim_y": 1,
                                     "simulate_from_A": [[0.6, 0.0], [0.3, 0.4]], "N": 1500, "seed": 7})
    assert r["p_valeur"] > 0.05


def test_modele_lineaire_personnalise_et_filtrage():
    lin = {"A": [[0.6, 0.2], [0.3, 0.4]], "Q": Q, "dim_x": 1, "dim_y": 1}
    r = call("pkf_filter", {"linear": lin, "y": [0.1, None, 0.3, -0.2, 0.5, 0.4]})
    assert r["filtre"] == "pkf" and r["n_manquants"] == 1


def test_valeurs_manquantes_refusees_par_les_filtres_non_lineaires():
    """Seul Linear_PKF traite les valeurs manquantes : les autres filtres les refusent avec un message clair."""
    y = [0.1, None, 0.3, -0.2, 0.5, 0.4]
    for filtre in ("auto", "upkf", "epkf"):
        with pytest.raises(RuntimeError, match="valeur\\(s\\) manquante\\(s\\).*pkf"):
            call("pkf_filter", {"model": "model_x1_y1_SinCoupling_pairwise", "y": y, "filter": filtre})
    r = call("pkf_filter", {"model": "model_x1_y1_SinCoupling_pairwise", "y": [0.1, 0.2, 0.3, -0.2, 0.5, 0.4]})
    assert r["filtre"] == "upkf" and "note" not in r


def test_modele_instable_refuse():
    with pytest.raises(RuntimeError, match="stable"):
        call("pkf_simulate", {"linear": {"A": [[1.1, 0.0], [0.0, 0.5]], "Q": Q, "dim_x": 1, "dim_y": 1}})


def test_lisseur_sur_modele_non_lineaire_refuse():
    with pytest.raises(RuntimeError, match="linéaire"):
        call("pkf_smooth", {"model": "model_x1_y1_LotkaVolterra_pairwise"})


def test_citation_hal():
    assert "hal-05645741" in read_resource(mcp, "markov://awesomepkf/citation")


def test_q40_lisseurs_non_lineaires():
    r = call("pkf_smooth_nonlinear", {"model": "model_x1_y1_SinCoupling_pairwise", "N": 300})  # 5 graines par défaut
    rows = {row["lisseur"]: row for row in r["resultats"]}
    assert r["couple"] and set(rows) == {"epks", "upks", "pps"}  # UKS exclu d'office sur un modèle couple
    assert r["graines"] == [0, 1, 2, 3, 4] and len(rows["upks"]["mse_X_lisse_par_graine"]) == 5
    assert rows["upks"]["gain_du_lissage_pct"] > 10 and rows["pps"]["gain_du_lissage_pct"] > 10
    # Dégradation quasi systématique ; sur la graine 0 l'écart n'est que de ~5 % et peut basculer selon la
    # machine (arithmétique flottante, modèle très non linéaire) : 4 ou 5 simulations sur 5.
    assert "alerte" in rows["epks"]
    assert re.search(r"Dégradation sur [45] simulation\(s\) sur 5", rows["epks"]["alerte"])
    assert r["meilleur_lisseur"] in ("upks", "pps") and "non publié" in r["note_articles"]
    one = call("pkf_smooth_nonlinear", {"model": "model_x1_y1_SinCoupling_pairwise", "N": 100, "n_seeds": 1, "smoothers": ["epks"]})
    assert "indicatif" in one["lecture"] and "mse_X_lisse_par_graine" not in one["resultats"][0]


def test_lisseurs_non_lineaires_modele_classique_et_refus():
    r = call("pkf_smooth_nonlinear", {"model": "model_x1_y1_Sinus_classic", "N": 150, "seed": 1, "smoothers": ["uks", "epks"]})
    assert not r["couple"] and all("mse_X_lisse" in row for row in r["resultats"])
    with pytest.raises(RuntimeError, match="UKS classique"):
        call("pkf_smooth_nonlinear", {"model": "model_x1_y1_SinCoupling_pairwise", "smoothers": ["uks"]})
    with pytest.raises(RuntimeError, match="trop coûteux"):
        call("pkf_smooth_nonlinear", {"model": "model_x1_y1_SinCoupling_pairwise", "N": 20_000, "n_particles": 500})


# --------------------------------------------------------------------------- lettre SPL

def test_spl_un_modele_regime_d():
    """Un modèle G1 sous une loi a priori très large : RTS et VAR restent précis, BF perd sa covariance (indéfinie)."""
    from markov_ts.backends.pkf import spl

    r = spl.run_case(("D", 1, 1e10, "G1", 0, 1))["lisseurs"]
    assert all(r[n]["abandon"] is None for n in spl.NAMES)
    assert r["RTS"]["erreur_cov"] < 1e-6 and not r["RTS"]["indefinie"]
    assert r["VAR"]["erreur_cov"] < 1e-12 and r["VAR"]["erreur_moyenne"] < 1e-12
    assert r["BF"]["indefinie"] and r["BF"]["erreur_cov"] > 1e-3
    assert r["2F"]["erreur_cov"] > 1e-2


def test_spl_outil_reduit():
    r = call("pkf_reproduce_spl", {"regime": "U", "n_modeles": 1, "n_seeds": 1})
    (point,) = r["resultats"]
    assert point["1-rho"] == 1e-4 and [x["lisseur"] for x in point["lisseurs"]] == ["RTS", "BF", "MBF", "2F", "DWY", "VAR"]
    assert all(x["modeles"] == 4 for x in point["lisseurs"])
    assert "doc_read" in r["comparer_avec"] and "Joseph" in r["non_couvert"]
    assert r["figure"].endswith("spl_regime_U.png")


def test_spl_arguments_invalides():
    with pytest.raises(RuntimeError, match="regime"):
        call("pkf_reproduce_spl", {"regime": "Z"})
    with pytest.raises(RuntimeError, match="grille"):
        call("pkf_reproduce_spl", {"regime": "D", "valeurs": [3.0]})
    with pytest.raises(RuntimeError, match="trop long"):
        call("pkf_reproduce_spl", {"regime": "D", "points": "balayage", "n_seeds": 3})


@pytest.mark.slow
def test_spl_regime_d_complet():
    """Régime D à s = 1e10, 80 modèles : comptes de la lettre (BF/MBF indéfinies sur 60/51, 2F/DWY abandonnent sur
    29/32) à un ou deux modèles près, l'arrondi dépendant de l'environnement numérique."""
    r = call("pkf_reproduce_spl", {"regime": "D", "n_seeds": 1})
    rows = {x["lisseur"]: x for x in r["resultats"][0]["lisseurs"]}
    assert rows["RTS"]["abandons"] == 0 and rows["RTS"]["covariance_indefinie"] == 0
    assert 57 <= rows["BF"]["covariance_indefinie"] <= 63 and 48 <= rows["MBF"]["covariance_indefinie"] <= 54
    assert 27 <= rows["2F"]["abandons"] <= 31 and 30 <= rows["DWY"]["abandons"] <= 34
    assert rows["VAR"]["abandons"] == 0 and rows["VAR"]["erreur_cov_max"] < 1e-8


def test_spl_modeles_classiques_reduit():
    """Mesures presque sans bruit sur des modèles y = Hx + v : la famille classique passe par les générateurs T1/T2."""
    r = call("pkf_reproduce_spl", {"regime": "C", "famille": "classique", "n_modeles": 1, "n_seeds": 1})
    assert r["famille"] == "classique" and r["regime"]["parametre"] == "delta" and "delta" in r["resultats"][0]
    assert "Classical models" in r["comparer_avec"]
    rows = {x["lisseur"]: x for x in r["resultats"][0]["lisseurs"]}
    assert rows["RTS"]["abandons"] == 0 and rows["RTS"]["modeles"] == 4
    assert r["figure"].endswith("spl_classique_regime_C.png")


@pytest.mark.slow
def test_spl_classiques_regime_d_complet():
    """Paragraphe « Classical models » : sous une loi a priori large, 2F et DWY abandonnent sur les 80 modèles."""
    r = call("pkf_reproduce_spl", {"regime": "D", "famille": "classique", "n_seeds": 1})
    rows = {x["lisseur"]: x for x in r["resultats"][0]["lisseurs"]}
    assert rows["2F"]["abandons"] == 80 and rows["DWY"]["abandons"] == 80
    assert rows["RTS"]["abandons"] == 0 and rows["RTS"]["covariance_indefinie"] == 0
    assert rows["BF"]["covariance_indefinie"] > 40 and rows["MBF"]["covariance_indefinie"] > 30


# --------------------------------------------------------------------------- article TSP

def test_tsp_illustration_graine_42():
    """Table III (graine 42) : MSE 0,0360, MAE 0,1493, NEES 1,0747, NIS 0,9554 pour l'EPKF ; PPF 0,0361."""
    r = call("pkf_reproduce_tsp", {"experience": "illustration", "n_seeds": 2})
    t = r["table_graine_42"]
    assert t["EPKF"]["mse_total"] == pytest.approx(0.0360, abs=1e-4) and t["EPKF"]["mae_total"] == pytest.approx(0.1493, abs=1e-4)
    assert t["EPKF"]["nees_mean"] == pytest.approx(1.0747, abs=1e-3) and t["EPKF"]["nis_mean"] == pytest.approx(0.9554, abs=1e-4)
    assert t["PPF"]["mse_total"] == pytest.approx(0.0361, abs=1e-4) and t["PPF"]["nis_mean"] is None
    assert r["modele_augmente"]["UKF-aug"]["mse_total"] == pytest.approx(0.0360, abs=1e-4)
    assert r["mse_sur_graines"]["EPKF"]["n"] == 2 and "S&P 500" in r["non_couvert"]
    assert r["figure"].endswith("tsp_illustration.png")


def test_tsp_retroaction_reduit():
    r = call("pkf_reproduce_tsp", {"experience": "retroaction", "n_seeds": 2})
    rows = {row["b"]: row for row in r["resultats"]}
    assert set(rows) == {0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0}
    assert rows[6.0]["mse_EKF-naif"]["moyenne"] > 100 * rows[6.0]["mse_EPKF"]["moyenne"]


def test_tsp_arguments_invalides():
    with pytest.raises(RuntimeError, match="experience"):
        call("pkf_reproduce_tsp", {"experience": "reel"})


@pytest.mark.slow
def test_tsp_multiplicatif_complet():
    """Table IV : EPKF 0,986 puis UPKF 0,999 comme le manuscrit. L'UKF augmenté (2,106 … 1,078 dans le manuscrit,
    obtenus avec le défaut de bruit additif d'awesomePKF ≤ 2.18) est corrigé depuis awesomePKF 2.19 : NEES ≈ 1."""
    r = call("pkf_reproduce_tsp", {"experience": "multiplicatif"})
    rows = {row["sigma_vy"]: row for row in r["resultats"]}
    for s, v in ((0.1, 0.986), (0.316, 0.999), (0.707, 0.999), (1.0, 0.999)):
        assert rows[s]["nees_UKF-aug"]["moyenne"] == pytest.approx(v, abs=1e-3)
    assert "2,106" in r["ecart_manuscrit"] and "2.19" in r["ecart_manuscrit"]
    assert rows[0.1]["nees_EPKF"]["moyenne"] == pytest.approx(0.986, abs=1e-3)
    assert rows[0.316]["nees_UPKF"]["moyenne"] == pytest.approx(0.999, abs=1e-3)


def test_les_reproductions_ne_coupent_pas_les_avertissements_des_autres_outils():
    """_quiet fait taire awesomepkf le temps d'une reproduction, puis rétablit le niveau du journal."""
    import logging
    import pickle

    from markov_ts.backends.pkf import spl, tsp

    logger = logging.getLogger("awesomepkf")
    avant = logger.level
    with tsp._quiet():
        assert logger.level == logging.CRITICAL
    assert logger.level == avant
    # les fonctions décorées restent envoyables aux processus de calcul
    for fn in (tsp.illustration_one, tsp.multip_one, tsp.backaction_one, spl.run_case):
        assert pickle.loads(pickle.dumps(fn)) is fn


def test_q_singuliere_valide_acceptee():
    """Q de rang 1 (0,3 × 0,147 = 0,21²) : sa plus petite valeur propre calculée vaut ≈ -3e-18, pas un vrai négatif."""
    lin = {"A": [[0.6, 0.2], [0.3, 0.4]], "Q": [[0.3, 0.21], [0.21, 0.147]], "dim_x": 1, "dim_y": 1}
    r = call("pkf_filter", {"linear": lin, "y": [0.1, 0.2, 0.3, -0.2, 0.5, 0.4]})
    assert r["filtre"] == "pkf"
    lin["Q"] = [[0.3, 0.3], [0.3, 0.1]]  # vraiment indéfinie
    with pytest.raises(RuntimeError, match="semi-définie positive"):
        call("pkf_filter", {"linear": lin, "y": [0.1, 0.2, 0.3, -0.2, 0.5, 0.4]})


def test_appels_trop_longs_refuses_avant_calcul():
    m = "model_x1_y1_SinCoupling_pairwise"
    with pytest.raises(RuntimeError, match="longueur × n_particles"):
        call("pkf_filter", {"model": m, "y": [0.1] * 2000, "filter": "ppf", "n_particles": 10_000})
    with pytest.raises(RuntimeError, match="N × n_seeds × filtres"):
        call("pkf_compare_filters", {"model": m, "N": 50_000, "n_seeds": 50, "filters": ["epkf"]})
    with pytest.raises(RuntimeError, match="N × n_seeds × lisseurs"):
        call("pkf_smooth_nonlinear", {"model": m, "N": 20_000, "n_seeds": 30, "smoothers": ["epks"]})


def test_filtres_classiques_refuses_sur_modele_couple():
    """UKF et PF ne s'appliquent pas à un modèle couple : refus clair au lieu de lignes « echec » à chaque graine."""
    with pytest.raises(RuntimeError, match="ukf, pf ne s'appliquent pas à un modèle couple"):
        call("pkf_compare_filters", {"model": "model_x1_y1_SinCoupling_pairwise", "N": 50, "n_seeds": 1,
                                     "filters": ["epkf", "ukf", "pf"]})
