"""Backend awesomeTMC — questions types Q13, Q14 (exactitude des filtres dans les systèmes à sauts)."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import call_tool, read_resource

from markov_ts.backends import tmc as tmc_backend

_ok, _why = tmc_backend.available()
pytestmark = pytest.mark.skipif(not _ok, reason=f"backend awesometmc indisponible : {_why}")

from markov_ts.server import mcp  # noqa: E402


def call(name, args=None):
    return call_tool(mcp, name, args)


def _non_ab_model() -> dict:
    """Modèle M1 dont on perturbe A : la contrainte AB n'est plus satisfaite."""
    from awesometmc.experiments.models_paper import get_params

    d = get_params("M1")
    lst = lambda key: [np.asarray(m).tolist() for m in d[key]]  # noqa: E731
    A = lst("A_list")
    A[0][0][0] += 0.2
    return {"K": d["K"], "q": d["q"], "s": d["s"], "P": np.asarray(d["P"]).tolist(), "A_list": A, "B_list": lst("B_list"),
            "C_list": lst("C_list"), "D_list": lst("D_list"), "Sigma_U_list": lst("Sigma_U_list"),
            "Delta_list": lst("Delta_list"), "Sigma_V_list": lst("Sigma_V_list")}


def test_liste_des_modeles():
    noms = {m["nom"] for m in call("tmc_list_models")["modeles"]}
    assert {"M1", "M2", "M3", "model_gss_K2_q1_s1"} <= noms


def test_q13_contrainte_AB_sur_les_modeles_de_l_article():
    for m in ("M1", "M2", "M3"):
        ex = call("tmc_describe_model", {"model": m})["exactitude"]
        assert ex["contrainte_AB_satisfaite"] and ex["residu_AB_max"] < 1e-8


def test_q13_modele_hors_AB_detecte_et_filtre_exact_refuse():
    custom = _non_ab_model()
    ex = call("tmc_describe_model", {"custom": custom})["exactitude"]
    assert ex["contrainte_AB_satisfaite"] is False
    with pytest.raises(RuntimeError, match="contrainte AB"):
        call("tmc_compare_filters", {"custom": custom, "methods": ["exact"], "N": 100})
    y = call("tmc_simulate", {"custom": custom, "N": 50, "seed": 0})["fichier"]
    with pytest.raises(RuntimeError, match="contrainte AB"):
        call("tmc_filter", {"custom": custom, "y_path": y, "method": "exact"})


def test_q14_gpb2_exact_imm_non_exact_sur_M1():
    """Domaines d'exactitude (Lehmann & Derrode) : sur M1, GPB2 est exact, IMM ne l'est pas."""
    ex = call("tmc_describe_model", {"model": "M1"})["exactitude"]
    assert ex["GPB2_exact"] and not ex["IMM_exact"]
    r = call("tmc_compare_filters", {"model": "M1", "N": 500, "methods": ["exact", "gpb2", "imm"]})
    ecart = {row["filtre"]: row["ecart_max_au_filtre_exact"] for row in r["resultats"]}
    assert ecart["exact"] == 0.0
    assert ecart["gpb2"] < 1e-10      # exact à la précision machine
    assert ecart["imm"] > 1e-6        # approché


def test_oracle_est_une_borne_inferieure():
    r = call("tmc_compare_filters", {"model": "model_gss_K2_q1_s1", "N": 2000, "methods": ["exact", "oracle"]})
    mse = {row["filtre"]: row["mse_X"] for row in r["resultats"]}
    assert mse["oracle"] < mse["exact"]


def test_filtrage_de_donnees_et_simulation():
    import pandas as pd

    s = call("tmc_simulate", {"model": "M1", "N": 200, "seed": 3})
    df = pd.read_csv(s["fichier"])
    f = call("tmc_filter", {"model": "M1", "y_path": s["fichier"]})
    assert f["exact"] is True and f["N"] == len(df)


def test_modele_inconnu_message_explicite():
    with pytest.raises(RuntimeError, match="Modèle inconnu"):
        call("tmc_describe_model", {"model": "M9"})


def test_citation_signale_les_travaux_non_publies():
    txt = read_resource(mcp, "markov://awesometmc/citation")
    assert "10.5281/zenodo.23081190" in txt and "préparation" in txt



def test_comparaison_sur_plusieurs_graines():
    r = call("tmc_compare_filters", {"model": "M1", "N": 300, "methods": ["exact", "gpb2", "imm", "oracle"]})
    rows = {row["filtre"]: row for row in r["resultats"]}
    assert r["graines"] == [0, 1, 2, 3, 4] and len(rows["imm"]["mse_X_par_graine"]) == 5
    assert rows["gpb2"]["ecart_max_au_filtre_exact"] < 1e-10  # GPB2 exact sur M1, sur toutes les graines
    assert all("meilleur_sur_graines" not in row for row in rows.values())  # filtre exact présent : pas de classement
    r2 = call("tmc_compare_filters", {"model": "M1", "N": 200, "methods": ["imm", "kalman", "oracle"], "n_seeds": 3})
    rows2 = {row["filtre"]: row for row in r2["resultats"]}
    assert "meilleur_sur_graines" in rows2["imm"] and "meilleur_sur_graines" not in rows2["oracle"]


def test_q26_reproduction_tac_famille_n():
    r = call("tmc_reproduce_tac", {"famille": "N", "points": "extremites"})
    rows = {row["valeur"]: row for row in r["resultats"]}
    assert set(rows) == {0.4, 1.0} and all(row["quadrature"]["convergee"] for row in rows.values())
    # valeurs de la section V-C : 100Δ de 2,94 à 8,35, CGOMSM2 meilleure approximation, ER de 0,740 à 0,688
    assert rows[0.4]["cent_delta"] == pytest.approx(2.94, abs=0.01) and rows[1.0]["cent_delta"] == pytest.approx(8.35, abs=0.01)
    assert rows[0.4]["ER"] == pytest.approx(0.740, abs=1e-3) and rows[1.0]["ER"] == pytest.approx(0.6885, abs=1e-3)
    assert all(row["meilleure_approximation"] == "CGOMSM2" for row in rows.values())
    assert rows[1.0]["decomposition_cent_delta"] == {"regression": 1.2, "poids": 23.4, "interaction": -16.2}
    assert "V-D" in r["non_couvert"]


@pytest.mark.slow
def test_q26_reproduction_tac_famille_m_complete():
    r = call("tmc_reproduce_tac", {"famille": "M"})
    rows = {row["valeur"]: row for row in r["resultats"]}
    assert len(rows) == 11 and rows[0.0]["cent_delta"] == pytest.approx(-5.65, abs=0.01)
    assert rows[0.5]["cent_delta"] == pytest.approx(-13.82, abs=0.01) and rows[0.5]["R1p"] == pytest.approx(0.653, abs=1e-3)
    assert all(row["meilleure_approximation"] == "CGOMSM1" for row in rows.values())


def test_reproduction_tac_arguments_invalides():
    with pytest.raises(RuntimeError, match="famille"):
        call("tmc_reproduce_tac", {"famille": "Z"})


def test_modele_personnalise_demesure_refuse_avant_allocation():
    """Tailles et longueurs de listes vérifiées avant de construire la moindre matrice."""
    base = _non_ab_model()
    with pytest.raises(RuntimeError, match="q, s ≤ 50"):
        call("tmc_describe_model", {"custom": base | {"q": 50_000}})
    with pytest.raises(RuntimeError, match="C_list doit être une liste de K = 2"):
        call("tmc_describe_model", {"custom": base | {"C_list": base["C_list"][:1]}})
    with pytest.raises(RuntimeError, match="P doit être une matrice K × K"):
        call("tmc_describe_model", {"custom": base | {"P": [[1.0]]}})


def test_observations_vides_ou_fichier_absent_message_clair(tmp_path):
    with pytest.raises(RuntimeError, match="moins de 5 instants"):
        call("tmc_filter", {"model": "M1", "y": []})
    with pytest.raises(RuntimeError, match="fichier introuvable"):
        call("tmc_filter", {"model": "M1", "y_path": str(tmp_path / "absent.csv")})


def test_noms_de_filtres_caches_refuses():
    """ngh_kf, gpb2_online, cgo : non documentés, ils contournaient le contrôle de la contrainte AB."""
    y = call("tmc_simulate", {"model": "M1", "N": 50, "seed": 0})["fichier"]
    for m in ("ngh_kf", "gpb2_online", "cgo"):
        with pytest.raises(RuntimeError, match="Filtre inconnu"):
            call("tmc_filter", {"model": "M1", "y_path": y, "method": m})
