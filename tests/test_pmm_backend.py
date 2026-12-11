"""Jeu d'évaluation du pilote (Annexe A de l'étude de faisabilité).

Chaque test porte le numéro de la question type (Qnn) qu'il vérifie.
Les tests passent par le protocole MCP (client en mémoire), comme le ferait un agent.
"""

from __future__ import annotations

import json
from typing import Any

import anyio
import numpy as np
import pytest
from mcp import Client

from markov_ts.backends import pmm as pmm_backend

_ok, _why = pmm_backend.available()
pytestmark = pytest.mark.skipif(not _ok, reason=f"backend pmmforecast indisponible : {_why}")

from markov_ts.server import mcp  # noqa: E402

STRICT_HMM = dict(a=0.7, b=0.3, c=0.7 * 0.09, d=0.21, e=0.21)
PAPER_PMM = dict(a=0.9, b=-0.2, c=0.036, d=-0.38, e=-0.58)
MODERATE = dict(a=0.5, b=0.3, c=0.1, d=0.4, e=0.2)


def call(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    async def run() -> Any:
        async with Client(mcp) as c:
            return await c.call_tool(name, args or {})

    r = anyio.run(run)
    if r.is_error:
        raise RuntimeError(r.content[0].text)
    if r.structured_content is not None:
        sc = r.structured_content
        return sc.get("result", sc) if set(sc) == {"result"} else sc
    return json.loads(r.content[0].text)


def simulate(params: dict, n: int, seed: int) -> tuple[list[float], list[float]]:
    import pandas as pd

    out = call("pmm_simulate", {**params, "n_samples": n, "seed": seed})
    df = pd.read_csv(out["fichier"])
    return df["x"].tolist(), df["y"].tolist()


# --------------------------------------------------------------------------- protocole


def test_server_expose_les_outils_et_ressources():
    async def run():
        async with Client(mcp) as c:
            tools = {t.name for t in (await c.list_tools()).tools}
            res = {str(r.uri) for r in (await c.list_resources()).resources}
            prompts = {p.name for p in (await c.list_prompts()).prompts}
            return tools, res, prompts

    tools, res, prompts = anyio.run(run)
    assert {
        "pmm_check_model", "pmm_simulate", "pmm_fit", "pmm_lrt_hmm_vs_pmm", "pmm_diagnostics",
        "pmm_normality_check", "pmm_filter", "pmm_forecast", "pmm_theoretical_mse", "pmm_reproduce_table1",
    } <= tools
    assert "markov://pmmforecast/citation" in res
    assert {"choisir_modele", "reproduire_article"} <= prompts


# --------------------------------------------------------------------------- Q1 : HMM ou PMM ?


def test_q1_lrt_ne_rejette_pas_un_hmm():
    x, y = simulate(STRICT_HMM, 3000, seed=1)
    r = call("pmm_lrt_hmm_vs_pmm", {"x": x, "y": y})
    assert r["p_valeur_asymptotique_chi2"] > 0.01
    assert "non rejetée" in r["decision"]


def test_q1_lrt_rejette_un_pmm():
    x, y = simulate(PAPER_PMM, 3000, seed=2)
    r = call("pmm_lrt_hmm_vs_pmm", {"x": x, "y": y})
    assert r["p_valeur_asymptotique_chi2"] < 1e-3
    assert r["aic"]["prefere"].lower() == "pmm"
    assert "rejetée" in r["decision"] and "non rejetée" not in r["decision"]


def test_q1_serie_courte_conseille_le_bootstrap():
    x, y = simulate(MODERATE, 120, seed=3)
    r = call("pmm_lrt_hmm_vs_pmm", {"x": x, "y": y})
    assert "bootstrap" in r.get("conseil", "")


# --------------------------------------------------------------------------- Q2 : gaussien ?


def test_q2_normalite_gaussienne_acceptee():
    _, y = simulate(MODERATE, 2000, seed=4)
    assert call("pmm_normality_check", {"y": y})["marginale_compatible_gaussienne"] is True


def test_q2_normalite_rejetee_si_queues_lourdes():
    rng = np.random.default_rng(0)
    y = rng.standard_t(df=2, size=2000).tolist()
    r = call("pmm_normality_check", {"y": y})
    assert r["marginale_compatible_gaussienne"] is False
    assert "awesomePMC" in r["lecture"]


# --------------------------------------------------------------------------- Q8 : trous + prévision


def test_q8_valeurs_manquantes_et_prevision(tmp_path):
    _, y = simulate(MODERATE, 400, seed=5)
    rng = np.random.default_rng(1)
    y_gap = [None if rng.random() < 0.15 else v for v in y]
    n_missing = sum(v is None for v in y_gap)

    f = call("pmm_filter", {**MODERATE, "y": y_gap})
    assert f["n_manquants"] == n_missing
    assert len(f["valeurs_manquantes_predites"]) == min(n_missing, 200)

    p = call("pmm_forecast", {**MODERATE, "y": y_gap, "horizon": 12})
    assert len(p["y_prevu"]) == 12
    widths = [hi - lo for lo, hi in p["y_intervalle"]]
    assert all(w2 >= w1 - 1e-9 for w1, w2 in zip(widths, widths[1:], strict=False))  # incertitude croissante


def test_q8_couverture_des_intervalles_a_un_pas():
    """Sur données simulées, l'intervalle à 95 % à un pas couvre ~95 % des valeurs."""
    _, y = simulate(MODERATE, 3000, seed=6)
    y = np.asarray(y)
    hits, n_tests = 0, 150
    for k in range(n_tests):
        end = 2000 + k
        p = call("pmm_forecast", {**MODERATE, "y": y[:end].tolist(), "horizon": 1})
        lo, hi = p["y_intervalle"][0]
        hits += lo <= y[end] <= hi
    assert 0.88 <= hits / n_tests <= 1.0


# --------------------------------------------------------------------------- Q11 : estimation


def test_q11_mle_retrouve_les_parametres():
    x, y = simulate(MODERATE, 5000, seed=7)
    r = call("pmm_fit", {"x": x, "y": y, "method": "mle"})
    est = r["modele"]["parametres"]
    se = r["erreurs_standard"]
    for k, v in MODERATE.items():
        assert abs(est[k] - v) < max(4 * (se[k] or 0), 0.03), (k, est[k], v, se[k])


def test_q11_y_seul_signale_l_identifiabilite_faible():
    _, y = simulate(MODERATE, 1500, seed=8)
    r = call("pmm_fit", {"y": y})
    assert r["methode"] == "mle_y_only"
    assert "FAIBLE" in r["identifiabilite"]
    assert "x_ignore" not in r  # X non fourni : rien à signaler


def test_x_ignore_signale_quand_auto_passe_a_y_seul():
    """Un seul trou dans x fait passer « auto » à mle_y_only : la réponse dit que X n'a pas servi."""
    x, y = simulate(MODERATE, 300, seed=9)
    x[5] = None
    r = call("pmm_fit", {"x": x, "y": y})
    assert r["methode"] == "mle_y_only" and "NON utilisé" in r["x_ignore"]


def test_n_lags_borne():
    """n_lags = 0 donnait une p-valeur NaN et déclarait mal spécifié un modèle correct."""
    x, y = simulate(MODERATE, 300, seed=10)
    for outil, args in (("pmm_diagnostics", {**MODERATE, "x": x, "y": y}), ("pmm_normality_check", {"y": y})):
        for lags in (0, -3, 101):
            with pytest.raises(RuntimeError, match="n_lags"):
                call(outil, {**args, "n_lags": lags})


# --------------------------------------------------------------------------- Q15 / Q25 : article


def test_q15_q25_table1_forme_fermee():
    r = call("pmm_reproduce_table1", {"n_exp": 0})
    assert abs(r["forme_fermee"]["pmm"] - 0.575) < 0.005
    assert abs(r["forme_fermee"]["hmm"] - 0.817) < 0.005


def test_q15_surcout_hmm_coherent_avec_table1():
    r = call("pmm_theoretical_mse", {**PAPER_PMM, "n_samples": 80, "start_predict_index": 40})
    cmp = r["comparaison_hmm"]
    assert cmp["surcout_moyen_prediction"] > 0.2
    assert abs(cmp["mse_prediction_X_moyenne_filtre_hmm"] - 0.817) < 0.01


@pytest.mark.slow
def test_q25_table1_monte_carlo():
    r = call("pmm_reproduce_table1", {"n_exp": 5000})
    mc = r["monte_carlo"]
    assert abs(mc["pmm"] - 0.575) < 0.02
    assert abs(mc["hmm"] - 0.817) < 0.02


# --------------------------------------------------------------------------- Q16 : asymptote


def test_q16_mse_filtrage_converge():
    short = call("pmm_theoretical_mse", {**MODERATE, "n_samples": 300, "start_predict_index": 299, "compare_with_hmm": False})
    long_ = call("pmm_theoretical_mse", {**MODERATE, "n_samples": 2000, "start_predict_index": 1999, "compare_with_hmm": False})
    assert abs(short["mse_filtrage_X_asymptotique"] - long_["mse_filtrage_X_asymptotique"]) < 1e-8
    assert 0 < long_["mse_filtrage_X_asymptotique"] < 1


# --------------------------------------------------------------------------- Q31 : citation


def test_q31_citation_contient_le_doi():
    async def run():
        async with Client(mcp) as c:
            return await c.read_resource("markov://pmmforecast/citation")

    text = anyio.run(run).contents[0].text
    assert "10.1109/MCSI60294.2023.00009" in text


# --------------------------------------------------------------------------- garde-fous (Q39–Q43, côté outils)


def test_garde_fou_lrt_sans_x_refuse():
    _, y = simulate(MODERATE, 300, seed=9)
    with pytest.raises(RuntimeError, match="exige X et Y"):
        call("pmm_lrt_hmm_vs_pmm", {"y": y})


def test_garde_fou_tuple_invalide():
    with pytest.raises(RuntimeError, match="invalide|must not"):
        call("pmm_check_model", {"a": 0.9, "b": 1.0, "c": 0.1, "d": 0.1, "e": 0.1})


def test_garde_fou_mle_joint_avec_trous_refuse():
    x, y = simulate(MODERATE, 300, seed=10)
    y[10] = None
    with pytest.raises(RuntimeError, match="valeurs manquantes"):
        call("pmm_fit", {"x": x, "y": y, "method": "mle"})


def test_instructions_contiennent_les_garde_fous():
    txt = mcp.instructions or ""
    for mot in ("de tête", "faiblement identifiables", "conseil financier", "awesomePMC", "ne le trouves pas"):
        assert mot in txt


# --------------------------------------------------------------------------- retours de la session de test


def test_y_seul_sans_avertissement_sur_les_modeles_intermediaires():
    """Les avertissements des points de départ et du sous-modèle AR(1) ne doivent pas remonter."""
    _, y = simulate(MODERATE, 2000, seed=42)
    r = call("pmm_fit", {"y": y, "method": "mle_y_only"})
    est = tuple(r["modele"]["parametres"].values())
    for note in r.get("avertissements_bibliotheque", []):
        if "for tuple (" in note:
            vals = tuple(float(v) for v in note.split("for tuple (")[1].split(")")[0].split(","))
            assert np.allclose(vals, est, atol=1e-5), note
    assert "params_from_y_only" in r["consigne_suite"]


def test_avertissement_conserve_pour_le_modele_renvoye():
    """Un avertissement qui concerne le modèle de l'utilisateur, lui, est conservé."""
    showcase = dict(a=6 / 11, b=3 / 11, c=1 / 11, d=10 / 11, e=10 / 11)  # rayon spectral ≈ 0,995
    r = call("pmm_check_model", showcase)
    assert any("slow mixing" in n for n in r.get("avertissements_bibliotheque", []))


def test_x_non_renvoye_si_parametres_issus_de_y_seul():
    _, y = simulate(MODERATE, 300, seed=11)
    p = call("pmm_forecast", {**MODERATE, "y": y, "horizon": 5, "params_from_y_only": True})
    assert "x_prevu_reduit" not in p and "n'ont pas de sens" in p["x"]
    f = call("pmm_filter", {**MODERATE, "y": y, "params_from_y_only": True})
    assert "E_X_sachant_Y" not in f and "x" in f
    import pandas as pd
    assert "x_prevu" not in pd.read_csv(p["fichier"]).columns
    assert "E_X_sachant_Y" not in pd.read_csv(f["fichier"]).columns


def test_x_renvoye_par_defaut_avec_sa_condition_de_validite():
    _, y = simulate(MODERATE, 300, seed=12)
    p = call("pmm_forecast", {**MODERATE, "y": y, "horizon": 5})
    assert len(p["x_prevu_reduit"]) == 5 and "mle_y_only" in p["x_valable_si"]


def test_bootstrap_trop_long_refuse_avant_calcul():
    x, y = simulate(MODERATE, 20_000, seed=11)
    with pytest.raises(RuntimeError, match="Bootstrap trop long"):
        call("pmm_lrt_hmm_vs_pmm", {"x": x, "y": y, "n_bootstrap": 2000})


def test_alpha_borne_et_etiquette_exacte():
    """alpha = 0,025 donne un intervalle à 97,5 % (et non « 97pct ») ; alpha hors de ]0, 1[ est refusé."""
    x, y = simulate(MODERATE, 2000, seed=12)
    r = call("pmm_fit", {"x": x, "y": y, "method": "mle", "alpha": 0.025})
    assert "intervalles_confiance_97.5pct" in r
    for a in (0, 1, 1.5, -0.1):
        with pytest.raises(RuntimeError, match="alpha"):
            call("pmm_normality_check", {"y": y, "alpha": a})


def test_prevision_longue_signale_la_troncature():
    """Au-delà de 200 pas, la réponse le dit et donne le dernier pas ; le fichier contient tout."""
    import pandas as pd

    _, y = simulate(MODERATE, 500, seed=13)
    r = call("pmm_forecast", {**MODERATE, "y": y, "horizon": 300})
    assert len(r["y_prevu"]) == 200 and "300" in r["tronque"]
    assert pd.read_csv(r["fichier"])["y_prevu"].iloc[-1] == pytest.approx(r["y_prevu_dernier_pas"], abs=1e-6)
    assert "tronque" not in call("pmm_forecast", {**MODERATE, "y": y, "horizon": 10})
