"""Backend awesomePMC — questions types Q5, Q6, Q7 (classification non supervisée, copules)."""

from __future__ import annotations

import pandas as pd
import pytest
from conftest import call_tool, read_resource

from markov_ts.backends import pmc as pmc_backend

_ok, _why = pmc_backend.available()
pytestmark = pytest.mark.skipif(not _ok, reason=f"backend awesomepmc indisponible : {_why}")

from markov_ts.server import mcp  # noqa: E402


def call(name, args=None):
    return call_tool(mcp, name, args)


@pytest.fixture
def sp2016():
    s = call("pmc_simulate", {"model": "sp2016_gice_k2", "N": 3000, "seed": 1})
    return pd.read_csv(s["fichier"])


def test_liste_et_lecture_d_un_modele():
    noms = {m["nom"] for m in call("pmc_list_models")["modeles"]}
    assert {"hmc_in_gauss_k2", "pmc_gauss_k2", "sp2016_gice_k2"} <= noms
    g = call("pmc_get_model", {"model": "sp2016_gice_k2"})
    assert g["resume"]["variante"] == "PMC" and "copulas" in g["toml"] and len(g["resume"]["copules"]) == 4


def test_q7_classification_supervisee(sp2016):
    r = call("pmc_classify", {"model": "sp2016_gice_k2", "y": sp2016.Y.tolist(), "x_true": sp2016.X.tolist()})
    assert r["taux_erreur"] < 0.08


def test_le_toml_modifie_est_accepte(sp2016):
    toml = call("pmc_get_model", {"model": "sp2016_gice_k2"})["toml"]
    r = call("pmc_classify", {"model_toml": toml, "y": sp2016.Y.tolist()[:500]})
    assert r["N"] == 500


def test_q5_q6_estimation_non_supervisee_ice(sp2016):
    r = call("pmc_estimate", {"model": "sp2016_gice_k2", "y": sp2016.Y.tolist(), "x_true": sp2016.X.tolist(), "max_iter": 15})
    assert r["algorithme"] == "ICE"
    assert r["taux_erreur_apres_estimation"] < 0.08
    assert len(r["copules_selectionnees"]) == 2 and "copulas" in r["toml"]
    assert "modèle initial" in r["avertissement"]
    assert r["marges_reestimees"] is True and r["marges_reestimees_selon"] == "TOML"


def test_marges_figees_signalees():
    s = call("pmc_simulate", {"model": "pmc_gauss_k2", "N": 500, "seed": 0})
    y = pd.read_csv(s["fichier"]).Y.tolist()
    base = {"model": "hmc_in_gauss_k2", "y": y, "max_iter": 10}

    figees = call("pmc_estimate", base)
    assert figees["marges_reestimees"] is False
    assert figees["marges_reestimees_selon"] == "défaut de pmcprg (False)"
    assert "fit_margins=true" in figees["avertissement_marges"]
    assert [m["params"] for m in figees["modele_estime"]["marges"]] == [
        {"loc": -1, "scale": 1}, {"loc": 1, "scale": 1}]

    libres = call("pmc_estimate", {**base, "fit_margins": True})
    assert libres["marges_reestimees"] is True
    assert libres["marges_reestimees_selon"] == "argument fit_margins"
    assert "avertissement_marges" not in libres
    assert libres["modele_estime"]["marges"][0]["params"]["scale"] != 1


def test_valeurs_manquantes_integrees(sp2016):
    y = sp2016.Y.tolist()[:600]
    for i in range(0, 600, 7):
        y[i] = None
    r = call("pmc_classify", {"model": "sp2016_gice_k2", "y": y})
    assert r["n_manquants"] == len(range(0, 600, 7))


def test_prevision(sp2016):
    r = call("pmc_forecast", {"model": "sp2016_gice_k2", "y": sp2016.Y.tolist()[:500], "horizon": 3})
    assert len(r["moyenne"]) == 3 and len(r["probabilites_classes"]) == 3


def test_toml_invalide_message_explicite():
    with pytest.raises(RuntimeError, match="Modèle invalide"):
        call("pmc_classify", {"model_toml": "[model]\nvariant = 'PMC'\n", "y": [0.1] * 10})


def test_citation_contient_les_doi():
    txt = read_resource(mcp, "markov://awesomepmc/citation")
    assert "10.1016/j.csda.2013.01.027" in txt and "10.1016/j.sigpro.2016.03.008" in txt


def test_classes_vraies_lues_dans_la_colonne_x_quelle_que_soit_la_casse(sp2016, tmp_path):
    """Un fichier « n,x » : les classes viennent de x, jamais de la colonne d'index n."""
    p = tmp_path / "verite.csv"
    sp2016[["n", "X"]].rename(columns={"X": "x"}).to_csv(p, index=False)
    r = call("pmc_classify", {"model": "sp2016_gice_k2", "y": sp2016.Y.tolist(), "x_path": str(p)})
    assert r["taux_erreur"] < 0.08
    sp2016[["n"]].assign(classe=sp2016.X).to_csv(p, index=False)
    with pytest.raises(RuntimeError, match="colonne « X »"):
        call("pmc_classify", {"model": "sp2016_gice_k2", "y": sp2016.Y.tolist(), "x_path": str(p)})


def test_observations_toutes_manquantes_refusees():
    """Avant le chargeur commun, y=[null]*10 donnait « 100 % classe 0 » sans alerte."""
    with pytest.raises(RuntimeError, match="moins de 5 instants"):
        call("pmc_classify", {"model": "sp2016_gice_k2", "y": [None] * 10})
