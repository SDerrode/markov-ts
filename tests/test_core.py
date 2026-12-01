"""Tests du cœur du serveur : ils tournent sans aucune bibliothèque Markov installée."""

from __future__ import annotations

import anyio
import numpy as np
import pytest
from mcp import Client

from markov_mcp.backends import discover
from markov_mcp.common import finish, load_series
from markov_mcp.server import GENERAL_INSTRUCTIONS, build_server


def test_le_serveur_demarre_et_expose_l_ecosysteme():
    server = build_server()

    async def run():
        async with Client(server) as c:
            res = {str(r.uri) for r in (await c.list_resources()).resources}
            eco = await c.read_resource("markov://ecosysteme")
            return res, eco.contents[0].text

    res, eco = anyio.run(run)
    assert "markov://ecosysteme" in res
    for lib in ("pmmforecast", "awesomepkf", "awesomepmc", "awesometmc"):
        assert lib in eco


def test_seuls_les_backends_disponibles_sont_actives():
    server = build_server()

    async def run():
        async with Client(server) as c:
            return {t.name for t in (await c.list_tools()).tools}

    tools = anyio.run(run)
    for s in discover():
        prefix = {"pmmforecast": "pmm_", "awesomepkf": "pkf_", "awesomepmc": "pmc_", "awesometmc": "tmc_"}[s.name]
        assert any(t.startswith(prefix) for t in tools) == s.available, s


def test_instructions_generales_contiennent_les_garde_fous():
    for mot in ("de tête", "conseil financier", "awesomePMC", "ne le trouves pas", "Cite la source"):
        assert mot in GENERAL_INSTRUCTIONS


def test_load_series_liste_et_valeurs_manquantes():
    arr = load_series([1.0, None, 3.0, 4.0, 5.0, 6.0])
    assert np.isnan(arr[1]) and arr.size == 6


def test_load_series_csv(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("t,val\n" + "\n".join(f"{i},{i * 0.5}" for i in range(10)))
    assert load_series(path=str(p), column="val")[3] == 1.5


def test_load_series_refuse_deux_sources():
    with pytest.raises(ValueError, match="pas les deux"):
        load_series([1.0] * 5, path="x.csv")


def test_finish_filtre_selon_le_tuple():


    class _Col:
        def notes(self):
            return ["A is ill-conditioned (cond=inf) for tuple (0, 0, 0.0958569, 0, 0)",
                    "BBt nearly singular (det=1e-13) for tuple (0.5, 0.3, 0.1, 0.4, 0.2)",
                    "Y-only MLE did not converge: max iter"]

    r = finish({}, _Col(), [(0.5, 0.3, 0.1, 0.4, 0.2)])
    assert r["avertissements_bibliotheque"] == [
        "BBt nearly singular (det=1e-13) for tuple (0.5, 0.3, 0.1, 0.4, 0.2)",
        "Y-only MLE did not converge: max iter",
    ]


