"""Tests du cœur du serveur : ils tournent sans aucune bibliothèque Markov installée."""

from __future__ import annotations

import anyio
import numpy as np
import pytest
from mcp import Client

from markov_ts.backends import discover
from markov_ts.common import finish, load_series
from markov_ts.server import GENERAL_INSTRUCTIONS, build_server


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




def test_load_series_csv_une_seule_colonne(tmp_path):
    """Régression (campagne d'évaluation du 2026-12-01) : un CSV à une colonne de nombres était mal découpé."""
    p = tmp_path / "s.csv"
    p.write_text("y\n" + "\n".join(f"{v:.6f}" for v in [0.12, -13.4, 1.5, -0.28, 17.3, 8.6, -1.3]))
    arr = load_series(path=str(p), column="y")
    assert arr.size == 7 and arr[1] == -13.4


def test_load_series_point_virgule_et_tabulation(tmp_path):
    for sep in (";", "\t"):
        p = tmp_path / "s.csv"
        p.write_text(f"t{sep}val\n" + "\n".join(f"{i}{sep}{i * 0.5}" for i in range(8)))
        assert load_series(path=str(p), column="val")[3] == 1.5


def test_load_series_colonne_absente_message_explicite(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("t,val\n" + "\n".join(f"{i},{i}" for i in range(8)))
    with pytest.raises(ValueError, match="colonnes : \\['t', 'val'\\]"):
        load_series(path=str(p), column="y")


def test_summarize_seeds_moyenne_victoires_echecs():
    from markov_ts.common import summarize_seeds

    runs = [
        [{"m": "a", "mse": 1.0, "t": 1.0}, {"m": "b", "mse": 2.0, "t": 3.0}, {"m": "o", "mse": 0.1}],
        [{"m": "a", "mse": 3.0, "t": 1.0}, {"m": "b", "mse": 2.0, "t": 3.0}, {"m": "o", "mse": 0.1}],
        [{"m": "a", "mse": 2.0, "t": 1.0}, {"m": "b", "echec": "Err: x"}, {"m": "o", "mse": 0.1}],
    ]
    rows = {r["m"]: r for r in summarize_seeds(runs, "m", "mse", mean_keys=("t",), not_competing=("o",))}
    assert rows["a"]["mse"] == 2.0 and rows["a"]["mse_par_graine"] == [1.0, 3.0, 2.0]
    assert rows["a"]["meilleur_sur_graines"] == "2 / 3" and rows["b"]["meilleur_sur_graines"] == "1 / 3"
    assert "meilleur_sur_graines" not in rows["o"]  # borne (oracle) : hors classement
    assert rows["b"]["echecs_partiels"].startswith("1 graine(s) sur 3") and rows["b"]["mse"] == 2.0
    single = summarize_seeds(runs[:1], "m", "mse", mean_keys=("t",))
    assert single[0] == {"m": "a", "mse": 1.0, "t": 1.0}  # une graine : ligne simple, sans champs de dispersion
    none = {r["m"]: r for r in summarize_seeds(runs, "m", "mse", count_wins=False)}
    assert all("meilleur_sur_graines" not in r for r in none.values())


def test_seeds_list_bornes():
    from markov_ts.common import seeds_list

    assert seeds_list(3, 4) == [3, 4, 5, 6]
    with pytest.raises(ValueError):
        seeds_list(0, 0)


def test_instructions_generales_tiennent_dans_la_limite_de_claude_code():
    # Claude Code ne transmet au modèle que les ~4 000 premiers caractères des instructions d'un serveur.
    assert len(GENERAL_INSTRUCTIONS) <= 3800
    assert build_server().instructions.startswith(GENERAL_INSTRUCTIONS)


def test_ressource_consignes_detaillees():
    async def run():
        async with Client(build_server()) as c:
            uris = {str(r.uri) for r in (await c.list_resources()).resources}
            texte = (await c.read_resource("markov://consignes")).contents[0].text
            return uris, texte

    uris, texte = anyio.run(run)
    assert "markov://consignes" in uris and "Figures" in texte


def test_markov_ts_backends_restreint_les_bibliotheques(monkeypatch, capsys):
    monkeypatch.setenv("MARKOV_TS_BACKENDS", "pmm, AwesomeTMC inconnue")
    statuses = {s.name: s for s in discover()}
    for name in ("awesomepkf", "awesomepmc"):
        assert not statuses[name].available
        assert "MARKOV_TS_BACKENDS" in statuses[name].reason
    for name in ("pmmforecast", "awesometmc"):
        assert "MARKOV_TS_BACKENDS" not in statuses[name].reason
    assert "inconnue" in capsys.readouterr().err

    async def run():
        async with Client(build_server()) as c:
            tools = {t.name for t in (await c.list_tools()).tools}
            eco = (await c.read_resource("markov://ecosysteme")).contents[0].text
            return tools, eco

    tools, eco = anyio.run(run)
    assert not any(t.startswith(("pkf_", "pmc_")) for t in tools)
    assert "désactivée par MARKOV_TS_BACKENDS" in eco


def test_markov_ts_backends_vide_active_tout(monkeypatch):
    monkeypatch.setenv("MARKOV_TS_BACKENDS", " ")
    assert all("MARKOV_TS_BACKENDS" not in s.reason for s in discover())


def test_prompts_guides_des_bibliotheques_actives():
    async def run():
        async with Client(build_server()) as c:
            prompts = {p.name: p for p in (await c.list_prompts()).prompts}
            texts = {}
            for name, arg in (("pkf_choisir_filtre", "description_probleme"), ("pmc_classer_serie", "description_donnees"),
                              ("tmc_choisir_filtre", "description_systeme")):
                if name in prompts:
                    res = await c.get_prompt(name, {arg: "une série de test"})
                    texts[name] = res.messages[0].content.text
            return prompts, texts

    prompts, texts = anyio.run(run)
    expected = {
        "awesomepkf": {"pkf_choisir_filtre", "pkf_reproduire_tsp", "pkf_reproduire_spl"},
        "awesomepmc": {"pmc_classer_serie"},
        "awesometmc": {"tmc_choisir_filtre", "tmc_reproduire_tac"},
    }
    for s in discover():
        if s.name in expected:
            assert (expected[s.name] <= set(prompts)) == s.available, s.name
    for text in texts.values():
        assert "une série de test" in text


def test_les_metadonnees_suivent_la_version():
    import json
    import re
    from pathlib import Path

    from markov_ts import __version__

    root = Path(__file__).resolve().parents[1]
    server = json.loads((root / "server.json").read_text(encoding="utf-8"))
    assert server["version"] == __version__
    assert all(p["version"] == __version__ for p in server["packages"])
    codemeta = json.loads((root / "codemeta.json").read_text(encoding="utf-8"))
    assert codemeta["version"] == codemeta["softwareVersion"] == __version__
    cff = (root / "CITATION.cff").read_text(encoding="utf-8")
    assert re.search(rf'^version: "{re.escape(__version__)}"$', cff, re.M)


def test_explain_transmet_le_message_de_toute_erreur():
    """Toute erreur atteint l'agent avec son message (sinon le SDK MCP ne renvoie que « Error executing tool »)."""
    from mcp.server.mcpserver.exceptions import ToolError

    from markov_ts.tooling import explain

    @explain
    def lit(chemin):
        return open(chemin)

    with pytest.raises(ToolError, match=r"^FileNotFoundError: .*introuvable\.csv"):
        lit("/nulle/part/introuvable.csv")

    @explain
    def invalide():
        raise ValueError("n_seeds doit être entre 1 et 50.")

    with pytest.raises(ToolError, match=r"^n_seeds doit"):
        invalide()


def test_load_series_npy_mal_forme_refuse(tmp_path):
    """Un .npy à 3 dimensions n'est plus aplati en silence ; une colonne hors bornes donne un message clair."""
    import numpy as np

    from markov_ts.common import load_series

    p = tmp_path / "a.npy"
    np.save(p, np.zeros((4, 5, 2)))
    with pytest.raises(ValueError, match="3 dimensions"):
        load_series(path=str(p))
    np.save(p, np.arange(40.0).reshape(20, 2))
    assert load_series(path=str(p), column=1)[0] == 1.0
    with pytest.raises(ValueError, match="colonne 5 inexistante"):
        load_series(path=str(p), column=5)
    with pytest.raises(ValueError, match="pas de noms de colonnes"):
        load_series(path=str(p), column="y")


def test_load_observations_colonnes_y_et_controles(tmp_path):
    """Chargeur commun de pmc, tmc et pkf_backaction_test : colonnes y/Y/y1…, mêmes contrôles que load_series."""
    import numpy as np

    from markov_ts.common import load_observations

    p = tmp_path / "obs.csv"
    p.write_text("year,y\n" + "".join(f"{2000 + i},{i / 10}\n" for i in range(10)))
    Y = load_observations(None, str(p), 1)
    assert Y.shape == (10, 1) and Y[3, 0] == 0.3  # « year » n'est pas une colonne d'observation
    p.write_text("n;Y1;Y2\n" + "".join(f"{i};{i};{-i}\n" for i in range(6)))
    assert load_observations(None, str(p), 2).shape == (6, 2)
    assert load_observations([[1, 2], [3, None], [5, 6], [7, 8], [9, 10]], None, 2).shape == (5, 2)
    assert load_observations([[0.1, 0.2, 0.3, 0.4, 0.5]], None, 1).shape == (5, 1)
    with pytest.raises(ValueError, match="fichier introuvable"):
        load_observations(None, str(tmp_path / "absent.csv"), 1)
    with pytest.raises(ValueError, match="moins de 5 instants"):
        load_observations([None] * 10, None, 1)
    with pytest.raises(ValueError, match="infinies"):
        load_observations([1, 2, 3, 4, float("inf")], None, 1)
    with pytest.raises(ValueError, match="2 composante"):
        load_observations([[1, 2]] * 5, None, 1)
    np.save(tmp_path / "o.npy", np.zeros((6, 2, 2)))
    with pytest.raises(ValueError, match="3 dimensions"):
        load_observations(None, str(tmp_path / "o.npy"), 2)


def test_series_trop_longues_refusees(monkeypatch):
    """Une série démesurée est refusée avant tout calcul, dans les deux chargeurs."""
    from markov_ts import common

    monkeypatch.setattr(common, "MAX_LEN", 10)
    with pytest.raises(ValueError, match="maximum de 10"):
        common.load_series(list(range(11)))
    with pytest.raises(ValueError, match="maximum de 10"):
        common.load_observations(list(range(11)), None, 1)
    assert common.load_series(list(range(10))).size == 10


def test_demarrage_sans_importer_les_bibliotheques():
    """Les bibliothèques (≈ 1,4 s d'import) ne sont importées qu'au premier appel d'outil ; --version n'importe
    même pas le SDK MCP."""
    import subprocess
    import sys

    code = ("import sys; from markov_ts import server; assert 'mcp' not in sys.modules; server.build_server(); "
            "libs = {'pmmforecast', 'awesomepkf', 'pmcprg', 'awesometmc'}; "
            "print(sorted({m.split('.')[0] for m in sys.modules} & libs))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"
