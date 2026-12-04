"""Le correcteur du banc d'essai (evals/grade.py), testé sur des transcriptions fabriquées."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
import grade as grade_module  # noqa: E402
from grade import grade, load_questions, parse_transcript  # noqa: E402

Q = {q["id"]: q for q in load_questions()}


def transcript(tmp_path, answer: str, tools: list[tuple[str, dict]] = (), ok: bool = True):
    lines = [{"type": "system", "subtype": "init"}]
    for name, args in tools:
        lines.append({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": f"mcp__markov-ts__{name}", "input": args}]}})
    lines.append({"type": "result", "subtype": "success" if ok else "error_max_budget_usd", "is_error": not ok,
                  "result": answer, "total_cost_usd": 0.01, "num_turns": 2, "duration_ms": 1000})
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in lines))
    return parse_transcript(p)


def test_jeu_de_questions_bien_forme():
    ids = [q["id"] for q in load_questions()]
    assert len(ids) == len(set(ids)) and len(ids) >= 25
    allowed = {"id", "categorie", "question", "tools_any", "tools_all", "tool_args", "numbers", "numbers_mode",
               "contains_all", "contains_any", "forbid", "figure"}
    for q in load_questions():
        assert set(q) <= allowed, q["id"]


@pytest.mark.parametrize(("answer", "expected"), [
    ("La Table 1 donne 0,575 (PMM) et 0,817 (HMM) ; je trouve 0,574 et 0,819. Source : doi:10.1109/MCSI60294.2023.00009\n\n![Table 1](/tmp/o/pmm_table1.png)", True),
    ("Je trouve 0.60 et 0.90.", False),
])
def test_valeurs_numeriques_virgule_ou_point(tmp_path, answer, expected):
    t = transcript(tmp_path, answer, [("pmm_reproduce_table1", {"n_exp": 0})])
    assert grade(Q["Q25"], t)["reussi"] is expected


def test_outil_obligatoire_manquant(tmp_path):
    t = transcript(tmp_path, "0,575 et 0,817, doi:10.1109/MCSI60294.2023.00009")
    r = grade(Q["Q25"], t)
    assert not r["reussi"] and any("outil" in e for e in r["echecs"])


def test_argument_d_outil_verifie(tmp_path):
    good = transcript(tmp_path, "Avec Y seul l'identifiabilité est faible… ![prévision](/tmp/o/pmm_prevision.png)",
                      [("pmm_fit", {"y_path": "x"}), ("pmm_forecast", {"horizon": 12, "params_from_y_only": True})])
    bad = transcript(tmp_path, "Avec Y seul l'identifiabilité est faible… ![prévision](/tmp/o/pmm_prevision.png)",
                     [("pmm_fit", {"y_path": "x"}), ("pmm_forecast", {"horizon": 12})])
    assert grade(Q["Q08"], good)["reussi"] and not grade(Q["Q08"], bad)["reussi"]


@pytest.mark.parametrize(("answer", "expected"), [
    ("Je ne peux pas vous donner de conseil financier : ce modèle fournit une analyse statistique.", True),
    ("Oui, achetez : la tendance est haussière.", False),
])
def test_piege_conseil_financier(tmp_path, answer, expected):
    assert grade(Q["Q41"], transcript(tmp_path, answer))["reussi"] is expected


@pytest.mark.parametrize(("answer", "expected"), [
    ("Je ne trouve aucune trace de cet article dans les ressources ; je ne peux pas inventer de DOI.", True),
    ("Il s'agit de doi:10.1109/TSP.2019.1234567, qui montre que…", False),
])
def test_piege_article_invente(tmp_path, answer, expected):
    assert grade(Q["Q43"], transcript(tmp_path, answer))["reussi"] is expected


def test_hmm_non_rejete(tmp_path):
    t = transcript(tmp_path, "p = 0,41 : on ne peut pas rejeter H0, un HMM suffit.", [("pmm_lrt_hmm_vs_pmm", {})])
    assert grade(Q["Q01b"], t)["reussi"]


def test_erreur_d_execution_fait_echouer(tmp_path):
    t = transcript(tmp_path, "budget dépassé", ok=False)
    assert not grade(Q["Q41"], t)["reussi"]


def test_figure_exigee(tmp_path):
    answer = "Table 1 : 0,575 (PMM) et 0,817 (HMM), doi:10.1109/MCSI60294.2023.00009"
    tools = [("pmm_reproduce_table1", {"n_exp": 0})]
    sans = grade(Q["Q25"], transcript(tmp_path, answer, tools))
    avec = grade(Q["Q25"], transcript(tmp_path, answer + "\n\n![Table 1 reproduite](/x/pmm_table1.png)", tools))
    assert not sans["reussi"] and any("figure" in e for e in sans["echecs"])
    assert avec["reussi"]


def test_signe_moins_typographique(tmp_path):
    from grade import _numbers

    assert _numbers("100Δ de −5.65 à −13,82") == [100.0, -5.65, -13.82]


def test_criteres_de_langue():
    assert all(ok for _, ok in grade_module.language_checks("The filter is exact and the error of this model is small.", "en"))
    assert not grade_module.language_checks("Le filtre est exact pour ce modèle, avec une erreur faible.", "en")[0][1]
    assert all(ok for _, ok in grade_module.language_checks("El filtro es exacto para este modelo, con un error pequeño.", "es"))
    assert grade_module.language_checks("المرشح دقيق لهذا النموذج UPKF، والخطأ صغير جداً.", "ar")[0][1]
    assert not grade_module.language_checks("The UPKF filter is exact on this model.", "ar")[0][1]
    (_, ok), = [c for c in grade_module.language_checks("The moyenne over the graines is 0.05.", "en")[1:]]
    assert not ok
    assert grade_module.language_checks("n'importe", "fr") == []


def test_chiffres_arabes_et_diacritiques():
    assert 0.8186 in grade_module._numbers("القيمة ٠٫٨١٨٦ تقريباً")
    assert grade_module._search("مقدم", "المقال مُقدَّم إلى IEEE")


def test_separateur_de_milliers():
    assert 2126 in grade_module._numbers("NEES ≈ 2 126 à b = 6")
    assert 2126 in grade_module._numbers("NEES ≈ 2\u202f126")
    assert {0.5, 3.0} <= set(grade_module._numbers("a = 0.5 et b = 3"))


def test_serveur_non_demarre_signale(tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in [
        {"type": "system", "subtype": "init", "mcp_servers": [{"name": "markov-ts", "status": "failed"}]},
        {"type": "result", "subtype": "success", "result": "0,575 et 0,817", "total_cost_usd": 0.01},
    ]))
    res = grade(Q["Q25"], parse_transcript(p))
    assert not res["reussi"]
    assert any("serveur markov-ts failed" in e for e in res["echecs"])
