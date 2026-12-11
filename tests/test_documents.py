"""Documents de recherche : construction du corpus (LaTeX → sections) et outils doc_*."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from markov_ts import documents
from markov_ts.documents import build

TEX = r"""\documentclass{article}
\newcommand{\vx}{\mathbf{x}}
\newtheorem{prop}{Proposition}
\begin{document}
\title{Titre}\author{A. Auteur\thanks{e-mail: a@b.fr}}\maketitle
\begin{abstract}Un résumé assez long pour être conservé dans le corpus, avec la notion de contrainte AB, et encore quelques mots pour atteindre le seuil.\end{abstract}
\section{Modèle}\label{sec:m}
Le modèle vérifie la contrainte AB :
\begin{equation}\label{eq:ab} A = \Delta \Sigma^{-1} C \end{equation}
d'après \eqref{eq:ab} et \cite{pie03}. % commentaire à retirer
\begin{remarqueStephane}note interne à ne pas publier\end{remarqueStephane}
\decide{trancher plus tard}
\section{Filtre}
Le filtre exact utilise $\vx$ et la section~\ref{sec:m}. Texte suffisamment long pour dépasser le seuil minimal.
\end{document}
"""
AUX = r"\newlabel{eq:ab}{{7}{2}}" + "\n" + r"\newlabel{sec:m}{{2}{1}}"
BBL = r"\begin{thebibliography}{1}\bibitem{pie03} W. Pieczynski, Pairwise Markov chains, 2003.\end{thebibliography}"

needs_pandoc = pytest.mark.skipif(shutil.which("pandoc") is None, reason="pandoc absent")


@pytest.fixture
def corpus(tmp_path) -> Path:
    src = tmp_path / "src"
    src.mkdir()
    (src / "main.tex").write_text(TEX, encoding="utf-8")
    (src / "main.aux").write_text(AUX, encoding="utf-8")
    (src / "main.bbl").write_text(BBL, encoding="utf-8")
    out = tmp_path / "corpus"
    build.build_document({"id": "essai", "titre": "Essai", "auteurs": "A. Auteur", "statut": "Soumis, non publié.",
                          "bibliotheque": "awesometmc", "source": "src/main.tex"}, tmp_path, out)
    return out


@needs_pandoc
def test_build_sections_refs_and_privacy(corpus):
    meta = json.loads((corpus / "essai" / "index.json").read_text())
    titles = [s["titre"] for s in meta["sections"]]
    assert titles[0] == "Abstract" and "Modèle" in titles and titles[-1] == "Références"
    text = "".join(p.read_text() for p in (corpus / "essai").glob("*.md"))
    assert r"\tag{7}" in text and "(7)" in text  # équation numérotée et renvoi résolu
    assert "[1]" in text and "Pairwise Markov chains" in text  # citation numérotée, bibliographie
    for leaked in ("note interne", "trancher plus tard", "commentaire", "a@b.fr", "e-mail"):
        assert leaked not in text, leaked
    assert "\\mathbf{x}" in text  # macro développée


@needs_pandoc
def test_search_and_read(corpus):
    docs = documents.load_corpus(corpus)
    hits = documents.search(docs, "contrainte AB")["resultats"]
    assert hits and hits[0]["document"] == "essai"
    r = documents.read(docs, "essai", hits[0]["section"])
    assert r["statut"] == "Soumis, non publié." and "texte" in r and r["a_citer"].startswith("A. Auteur")
    assert documents.read(docs, "essai", "1")["section"].startswith("01-")  # numéro seul accepté
    with pytest.raises(ValueError, match="Section inconnue"):
        documents.read(docs, "essai", "zz")
    with pytest.raises(ValueError, match="Document inconnu"):
        documents.read(docs, "autre", "1")


def test_read_paginates(tmp_path):
    d = tmp_path / "long"
    d.mkdir()
    (d / "00-x.md").write_text("a" * (documents.PAGE + 10))
    (d / "index.json").write_text(json.dumps({"id": "long", "titre": "T", "auteurs": "A", "statut": "S",
                                              "sections": [{"id": "00-x", "titre": "X", "caracteres": 1}]}))
    docs = documents.load_corpus(tmp_path)
    p1 = documents.read(docs, "long", "00-x")
    assert p1["pages"] == 2 and "suite" in p1
    assert len(documents.read(docs, "long", "00-x", page=2)["texte"]) == 10


def test_no_corpus_means_no_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("MARKOV_TS_CORPUS", str(tmp_path / "vide"))
    ok, reason = documents.available()
    assert not ok and "aucun corpus" in reason


def test_statement_numbers_from_aux():
    md = ('<div id="prop:a" class="proposition">\n**Proposition 1**. *énoncé*\n</div>\n'
          '<div class="remark">\n**Remark 7**. texte\n</div>\n')
    out = build.clean(md, {"prop:a": "III.2"}, {})
    assert "**Proposition III.2**" in out  # numéro du document compilé
    assert "**Remark**" in out and "Remark 7" not in out  # numéro inconnu : retiré plutôt que faux
    plain = build.clean(md, {"prop:a": "2"}, {})
    assert "**Remark 7**" in plain  # numérotation simple : celle de pandoc est conservée


def test_extrait_centre_sur_le_mot_malgre_la_ponctuation_francaise(tmp_path):
    """« », ’ et — disparaissaient du texte replié : l'extrait était décalé et pouvait ne plus contenir le mot."""
    d = tmp_path / "fr"
    d.mkdir()
    (d / "00-x.md").write_text("« Le filtre » l’état — œuvre. " * 100 + "Le lisseur de Kalman couple. " + "x" * 600)
    (d / "index.json").write_text(json.dumps({"id": "fr", "titre": "T", "auteurs": "A", "statut": "S",
                                              "sections": [{"id": "00-x", "titre": "X", "caracteres": 1}]}))
    r = documents.search(documents.load_corpus(tmp_path), "Kalman")
    assert "Kalman" in r["resultats"][0]["extrait"]
