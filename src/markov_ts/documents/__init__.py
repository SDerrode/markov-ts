"""Documents de recherche lisibles par l'agent : manuscrits soumis et rapports, découpés en sections.

Le corpus est construit localement (``python -m markov_ts.documents.build``) dans ``$MARKOV_TS_CORPUS`` ou, par
défaut, dans le dossier ``corpus/`` du dépôt. Il n'est pas versionné : sans corpus, ces outils n'existent pas.
"""

from __future__ import annotations

import functools
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import Field

from ..tooling import explain

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

PAGE = 15_000  # caractères renvoyés par appel de doc_read (au-delà : paramètre « page »)

INSTRUCTIONS = """\
[Documents — outils doc_*] Manuscrits et rapports des auteurs, en texte intégral, découpés en sections.
- Pour une question de théorie (définition, hypothèse, théorème, preuve, condition d'exactitude, équivalence
  d'algorithmes), cherche d'abord avec doc_search, puis lis la section avec doc_read ; appuie ta réponse sur ce
  texte, en citant le document et la section (et le numéro d'équation ou de proposition).
- Donne toujours le statut du document (champ « statut ») : un manuscrit soumis n'est pas publié, ne le
  présente jamais comme accepté ou paru, et ne lui invente pas de DOI.
- Reproduis les formules telles qu'elles sont écrites ; si le document ne traite pas la question, dis-le.
- Vocabulaire : la « contrainte AB » d'awesomeTMC est, dans le manuscrit tac-cgomsm2, la paire de contraintes
  matricielles par régime qui définit les CGOMSM2 (cherche « CGOMSM2 », « constraints », « exact filtering »).
  Les documents sont en anglais (tac-cgomsm2) ou en français (rapport-lissage-lineaire) : cherche dans leur langue.
"""


@dataclass
class Document:
    id: str
    meta: dict[str, Any]
    folder: Path

    def section_path(self, sid: str) -> Path:
        ids = {s["id"] for s in self.meta["sections"]}
        if sid not in ids:
            # tolère le seul numéro (« 04 » ou « 4 »)
            match = [s for s in ids if s.split("-")[0].lstrip("0") == sid.lstrip("0")]
            if len(match) != 1:
                raise ValueError(f"Section inconnue : {sid!r}. Sections de {self.id} : {sorted(ids)}")
            sid = match[0]
        return self.folder / f"{sid}.md"


def corpus_dir() -> Path:
    env = os.environ.get("MARKOV_TS_CORPUS")
    return Path(env).expanduser() if env else Path(__file__).resolve().parents[3] / "corpus"


def load_corpus(folder: Path | None = None) -> dict[str, Document]:
    folder = folder or corpus_dir()
    docs = {}
    if folder.is_dir():
        for index in sorted(folder.glob("*/index.json")):
            meta = json.loads(index.read_text(encoding="utf-8"))
            docs[meta["id"]] = Document(meta["id"], meta, index.parent)
    return docs


def available() -> tuple[bool, str]:
    docs = load_corpus()
    if not docs:
        return False, f"aucun corpus dans {corpus_dir()} (python -m markov_ts.documents.build)"
    return True, ""


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def _fold_aligned(text: str) -> str:
    """Comme _fold, mais caractère par caractère, en gardant la longueur : les positions trouvées dans le texte
    replié valent dans le texte original (« », ’, — disparaissent dans _fold, et décaleraient l'extrait)."""
    return "".join(map(_fold_char, text))


@functools.cache
def _fold_char(c: str) -> str:
    return _fold(c)[:1] or " "


def _header(doc: Document) -> dict[str, Any]:
    m = doc.meta
    return {"document": doc.id, "titre": m["titre"], "auteurs": m["auteurs"], "statut": m["statut"]}


def list_documents(docs: dict[str, Document]) -> dict[str, Any]:
    return {
        "documents": [
            _header(d) | {"bibliotheque": d.meta.get("bibliotheque"),
                          "sections": [{"id": s["id"], "titre": s["titre"]} for s in d.meta["sections"]]}
            for d in docs.values()
        ],
        "usage": "doc_search pour trouver le passage, doc_read(document, section) pour le lire.",
    }


def search(docs: dict[str, Document], query: str, document: str | None = None, max_results: int = 6) -> dict[str, Any]:
    terms = [t for t in re.findall(r"\w+", _fold(query)) if len(t) > 1]
    if not terms:
        raise ValueError("Requête vide.")
    hits = []
    for d in docs.values():
        if document and d.id != document:
            continue
        for s in d.meta["sections"]:
            if s["id"].endswith("references"):
                continue
            text = (d.folder / f"{s['id']}.md").read_text(encoding="utf-8")
            low = _fold_aligned(text)
            # mots courts (« ab », « kf ») : mot entier ; sinon préfixe de mot (pluriels, flexions)
            counts = {t: len(re.findall(rf"\b{re.escape(t)}\b" if len(t) <= 3 else rf"\b{re.escape(t)}", low)) for t in terms}
            if not any(counts.values()):
                continue
            # toutes les notions présentes comptent plus que la répétition d'une seule
            score = sum(1 + min(c, 20) / 4 for c in counts.values() if c) + 3 * sum(t in _fold(s["titre"]) for t in terms)
            pos = min((m.start() for t in terms if counts[t] for m in [re.search(rf"\b{re.escape(t)}", low)] if m), default=0)
            snippet = re.sub(r"\s+", " ", text[max(0, pos - 150): pos + 350]).strip()
            hits.append({"document": d.id, "section": s["id"], "titre": s["titre"], "score": round(score, 2),
                         "extrait": "…" + snippet + "…"})
    hits.sort(key=lambda h: -h["score"])
    return {"requete": query, "resultats": hits[:max_results],
            "note": "Recherche par mots-clés (accents ignorés). Lire la section avec doc_read avant de répondre."}


def read(docs: dict[str, Document], document: str, section: str, page: int = 1) -> dict[str, Any]:
    if document not in docs:
        raise ValueError(f"Document inconnu : {document!r}. Documents : {sorted(docs)}")
    d = docs[document]
    text = d.section_path(section).read_text(encoding="utf-8")
    n_pages = max(1, -(-len(text) // PAGE))
    if not 1 <= page <= n_pages:
        raise ValueError(f"page doit être entre 1 et {n_pages}.")
    chunk = text[(page - 1) * PAGE: page * PAGE]
    res = _header(d) | {"section": d.section_path(section).stem, "page": page, "pages": n_pages, "texte": chunk}
    if page < n_pages:
        res["suite"] = f"doc_read(document={document!r}, section={res['section']!r}, page={page + 1})"
    res["a_citer"] = f"{d.meta['auteurs']}. {d.meta['titre']}. {d.meta['statut']}"
    return res


def register(mcp: MCPServer) -> None:
    docs = load_corpus()

    @mcp.tool(title="Documents de recherche disponibles")
    @explain
    def doc_list() -> dict[str, Any]:
        """Liste les manuscrits et rapports lisibles (titre, auteurs, statut de publication) et leurs sections."""
        return list_documents(docs)

    @mcp.tool(title="Chercher dans les documents")
    @explain
    def doc_search(
        query: Annotated[str, Field(description="Mots-clés (français ou anglais, selon la langue du document).")],
        document: Annotated[str | None, Field(description="Limiter à un document (identifiant de doc_list).")] = None,
        max_results: Annotated[int, Field(ge=1, le=20)] = 6,
    ) -> dict[str, Any]:
        """Trouve les sections des manuscrits et rapports qui traitent d'une notion, avec un extrait."""
        return search(docs, query, document, max_results)

    @mcp.tool(title="Lire une section")
    @explain
    def doc_read(
        document: str,
        section: Annotated[str, Field(description="Identifiant de section (ex. « 04-markov-distribution… ») ou son numéro.")],
        page: Annotated[int, Field(ge=1)] = 1,
    ) -> dict[str, Any]:
        """Texte intégral d'une section (Markdown, formules en LaTeX, équations numérotées comme dans le document)."""
        return read(docs, document, section, page)

    @mcp.resource("markov://documents", title="Documents de recherche", mime_type="application/json")
    def res_documents() -> str:
        """Liste des manuscrits et rapports lisibles, avec leur statut et leurs sections."""
        return json.dumps(list_documents(docs), ensure_ascii=False, indent=2)
