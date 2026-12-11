"""Serveur MCP « markov-ts » : un agent pour les chaînes de Markov cachées, couples et triplets sur séries temporelles.

Lancement : ``markov-ts`` (stdio) ou ``markov-ts --http 8765`` (streamable HTTP sur 127.0.0.1).
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import TYPE_CHECKING

from . import __version__

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

    from .backends import BackendStatus

# Claude Code passes only the first ~4 000 characters of a server's instructions to the model: everything that
# must always be seen stays in GENERAL_INSTRUCTIONS (test_core checks its length); the details (per-library
# routing, figures, comparisons) follow it and are also served as the resource markov://consignes.
GENERAL_INSTRUCTIONS = """\
[markov-ts — read first, whatever the language of the question] This server answers questions about hidden,
pairwise and triplet Markov chains, the libraries pmmforecast, awesomePKF, awesomePMC, awesomeTMC and the
authors' papers. For any such question, in any language: (1) use THIS server's tools and resources, never the
web, the local disk or a cloned repository. This includes questions that only name a topic: pairwise ("couple")
Kalman filters or smoothers, triplet or jump Markov systems, the authors' manuscripts (IEEE TSP letter or
paper → pkf_reproduce_tsp, IEEE SPL letter on six smoothers → pkf_reproduce_spl, IEEE TAC → tmc_reproduce_tac).
If the tools are not loaded yet, load them by name or prefix (pmm_, pkf_, pmc_, tmc_, doc_search, doc_read):
their descriptions are in French. (2) Answer in the language of the question. (3) Insert every figure a tool
returns with ![caption](path) in your final answer. Detailed rules: below, and resource markov://consignes.

Règles impératives (agent « markov-ts », travaux de W. Pieczynski, S. Derrode et coll.) :
0. LANGUE : réponds dans la langue de la question, même si outils et résultats sont en français ; traduis les
   champs et mots français des résultats (moyenne → mean…) ; garde sigles et noms d'outils, de modèles.
1. OUTILS D'ABORD : aucun résultat numérique « de tête » : tout chiffre vient d'un outil. Pour reproduire un
   article, appelle son outil *_reproduce_* puis doc_read pour comparer au manuscrit.
2. Rappelle les hypothèses du modèle utilisé quand tu conclus.
3. Cite la source (champs « article »/« source », ressources markov://<bibliothèque>/citation,
   markov://ecosysteme) et donne toujours le DOI quand il existe ; distingue DOI d'article et DOI logiciel.
4. Choix de la bibliothèque : prévoir une série réelle continue → pmmforecast (pmm_fit puis pmm_forecast) ;
   classer en états discrets → awesomePMC ; systèmes multivariés ou non linéaires → awesomePKF ; changements
   de régime d'un état continu → awesomeTMC. Hors champ : dis-le et oriente vers la bonne bibliothèque.
5. Pas de conseil financier ni de diagnostic médical : tu fournis une analyse statistique. Face à une décision
   d'investissement, écris explicitement que ta réponse n'est pas un conseil financier.
6. Si une référence, un théorème ou un résultat ne figure pas dans les ressources, dis que tu ne le trouves pas.
   Ne présente jamais une récursion intégrale ou une approximation comme une « formule fermée » : dans le cas
   non linéaire général, filtre et lisseur optimaux n'en ont pas, et EPKF, UPKF, PPF… sont des approximations.
7. Figures : insère TOUJOURS chaque « figure » par ![légende](chemin) ; ouvrir le PNG ne la montre pas.
8. Comparaisons sur données simulées : appuie-toi sur la moyenne ET l'écart-type entre graines ; un écart plus
   petit que l'écart-type ne distingue pas deux méthodes.
"""

DETAILED_RULES = """\
Consignes détaillées :
- Langue : ne recopie jamais les noms de champs français des résultats (moyenne, ecart_type, graines, abandons,
  resultats…) : écris « mean », « standard deviation », « seeds », « aborts »… Traduis les « lecture » et notes.
- Bibliographie (qui a introduit, quoi citer, référence exacte) : lis d'abord markov://ecosysteme et les
  ressources markov://<bibliothèque>/citation, qui suffisent le plus souvent ; ne fouille les documents que si
  elles ne répondent pas.
- awesomePMC : son pmc_forecast ne s'emploie que sur un modèle à classes. Hors du champ des bibliothèques
  actives, oriente quand même vers la bonne bibliothèque de l'écosystème (awesomePKF : couples gaussiennes
  multivariées, linéaires et non linéaires ; awesomePMC : copules et états discrets ; awesomeTMC : systèmes à
  sauts), même si elle n'est pas installée ici.
- Pour expliquer une notion (contrainte, algorithme, modèle), appuie-toi sur les ressources
  markov://<bibliothèque>/readme et les champs « hypotheses » des outils ; n'invente pas de mécanisme.
- Figures : seule la ligne ![légende courte](chemin) affiche la figure à l'utilisateur. Dis en une phrase ce
  qu'elle représente, d'après « figure_legende » (traduite). Ne décris ce qu'on y voit (allure, écarts,
  tendances) que si l'outil t'a transmis l'image ; sinon appuie-toi sur les chiffres.
- Comparaisons (outils *_compare_filters, pkf_smooth_nonlinear) : appuie une recommandation sur la moyenne ET
  l'écart-type entre graines (n_seeds ≥ 5, le défaut) et sur « meilleur_sur_graines ». Si l'écart entre deux
  méthodes est plus petit que l'écart-type, dis qu'elles ne se distinguent pas. Avec une seule graine,
  présente le classement comme indicatif. Signale les graines écartées et les échecs.
"""

LIBRARIES = {
    "pmmforecast": ("Chaîne couple gaussienne 1D (PMM)", "pypi.org/project/pmmforecast"),
    "awesomepkf": ("Chaînes couples gaussiennes multivariées, linéaires et non linéaires", "pypi.org/project/awesomepkf"),
    "awesomepmc": ("PMC et HMC à copules, états discrets", "pypi.org/project/awesomepmc"),
    "awesometmc": ("Chaînes triplets, systèmes gaussiens à sauts", "pypi.org/project/awesometmc"),
}


def _ecosystem(statuses: list[BackendStatus]) -> str:
    by_dist = {s.distribution: s for s in statuses}
    lines = [
        "# Écosystème Markov",
        "",
        "| Bibliothèque | Modèle | Où la trouver | Dans cet agent |",
        "|---|---|---|---|",
    ]
    for dist, (model, where) in LIBRARIES.items():
        s = by_dist.get(dist)
        if s is None:
            state = "pas encore de backend"
        elif s.available:
            state = "**active**"
        else:
            disabled = s.reason.startswith("désactivée")
            hint = f" (`pip install \"markov-ts[{s.extra}]\"`)" if s.extra and not disabled else ""
            state = f"inactive — {s.reason}{hint}"
        lines.append(f"| {dist} | {model} | {where} | {state} |")
    lines += [
        "",
        "Lignée : W. Pieczynski, Pairwise Markov chains, IEEE TPAMI 25(5), 2003, doi:10.1109/TPAMI.2003.1195998.",
    ]
    return "\n".join(lines)


def build_server() -> MCPServer:
    from mcp.server.mcpserver import MCPServer

    from . import documents
    from .backends import discover
    from .tooling import compact_tool_schemas

    statuses = discover()
    active = [s for s in statuses if s.available]
    instructions = DETAILED_RULES
    if active:
        instructions += "\nBibliothèques actives : " + ", ".join(s.name for s in active) + "\n\n"
        instructions += "\n".join(s.module.INSTRUCTIONS for s in active)
    else:
        instructions += (
            "\nAucune bibliothèque n'est active (non installée ou exclue par MARKOV_TS_BACKENDS) : "
            "seule la ressource markov://ecosysteme est disponible.\n"
        )
    has_docs, _ = documents.available()
    if has_docs:
        instructions += "\n" + documents.INSTRUCTIONS
    detailed = instructions
    instructions = GENERAL_INSTRUCTIONS + "\n" + detailed

    server = MCPServer(
        name="markov-ts",
        title="markov-ts — chaînes de Markov cachées, couples et triplets pour les séries temporelles",
        instructions=instructions,
        version=__version__,
    )

    @server.resource("markov://ecosysteme", title="Écosystème Markov", mime_type="text/markdown")
    def res_ecosystem() -> str:
        """Les bibliothèques de l'écosystème, leur champ et leur état dans cet agent."""
        return _ecosystem(statuses)

    @server.resource("markov://consignes", title="Consignes détaillées de l'agent", mime_type="text/markdown")
    def res_rules() -> str:
        """Les consignes détaillées : routage par bibliothèque, figures, comparaisons, documents."""
        return detailed

    for s in active:
        s.module.register(server)
    if has_docs:
        documents.register(server)
    compact_tool_schemas(server)
    return server


_server: MCPServer | None = None


def __getattr__(name: str):
    """``markov_ts.server.mcp`` : le serveur, construit au premier accès (``--version`` n'importe pas le SDK MCP)."""
    global _server
    if name == "mcp":
        if _server is None:
            _server = build_server()
        return _server
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Serveur MCP markov-ts (chaînes de Markov cachées, couples et triplets)")
    parser.add_argument("--http", type=int, metavar="PORT", help="servir en streamable HTTP sur ce port (sinon stdio)")
    parser.add_argument("--version", action="version", version=f"markov-ts {__version__}")
    parser.add_argument("--status", action="store_true", help="afficher les bibliothèques détectées et quitter")
    args = parser.parse_args()
    if args.status:
        from . import documents
        from .backends import discover

        for s in discover():
            print(f"{s.name:12s} {'active' if s.available else 'inactive'}  {s.reason}")
        ok, reason = documents.available()
        print(f"{'documents':12s} {'active' if ok else 'inactive'}  {reason or ', '.join(documents.load_corpus())}")
        return
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    mcp = __getattr__("mcp")
    if args.http:
        mcp.run("streamable-http", host="127.0.0.1", port=args.http)
    else:
        mcp.run("stdio")


if __name__ == "__main__":
    main()
