"""Backends : une bibliothèque Markov = un module qui sait dire s'il est disponible et s'enregistrer.

Chaque backend expose :
- ``NAME``, ``DISTRIBUTION`` (nom PyPI), ``EXTRA`` (extra pip de markov-ts), ``SUMMARY`` ;
- ``available() -> tuple[bool, str]`` : disponibilité, et raison sinon ;
- ``register(mcp)`` : déclare ses outils, ressources et prompts.

Les bibliothèques sont des dépendances optionnelles : le serveur n'active que celles qui sont installées.
La variable d'environnement ``MARKOV_TS_BACKENDS`` restreint en plus la liste : noms d'extras (``pmm``, ``pkf``,
``pmc``, ``tmc``) ou de bibliothèques (``pmmforecast``…), séparés par des virgules ou des espaces. Absente ou
vide : toutes les bibliothèques installées sont actives. Une bibliothèque exclue n'est pas importée, ce qui
allège aussi le démarrage ; ses outils ne sont pas déclarés, donc ne coûtent aucun token au client.
"""

from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass
from types import ModuleType

BACKEND_MODULES = ("pmm", "pkf", "pmc", "tmc")


@dataclass(frozen=True)
class BackendStatus:
    name: str
    distribution: str
    extra: str
    summary: str
    available: bool
    reason: str
    module: ModuleType


ENV_VAR = "MARKOV_TS_BACKENDS"


def requested() -> set[str] | None:
    """Noms demandés par ``MARKOV_TS_BACKENDS`` (en minuscules), ou None si la variable est absente ou vide."""
    raw = os.environ.get(ENV_VAR, "")
    names = {n.strip().lower() for n in raw.replace(",", " ").split() if n.strip()}
    return names or None


def discover() -> list[BackendStatus]:
    wanted = requested()
    out = []
    known: set[str] = set()
    for mod_name in BACKEND_MODULES:
        mod = importlib.import_module(f"{__name__}.{mod_name}")
        aliases = {mod_name, mod.EXTRA.lower(), mod.NAME.lower(), mod.DISTRIBUTION.lower()}
        known |= aliases
        if wanted is not None and not (aliases & wanted):
            ok, reason = False, f"désactivée par {ENV_VAR}."
        else:
            ok, reason = mod.available()
        out.append(BackendStatus(mod.NAME, mod.DISTRIBUTION, mod.EXTRA, mod.SUMMARY, ok, reason, mod))
    if wanted is not None and (unknown := wanted - known):
        print(f"markov-ts : {ENV_VAR} contient des noms inconnus ignorés : {', '.join(sorted(unknown))}", file=sys.stderr)
    return out
