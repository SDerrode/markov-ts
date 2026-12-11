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
import importlib.metadata as md
import importlib.util
import os
import re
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


def _version(v: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", v.split("+")[0])[:3])


def installed(distribution: str, package: str, minimum: str) -> tuple[bool, str]:
    """Bibliothèque installée, assez récente, et son paquet présent — sans l'importer.

    Importer les quatre bibliothèques coûtait ~1,4 s au démarrage du serveur ; elles le sont au premier appel
    d'un de leurs outils.
    """
    try:
        version = md.version(distribution)
    except md.PackageNotFoundError:
        return False, f"{distribution} n'est pas installé."
    if _version(version) < _version(minimum):
        return False, f"{distribution} {version} est trop ancien : il faut {distribution} ≥ {minimum}."
    if importlib.util.find_spec(package) is None:
        return False, f"{distribution} {version} est installé, mais son paquet `{package}` est introuvable."
    return True, ""


class LazyModule:
    """Module importé au premier accès à l'un de ses attributs (le core d'un backend, au premier appel d'outil)."""

    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attr: str):
        return getattr(importlib.import_module(self._name), attr)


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
