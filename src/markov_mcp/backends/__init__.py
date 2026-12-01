"""Backends : une bibliothèque Markov = un module qui sait dire s'il est disponible et s'enregistrer.

Chaque backend expose :
- ``NAME``, ``DISTRIBUTION`` (nom PyPI), ``EXTRA`` (extra pip de markov-mcp), ``SUMMARY`` ;
- ``available() -> tuple[bool, str]`` : disponibilité, et raison sinon ;
- ``register(mcp)`` : déclare ses outils, ressources et prompts.

Les bibliothèques sont des dépendances optionnelles : le serveur n'active que celles qui sont installées.
"""

from __future__ import annotations

import importlib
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


def discover() -> list[BackendStatus]:
    out = []
    for mod_name in BACKEND_MODULES:
        mod = importlib.import_module(f"{__name__}.{mod_name}")
        ok, reason = mod.available()
        out.append(BackendStatus(mod.NAME, mod.DISTRIBUTION, mod.EXTRA, mod.SUMMARY, ok, reason, mod))
    return out
