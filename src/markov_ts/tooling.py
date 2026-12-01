"""Briques partagées par les backends : erreurs explicites et types d'arguments."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Annotated, Any

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field


def explain(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Transmet à l'agent le message des erreurs attendues (données invalides, hors champ).

    Sans cela, le SDK MCP 2.x ne renvoie que « Error executing tool », et l'agent perd l'explication.
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except (ValueError, KeyError) as exc:
            raise ToolError(str(exc)) from exc

    return wrapper


Series = Annotated[
    list[float | None] | None,
    Field(description="Valeurs de la série (null = valeur manquante). Alternative : le chemin d'un fichier."),
]
SeriesPath = Annotated[str | None, Field(description="Chemin d'un fichier .csv/.tsv/.txt/.npy contenant la série.")]
Column = Annotated[
    str | int | None,
    Field(description="Colonne (nom ou indice) dans le fichier ; par défaut la dernière colonne numérique."),
]
