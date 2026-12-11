"""Briques partagées par les backends : erreurs explicites et types d'arguments."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Annotated, Any

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field


def explain(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Transmet à l'agent le message de toute erreur de l'outil.

    Sans cela, le SDK MCP 2.x ne renvoie que « Error executing tool », et l'agent perd l'explication. Les erreurs
    attendues (ValueError, KeyError : données invalides, hors champ) passent telles quelles ; les autres (erreurs
    des bibliothèques, fichier introuvable, dossier de sortie non inscriptible…) sont préfixées de leur type.
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            result = fn(*args, **kwargs)
        except ToolError:
            raise
        except (ValueError, KeyError) as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc
        return with_image(result)

    return wrapper


def with_image(result: Any) -> Any:
    """En mode MARKOV_TS_FIGURES=image, joint la figure du résultat à la réponse de l'outil."""
    from . import figures

    if not (isinstance(result, dict) and result.get("figure") and figures.mode() == "image"):
        return result
    import json

    from mcp.server.mcpserver.utilities.types import Image
    from mcp_types import CallToolResult, TextContent

    text = TextContent(type="text", text=json.dumps(result, ensure_ascii=False, indent=2))
    return CallToolResult(content=[text, Image(path=result["figure"]).to_image_content()], structured_content=result)


def package_readme(distribution: str) -> str:
    """README d'une bibliothèque installée, tel que publié sur PyPI (métadonnées du paquet)."""
    import importlib.metadata as md

    meta = md.metadata(distribution)
    text = meta.get_payload() or meta.get("Description") or ""
    return text or f"(README de {distribution} indisponible dans les métadonnées du paquet.)"


Series = Annotated[list[float | None] | None, Field(description="Valeurs (null = manquante), ou bien *_path.")]
SeriesPath = Annotated[str | None, Field(description="Fichier .csv/.tsv/.txt/.npy.")]
Column = Annotated[str | int | None, Field(description="Colonne du fichier (nom ou indice ; défaut : dernière numérique).")]


def _drop_titles(schema: Any) -> None:
    """Retire les « title » que pydantic génère (« Y Path »…) : ils doublent le nom du paramètre."""
    if not isinstance(schema, dict):
        return
    if isinstance(schema.get("title"), str):
        del schema["title"]
    for key in ("properties", "$defs"):
        for sub in (schema.get(key) or {}).values():
            _drop_titles(sub)
    for key in ("anyOf", "oneOf", "allOf"):
        for sub in schema.get(key) or []:
            _drop_titles(sub)
    _drop_titles(schema.get("items"))


def compact_tool_schemas(server: Any) -> None:
    """Allège les schémas d'entrée envoyés au client (chaque token compte à chaque tour pour certains clients).

    La validation des arguments passe par le modèle pydantic de l'outil, pas par ce schéma : rien ne change
    côté appel. Sans effet si l'API interne du SDK change (le test de taille le signalerait).
    """
    manager = getattr(server, "_tool_manager", None)
    for tool in manager.list_tools() if manager is not None else []:
        _drop_titles(getattr(tool, "parameters", None))
