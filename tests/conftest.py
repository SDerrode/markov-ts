"""Fixtures communes : sorties dans un dossier temporaire, appel d'outil par le protocole MCP."""

from __future__ import annotations

import json
from typing import Any

import anyio
import pytest
from mcp import Client


@pytest.fixture(autouse=True)
def _outputs(tmp_path, monkeypatch):
    monkeypatch.setattr("markov_mcp.common.OUTPUT_DIR", tmp_path)


def call_tool(server, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    """Appelle un outil comme le ferait un agent ; lève RuntimeError avec le message d'erreur de l'outil."""

    async def run() -> Any:
        async with Client(server) as c:
            return await c.call_tool(name, args or {})

    r = anyio.run(run)
    if r.is_error:
        raise RuntimeError(r.content[0].text)
    if r.structured_content is not None:
        sc = r.structured_content
        return sc.get("result", sc) if set(sc) == {"result"} else sc
    return json.loads(r.content[0].text)


def read_resource(server, uri: str) -> str:
    async def run() -> Any:
        async with Client(server) as c:
            return await c.read_resource(uri)

    return anyio.run(run).contents[0].text
