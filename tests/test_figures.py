"""Figures : un PNG par outil graphique, mode image (contenu joint), désactivation, robustesse."""

from __future__ import annotations

from pathlib import Path

import anyio
import pytest
from conftest import call_tool
from mcp import Client

from markov_ts import figures
from markov_ts.server import build_server

P = {"a": 0.9, "b": -0.2, "c": 0.036, "d": -0.38, "e": -0.58}
PNG = b"\x89PNG"


@pytest.fixture(scope="module")
def server():
    return build_server()


def _is_png(path: str) -> bool:
    return Path(path).read_bytes()[:4] == PNG


def test_pmm_tools_return_figure(server):
    s = call_tool(server, "pmm_simulate", P | {"n_samples": 300})
    assert _is_png(s["figure"]) and s["figure_legende"]
    import pandas as pd

    y: list[float | None] = pd.read_csv(s["fichier"])["y"].tolist()
    y[10] = None
    for name, args in [
        ("pmm_normality_check", {"y": y}),
        ("pmm_filter", P | {"y": y}),
        ("pmm_forecast", P | {"y": y, "horizon": 10}),
        ("pmm_theoretical_mse", P),
        ("pmm_reproduce_table1", {"n_exp": 0}),
    ]:
        r = call_tool(server, name, args)
        assert "figure_erreur" not in r, (name, r.get("figure_erreur"))
        assert _is_png(r["figure"]), name


def _active(module: str) -> bool:
    from markov_ts.backends import discover

    return any(st.available for st in discover() if st.module.__name__.endswith(module))


OTHER_TOOLS = [
    ("pkf", "pkf_simulate", {"model": "model_x2_y2_pairwise", "N": 200}),
    ("pkf", "pkf_compare_filters", {"model": "model_x1_y1_LotkaVolterra_pairwise", "N": 200, "seed": 1, "filters": ["epkf", "upkf"]}),
    ("pkf", "pkf_smooth", {"model": "model_x1_y1_AQ_pairwise", "N": 200, "seed": 2}),
    ("pkf", "pkf_smooth_nonlinear", {"model": "model_x1_y1_SinCoupling_pairwise", "N": 100, "seed": 2, "smoothers": ["epks", "upks"]}),
    ("pkf", "pkf_filter", {"linear": {"A": [[0.5, 0.1], [0.2, 0.3]], "Q": [[1, 0.3], [0.3, 1]], "dim_x": 1, "dim_y": 1},
                           "y": [0.1, None, 0.3, -0.2, 0.5, 0.4]}),
    ("pmc", "pmc_simulate", {"model": "sp2016_gice_k2", "N": 300}),
    ("tmc", "tmc_simulate", {"model": "M1", "N": 200}),
    ("tmc", "tmc_compare_filters", {"model": "M1", "N": 200, "methods": ["exact", "gpb2"]}),
]


@pytest.mark.parametrize(("backend", "tool", "args"), OTHER_TOOLS, ids=[t for _, t, _ in OTHER_TOOLS])
def test_other_backends_return_figure(server, backend, tool, args):
    if not _active(backend):
        pytest.skip(f"backend {backend} inactif")
    r = call_tool(server, tool, args)
    assert "figure_erreur" not in r, r.get("figure_erreur")
    assert _is_png(r["figure"])


def test_pmc_and_tmc_on_simulated_data(server):
    if not (_active("pmc") and _active("tmc")):
        pytest.skip("backends pmc et tmc requis")
    import pandas as pd

    s = call_tool(server, "pmc_simulate", {"model": "sp2016_gice_k2", "N": 300, "seed": 1})
    df = pd.read_csv(s["fichier"])
    y, x = df["Y"].tolist(), df["X"].astype(int).tolist()
    for name, args in [
        ("pmc_classify", {"model": "sp2016_gice_k2", "y": y, "x_true": x}),
        ("pmc_estimate", {"model": "sp2016_gice_k2", "y": y, "max_iter": 3}),
        ("pmc_forecast", {"model": "sp2016_gice_k2", "y": y, "horizon": 5}),
    ]:
        r = call_tool(server, name, args)
        assert _is_png(r["figure"]), name
    t = call_tool(server, "tmc_simulate", {"model": "M1", "N": 150, "seed": 3})
    assert _is_png(call_tool(server, "tmc_filter", {"model": "M1", "y_path": t["fichier"]})["figure"])


def test_disabled(server, monkeypatch):
    monkeypatch.setenv("MARKOV_TS_FIGURES", "non")
    r = call_tool(server, "pmm_theoretical_mse", P)
    assert "figure" not in r and "figure_erreur" not in r


def test_image_mode_attaches_png(server, monkeypatch):
    monkeypatch.setenv("MARKOV_TS_FIGURES", "image")

    async def run():
        async with Client(server) as c:
            return await c.call_tool("pmm_theoretical_mse", P)

    r = anyio.run(run)
    assert not r.is_error
    kinds = [c.type for c in r.content]
    assert kinds == ["text", "image"]
    assert r.content[1].mime_type == "image/png"
    assert r.structured_content["figure"].endswith(".png")


def test_plot_failure_never_breaks_tool():
    def boom() -> str:
        raise RuntimeError("tracé impossible")

    res = figures.attach({"x": 1}, boom, "légende")
    assert res == {"x": 1, "figure_erreur": "RuntimeError: tracé impossible"}


def test_long_series_truncated_in_title():
    import numpy as np

    path = figures.timeseries("t", "Longue", [figures.Panel([figures.Line(np.zeros(5000))])])
    assert _is_png(path)
