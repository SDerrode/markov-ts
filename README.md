# markov-mcp

<!-- mcp-name: io.github.SDerrode/markov-mcp -->

[![CI](https://github.com/SDerrode/markov-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/SDerrode/markov-mcp/actions/workflows/ci.yml)
[![License: AGPL v3+](https://img.shields.io/badge/license-AGPL%20v3%2B-blue.svg)](LICENSE)
[![MCP](https://img.shields.io/badge/MCP-server-6f42c1.svg)](https://modelcontextprotocol.io)

**An AI agent for hidden, pairwise and triplet Markov chains.**

`markov-mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server. It exposes the reference
implementations of the *Markov* library family (Pieczynski, Derrode and co-authors) as tools that an AI
assistant such as Claude can call. You ask in plain language, for example *"Is a classical HMM enough for my
series, or do I need a pairwise chain?"*. The agent then runs the published algorithms on your data and
answers with numbers it **computed**, never guessed, together with the model assumptions and the paper to
cite.

> The tools, results and agent instructions are written in **French**. The agent answers in the user's language.

---

## Why an agent?

The Markov libraries are mature research code: on PyPI, tested, documented, each the companion of a paper.
Using them still takes time: choosing the right model, the right estimator, and checking the hypotheses. The agent
connects a question to the right algorithm and follows a few rules:

- **No mental arithmetic.** Every number comes from a library call.
- **Assumptions are stated** (Gaussianity, stationarity, identifiability…).
- **Sources are cited** (DOI, BibTeX).
- **Out of scope? It says so** and points to the right library.
- **No financial or medical advice.** It provides a statistical analysis only.

## Libraries (backends)

Each library is an optional *backend*. The server activates only the ones installed in its environment.

| Library | Model | Status in markov-mcp |
|---|---|---|
| [pmmforecast](https://doi.org/10.1109/MCSI60294.2023.00009) | Gaussian pairwise Markov model, 1-D (PMM) | ✅ 11 tools — the library is not public yet (sources on request) |
| [awesomepkf](https://pypi.org/project/awesomepkf/) | Pairwise Kalman filters (PKF, EPKF, UPKF, PPF) and smoothers | 🔜 planned |
| [awesomepmc](https://pypi.org/project/awesomepmc/) | Copula-based pairwise / hidden Markov chains, discrete states | 🔜 planned |
| [awesometmc](https://pypi.org/project/awesometmc/) | Triplet Markov chains, exact fast filtering in switching systems | 🔜 planned |

Run `markov-mcp --status` to see which backends are active.

### pmmforecast tools

| Tool | What it does |
|---|---|
| `pmm_reference_models` | Canonical `(a, b, c, d, e)` models of the library |
| `pmm_check_model` | Validity, transition matrix, spectral radius, HMM projection |
| `pmm_simulate` | Simulate `(X, Y)` → CSV |
| `pmm_normality_check` | Normality and autocorrelation of a single series |
| `pmm_fit` | Estimation: moments, joint MLE with standard errors, Y-only Kalman likelihood |
| `pmm_lrt_hmm_vs_pmm` | Likelihood-ratio test HMM vs PMM (χ²(3), optional bootstrap), AIC/BIC |
| `pmm_diagnostics` | Ljung-Box and Jarque-Bera tests on whitened innovations |
| `pmm_filter` | `E[X|Y]`, `Var[X|Y]`, prediction of missing values |
| `pmm_forecast` | h-step forecasts with prediction intervals |
| `pmm_theoretical_mse` | Exact closed-form MSE, excess MSE of a mismatched HMM filter |
| `pmm_reproduce_table1` | Reproduces Table 1 of the CMCSI 2023 paper |

The server also exposes **resources** (`markov://ecosysteme`, `markov://pmmforecast/{readme,notation,changelog,citation}`)
and **prompts** (`choisir_modele`, `reproduire_article`).

---

## Installation

```bash
pip install markov-mcp            # the server (no backend yet)
```

Then install the libraries you want the agent to use. pmmforecast is not public yet (neither on PyPI nor on
GitHub); if you have its sources:

```bash
pip install -e /path/to/pmmforecast
markov-mcp --status               # pmmforecast  active
```

> ⚠️ `awesomepkf` and `pmmforecast` both ship a top-level package named `prg` and cannot share one environment
> yet. This will be solved before the awesomepkf backend lands.

## Use it with Claude

**Claude Code**

```bash
claude mcp add markov -- markov-mcp
```

or commit a project-level `.mcp.json` (see [`examples/mcp.json`](examples/mcp.json)).

**Claude Desktop**: add the server to `claude_desktop_config.json` (see
[`examples/claude_desktop_config.json`](examples/claude_desktop_config.json)), then restart Claude Desktop.

**Any MCP client**: `markov-mcp` speaks stdio. `markov-mcp --http 8765` serves Streamable HTTP on `127.0.0.1`.

Generated files (CSV) go to `$MARKOV_MCP_OUTPUT` (default: `./markov_mcp_outputs`).

### Things to ask

- *Reproduce Table 1 of the CMCSI 2023 paper and explain the gap to the published values.*
- *Simulate 2,000 points of the paper's model, then tell me whether an HMM would be enough.*
- *Here is a series with gaps: `data.csv`. Forecast the next 12 points with 95% intervals.*
- *What should I cite for pairwise Markov chains? Give me the BibTeX.*

---

## Development

```bash
git clone https://github.com/SDerrode/markov-mcp.git
cd markov-mcp
uv venv && uv pip install -e ".[dev]"
uv pip install -e ../pmmforecast        # optional: enables the pmmforecast backend and its tests
pytest                                   # fast tests; backend tests are skipped if the library is absent
pytest -m slow                           # Monte-Carlo reproduction of the paper (~12 s)
ruff check src tests
```

Backend tests are numbered after the **evaluation question set** (Q1, Q2, Q8, …) of the project's
feasibility study. Each question has a reference answer taken from a published result. Adding a backend means
adding a module in `src/markov_mcp/backends/`. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

If this agent helps your research, please cite the **papers** of the libraries you used (each backend exposes
a `citation` resource) and this software (see [CITATION.cff](CITATION.cff)).

The pairwise Markov chain model was introduced in: W. Pieczynski, *Pairwise Markov chains*, IEEE TPAMI 25(5),
2003, [doi:10.1109/TPAMI.2003.1195998](https://doi.org/10.1109/TPAMI.2003.1195998).

## License

[AGPL-3.0-or-later](LICENSE), like pmmforecast, awesomepkf and awesometmc. If you run a modified version of
this server as a network service, you must offer its source code to its users.
