# markov-ts

<!-- mcp-name: io.github.SDerrode/markov-ts -->

[![CI](https://github.com/SDerrode/markov-ts/actions/workflows/ci.yml/badge.svg)](https://github.com/SDerrode/markov-ts/actions/workflows/ci.yml)
[![License: AGPL v3+](https://img.shields.io/badge/license-AGPL%20v3%2B-blue.svg)](LICENSE)
[![MCP](https://img.shields.io/badge/MCP-server-6f42c1.svg)](https://modelcontextprotocol.io)

**An AI agent for hidden, pairwise and triplet Markov chains on signals and time series.**

`markov-ts` is a [Model Context Protocol](https://modelcontextprotocol.io) server. It exposes the reference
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

| Library | Model | Tools | Install |
|---|---|---|---|
| [awesomepkf](https://pypi.org/project/awesomepkf/) | Pairwise Kalman filters (PKF, EPKF, UPKF, PPF), six smoothers, back-action test | 6 `pkf_*` | `markov-ts[pkf]` |
| [awesomepmc](https://pypi.org/project/awesomepmc/) | Copula-based pairwise / hidden Markov chains, discrete states | 6 `pmc_*` | `markov-ts[pmc]` |
| [awesometmc](https://pypi.org/project/awesometmc/) | Triplet Markov chains: exact fast filtering in switching systems | 5 `tmc_*` | `markov-ts[tmc]` (Python ≥ 3.14) |
| [pmmforecast](https://doi.org/10.1109/MCSI60294.2023.00009) | Gaussian pairwise Markov model, 1-D (PMM) | 11 `pmm_*` | from sources, ≥ 0.25 (not public yet) |

Run `markov-ts --status` to see which backends are active.

### awesomepkf — pairwise Kalman filtering

| Tool | What it does |
|---|---|
| `pkf_list_models` | Linear and nonlinear pairwise models, filters, sigma-point sets |
| `pkf_simulate` | Simulate `(X, Y)` from a library model or a custom linear model `{A, Q, dim_x, dim_y}` |
| `pkf_compare_filters` | EPKF / UPKF / PPF (/ UKF / PF) on simulated data: MSE, RMSE, NEES, run time; numerical failures reported |
| `pkf_smooth` | The six linear smoothers (RTS, BF, MBF, MF, DWY, VAR): smoothing gain and agreement between them |
| `pkf_backaction_test` | Likelihood-ratio test of measurement back-action (`A_xy = 0`), partial EM |
| `pkf_filter` | Filter a real 1-D observation series |

### awesomepmc — copula-based pairwise Markov chains

| Tool | What it does |
|---|---|
| `pmc_list_models`, `pmc_get_model` | Bundled TOML models (HMC-IN … general PMC with copulas) |
| `pmc_simulate` | Simulate classes and observations |
| `pmc_classify` | Bayesian MPM classification, exact handling of missing values, error rate if labels are known |
| `pmc_estimate` | Unsupervised ICE / SEM with automatic copula (and margin) selection; returns the fitted TOML |
| `pmc_forecast` | h-step forecasts and future class probabilities |

### awesometmc — triplet Markov chains / switching systems

| Tool | What it does |
|---|---|
| `tmc_list_models` | Paper models M1–M3 and library presets |
| `tmc_describe_model` | AB constraint (exact fast filter available?), exactness domains of IMM and GPB2 |
| `tmc_simulate` | Simulate regimes, states and observations |
| `tmc_compare_filters` | Exact filter vs GPB2, IMM, RBPF, single Kalman, oracle: MSE, regime error, time, gap to the exact filter |
| `tmc_filter` | Filter real observations (exact filter when the model allows it) |

### pmmforecast — 1-D Gaussian pairwise Markov model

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

Every backend also exposes a `markov://<library>/citation` **resource**. The server exposes `markov://ecosysteme`
and two **prompts** (`choisir_modele`, `reproduire_article`).

---

## Installation

```bash
pip install "markov-ts[all]"     # server + awesomepkf, awesomepmc, awesometmc (the latter on Python >= 3.14)
pip install "markov-ts[pmc]"     # or only the libraries you need
markov-ts --status
```

pmmforecast (≥ 0.25) is not public yet. If you have its sources: `pip install -e /path/to/pmmforecast`.

## Use it with Claude

**Claude Code**

```bash
claude mcp add markov-ts -- markov-ts
```

or commit a project-level `.mcp.json` (see [`examples/mcp.json`](examples/mcp.json)).

**Claude Desktop**: add the server to `claude_desktop_config.json` (see
[`examples/claude_desktop_config.json`](examples/claude_desktop_config.json)), then restart Claude Desktop.

**Any MCP client**: `markov-ts` speaks stdio. `markov-ts --http 8765` serves Streamable HTTP on `127.0.0.1`.

Generated files (CSV, and PNG figures) go to `$MARKOV_TS_OUTPUT` (default: `./markov_ts_outputs`).

Figures: simulation, filtering, smoothing, forecasting, classification, estimation and filter-comparison tools
also draw a PNG and return its path in a `figure` field (with a `figure_legende` caption).
`MARKOV_TS_FIGURES` controls them: `fichier` (default, file only), `image` (the PNG is also attached to the tool
result, so the agent sees it and the client can display it, at a cost of about a thousand tokens per figure),
`non` (no figures).

### Things to ask

- *Reproduce Table 1 of the CMCSI 2023 paper and explain the gap to the published values.*
- *Simulate 2,000 points of the paper's model, then tell me whether an HMM would be enough.*
- *Here is a series with gaps: `data.csv`. Forecast the next 12 points with 95% intervals.*
- *What should I cite for pairwise Markov chains? Give me the BibTeX.*
- *Are IMM and GPB2 exact on model M1? Show me their gap to the exact filter.*
- *Segment this series into 2 classes without labels, and tell me which copulas were selected.*
- *Is there measurement back-action in this pairwise linear model?*

---

## Development

```bash
git clone https://github.com/SDerrode/markov-ts.git
cd markov-ts
uv venv --python 3.14 && uv pip install -e ".[dev,all]"
uv pip install -e ../pmmforecast        # optional (>= 0.25): enables the pmmforecast backend and its tests
pytest                                   # fast tests; backend tests are skipped if the library is absent
pytest -m slow                           # Monte-Carlo reproduction of the paper (~12 s)
ruff check src tests
```

Backend tests are numbered after the **evaluation question set** (Q1, Q2, Q8, …) of the project's
feasibility study. Each question has a reference answer taken from a published result. Adding a backend means
adding a module in `src/markov_ts/backends/`. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

If this agent helps your research, please cite the **papers** of the libraries you used (each backend exposes
a `citation` resource) and this software (see [CITATION.cff](CITATION.cff)).

The pairwise Markov chain model was introduced in: W. Pieczynski, *Pairwise Markov chains*, IEEE TPAMI 25(5),
2003, [doi:10.1109/TPAMI.2003.1195998](https://doi.org/10.1109/TPAMI.2003.1195998).

## License

[AGPL-3.0-or-later](LICENSE), like pmmforecast, awesomepkf and awesometmc (awesomepmc is MIT). If you run a modified version of
this server as a network service, you must offer its source code to its users.
