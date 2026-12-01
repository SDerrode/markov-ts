# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] — 2026-12-01

First version: the pilot of the agent, with the pmmforecast backend.

### Added
- MCP server `markov` (stdio and Streamable HTTP), built on the MCP Python SDK 2.x.
- Optional backend architecture (`markov_mcp.backends`): a backend's tools are registered only when its
  library is installed; `markov-mcp --status` lists them; the `markov://ecosysteme` resource describes the
  four libraries and their state.
- **pmmforecast** backend: 11 tools (`pmm_check_model`, `pmm_simulate`, `pmm_fit`, `pmm_lrt_hmm_vs_pmm`,
  `pmm_diagnostics`, `pmm_normality_check`, `pmm_filter`, `pmm_forecast`, `pmm_theoretical_mse`,
  `pmm_reproduce_table1`, `pmm_reference_models`), 4 resources, 2 prompts.
- Agent safeguards in the server instructions: no mental arithmetic, stated assumptions, cited sources,
  out-of-scope redirection, no financial or medical advice.
- Expected errors (invalid data, out-of-scope requests) reach the agent with their explanation (`ToolError`).
- Library warnings are filtered: only those about the returned model are passed on, not those about the
  optimiser's intermediate models.
- `params_from_y_only` flag on `pmm_filter` / `pmm_forecast`: X is not returned when the parameters were
  estimated from Y alone (weak identifiability).
- Evaluation tests numbered after the question set of the feasibility study, including the reproduction of
  Table 1 of Escudier et al. (CMCSI 2023).
