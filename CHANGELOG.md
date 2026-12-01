# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed
- Project renamed from `markov-mcp` to **markov-ts** before any public release: distribution, command
  and MCP server `markov-ts`, import package `markov_ts`, output variable `MARKOV_TS_OUTPUT`. The
  resource URIs keep the `markov://` scheme.

## [0.2.0] — 2026-12-01

Phase 2: the four Markov libraries are connected.

### Added
- **awesomepkf** backend (extra `pkf`): `pkf_list_models`, `pkf_simulate`, `pkf_compare_filters`
  (EPKF / UPKF / PPF / UKF / PF: MSE, NEES, time; a filter's numerical failure is reported, not raised),
  `pkf_smooth` (the six linear smoothers and their agreement), `pkf_backaction_test` (LRT of measurement
  back-action by partial EM), `pkf_filter`; citation resource.
- **awesomepmc** backend (extra `pmc`): `pmc_list_models`, `pmc_get_model`, `pmc_simulate`, `pmc_classify`
  (MPM, missing values), `pmc_estimate` (ICE / SEM, automatic copula and margin selection, fitted TOML),
  `pmc_forecast`; citation resource.
- **awesometmc** backend (extra `tmc`, Python ≥ 3.14): `tmc_list_models`, `tmc_describe_model` (AB
  constraint, exactness domains of IMM and GPB2), `tmc_simulate`, `tmc_compare_filters` (exact filter vs
  GPB2, IMM, RBPF, Kalman, oracle; gap to the exact filter), `tmc_filter`; citation resource.
- Extras `pkf`, `pmc`, `tmc` and `all`; CI installs `all` so the published backends are tested.
- Evaluation tests for the new backends (questions Q4, Q5–Q7, Q9, Q10, Q13, Q14, Q17).

### Changed
- The pmmforecast backend requires pmmforecast ≥ 0.25, whose import package is `pmmforecast` (it was `prg`,
  which clashed with awesomepkf).
- Library warnings are captured from each backend's loggers and capped at 10 per call.

### Fixed
- awesometmc reference filters (GPB2, IMM, …) now start from the stationary law, like the exact filter:
  otherwise an exact filter showed a spurious gap during the initial transient.

## [0.1.0] — 2026-12-01

First version: the pilot of the agent, with the pmmforecast backend.

### Added
- MCP server `markov-ts` (stdio and Streamable HTTP), built on the MCP Python SDK 2.x.
- Optional backend architecture (`markov_ts.backends`): a backend's tools are registered only when its
  library is installed; `markov-ts --status` lists them; the `markov://ecosysteme` resource describes the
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
