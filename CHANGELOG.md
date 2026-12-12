# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.4.2] — 2026-12-12

### Changed
- **Extras follow the current libraries**: `awesomepkf>=2.19`, `awesometmc>=4.1`, `pmmforecast>=0.25.2`. The
  server also checks awesomepkf ≥ 2.19 and awesometmc ≥ 4.1 at start-up. awesomeTMC 4.0 only removed two
  command-line modules that markov-ts does not use.
- **`pkf_reproduce_tsp`, multiplicative experiment: the augmented UKF no longer matches Table IV of the
  manuscript, and the answer says why** (new field `ecart_manuscrit`). Up to awesomePKF 2.18, `NonLinear_UKF`
  treated every noise as additive and dropped the factor (1 + x²) on the noise of y. With the exact augmented
  UKF of awesomePKF 2.19, its mean NEES is ≈ 1 like EPKF and UPKF (0.986 / 0.999 / 0.999 / 0.999 for
  σ_{v^y} = 0.1 / 0.316 / 0.707 / 1), instead of the published 2.106 / 1.614 / 1.151 / 1.078. EPKF and UPKF
  still match the manuscript.

## [0.4.1] — 2026-12-11

### Changed
- The `pmc` extra requires `awesomepmc>=1.8.0`, which carries the fixes of the awesomePMC 2026-12 audit and of its three known gap-quadrature issues.

### Fixed
- **Every tool error now reaches the agent with its message.** Errors raised by the libraries (awesomePKF's
  `ParamError`, `NumericalError`…), a missing file or an output folder that cannot be written used to come back
  as a bare "Error executing tool"; they are now prefixed with their type.
- **`tmc_filter` refuses `method="exact"` on a model that does not satisfy the AB constraint**, as
  `tmc_compare_filters` already did. It used to run and report `"exact": true`.
- **Reproducing the TSP or SPL paper no longer silences awesomePKF's warnings for the rest of the session**:
  the logger level is restored after each computation.
- **awesomePMC reads the true classes from the `X` column whatever its case** (or from the only column of
  the file). A file `n,x` used to be read from its index column, giving an error rate near 1.
- **`pkf_filter` with missing values and a non-linear filter** (including the default UPKF) now explains that
  only the `pkf` filter on a linear model handles them; it used to crash inside the library. The note on
  missing values only appears when there are some.
- **A custom awesomeTMC model is size-checked before any matrix is built**: 1 ≤ K ≤ 20, 1 ≤ q, s ≤ 50, lists of
  K matrices, P of shape K × K. A huge `q` used to allocate memory (≈ 20 GB per regime for q = 50 000) before
  being rejected.
- **`.npy` files are checked**: a 3-D array used to be flattened silently into one series; it is now refused,
  and a column index out of range gives a clear message.
- **One observation loader for awesomePMC, awesomeTMC and `pkf_backaction_test`** (`common.load_observations`),
  with the checks `load_series` already had: one source, existing file (`~` expanded), no infinite value, at
  least 5 observed time steps, `.npy` accepted. Columns named `y`, `Y`, `y1`, `Y2`… are read (no longer every
  column starting with "y", such as `year`). Before, `pmc_classify(y=[null]*10)` answered "100 % class 0",
  `tmc_filter(y=[])` crashed and a missing file gave no explanation.
- **`pmm_fit` says when X was not used**: with `method="auto"`, one missing value in x or y switches to
  `mle_y_only` (Y only); the answer now carries an `x_ignore` field instead of dropping X silently.
- **`n_lags` is bounded (1 to 100)** in `pmm_diagnostics` and `pmm_normality_check`: 0 gave a NaN p-value and
  declared a correct model mis-specified; a negative value crashed.
- **Calls that would block the server are refused before computing** (the server answers one call at a time):
  series of more than 1 000 000 points in every loader; `pkf_filter` with PPF when length × n_particles >
  10 000 000 (10 000 particles cost about 70 ms per step); `pkf_compare_filters` when N × n_seeds × filters >
  1 000 000 and `pkf_smooth_nonlinear` when N × n_seeds × smoothers > 500 000; `pmm_lrt_hmm_vs_pmm` when
  length × n_bootstrap > 20 000 000 (about 5 min for 2 000 draws on 20 000 points).
- **A valid singular Q is accepted** by the custom linear pkf models: the positive semi-definiteness check now
  has a relative tolerance (a rank-1 Q gives a computed eigenvalue of about −3 × 10⁻¹⁸).
- **`doc_search` excerpts are centred on the match in French documents**: « », ’ and — vanished from the
  accent-folded text, so the excerpt was shifted (by up to hundreds of characters) and could miss the word.
  Folding is now character by character and cached, which also makes a search about 5 times faster.
- **`pkf_compare_filters` refuses the classical filters `ukf` and `pf` on a pairwise model** with a clear
  message, as `pkf_smooth_nonlinear` does for `uks`; it used to report them as numerical failures ("echec")
  on every seed.
- **`alpha` is bounded to ]0, 1[ in the pmmforecast tools**, and the confidence-interval label is exact:
  `alpha=0.025` gives `intervalles_confiance_97.5pct` (it was `…_97pct`).
- **`tmc_filter` no longer accepts the undocumented filter names `ngh_kf`, `gpb2_online` and `cgo`**, which
  bypassed the AB-constraint check (`exact` is the only name of the fast exact filter).
- **`pmm_forecast` says when the inline forecast is truncated**: beyond 200 steps, a `tronque` field states
  it and `y_prevu_dernier_pas` gives the last step; the full forecast is in the CSV file.

### Changed
- **awesomePKF backend: one helper per job** — `tsp.param_from` builds a Param object from a library model
  (it was written four times) and `tsp.run_parallel` runs the reproductions in parallel (`spl.run_all`, its
  copy, is gone).
- **Faster start**: the server no longer imports the four libraries at start-up (≈ 1.4 s of the ≈ 2.1 s); a
  library is checked by its installed version (minimum: pmmforecast 0.25, awesomepkf 2.18, awesomepmc 1.7,
  awesometmc 3.5) and imported at the first call of one of its tools. `markov-ts --version` no longer loads the
  MCP SDK.

## [0.4.0] — 2026-12-05

### Added
- **`codemeta.json`** (CodeMeta 3.0), as in the four libraries: HAL pre-fills the software record from it.
  `server.json` declares `MARKOV_TS_BACKENDS` and `MARKOV_TS_CORPUS`. A test keeps the version of
  `CITATION.cff`, `server.json` and `codemeta.json` in step with `markov_ts.__version__`.
- **Guided prompts for awesomePKF, awesomePMC and awesomeTMC** (pmmforecast already had two):
  `pkf_choisir_filtre` (filter or smoother for a pairwise model, compared over several seeds),
  `pkf_reproduire_tsp`, `pkf_reproduire_spl`, `pmc_classer_serie` (unsupervised classification with copulas),
  `tmc_choisir_filtre` (AB constraint, exactness of IMM / GPB2, comparison) and `tmc_reproduire_tac`. Each
  checks the scope first and routes to the right library, and the reproduction prompts compare with the
  manuscript through `doc_read`.
- **`MARKOV_TS_BACKENDS`** restricts the active libraries (`pmm`, `pkf`, `pmc`, `tmc` or library names,
  comma- or space-separated; unset = every installed library). An excluded library is not imported and
  declares no tools, which lightens clients that send every tool description at each turn; `markov://ecosysteme`
  lists it as disabled, so the agent can still route to it.

### Changed
- **Development status Beta** (was Alpha) on PyPI.
- **Lighter tool descriptions.** Shorter docstrings and parameter descriptions, no description repeated on
  every parameter of the same kind, no manuscript values in the reproduction tools (the agent reads them with
  `doc_read`), and the auto-generated `title` of every parameter dropped from all input schemas (arguments are
  still validated by the tools' pydantic models). Characters of tool descriptions: `pmm_*` 16 510 → 11 050,
  `pkf_*` 12 840 → 9 720, `pmc_*` 7 090 → 5 600, `tmc_*` 6 490 → 5 300; whole server ~44 700 → ~33 300
  (~11 200 → ~8 300 tokens). Bench on the questions that use these tools: pmmforecast 10 / 10, awesomePKF
  14 / 14 (French, English, Spanish, Arabic), awesomePMC and awesomeTMC 8 / 8.
- **Agent instructions fit Claude Code's limit.** Claude Code passes only the first ~4 000 characters of a
  server's instructions to the model; markov-ts's were ~12 000, so the per-library rules never reached it.
  The mandatory rules are now a compact block of under 3 800 characters (checked by a test), first; the
  details follow and are also served as the new resource `markov://consignes`. The English header names the
  topics that belong to markov-ts even when no library is named (pairwise Kalman filters, triplet and jump
  systems, the TSP, SPL and TAC manuscripts and their `*_reproduce_*` tools).
- Rules: state explicitly that an answer is not financial advice; never present an integral recursion or an
  approximation as a closed-form formula (no closed form for the general non-linear filter or smoother).
- Tested against the libraries as published on PyPI: pmmforecast 0.25.1, awesomepkf 2.18.0, awesomepmc
  1.7.1, awesometmc 3.5.0.

### Added
- [`examples/CLAUDE.md`](examples/CLAUDE.md), recommended to Claude Code users: it sends questions on the
  papers to markov-ts instead of local files or the web (reproduction questions: 4/9 → 9/9 in the bench).
- Evaluation bench: `run_evals.py --claude-md FILE` puts a `CLAUDE.md` in each question's work folder; the
  grader ignores Markdown bold inside phrases.

### Bench (3 campaigns per set; awesomepkf 2.18.1, awesometmc 3.6.0)
- French: 95 / 99 answers (96 %), 31 / 33 questions passed every time (before: 94 / 99, 30 / 33). Misses:
  QS2 (one value of the classical family, 1 / 3) and Q43 (the trap answer does not say plainly that the
  reference cannot be found, 1 / 3).
- English: 29 / 30, 9 / 10 every time (E14, 2 / 3). Spanish / Arabic: 24 / 24, 8 / 8 (before: 16 / 24).
- With three campaigns in parallel, the server sometimes did not start in time while the reproduction
  questions of the other campaigns loaded the machine (19 answers of 153, QT1 every time as it starts last):
  the agent then searched the web. Those questions were run again (QT1 on its own); the figures above count
  the reruns. With `examples/CLAUDE.md`, the reproduction questions pass 9 / 9.
- Evaluation bench: the grader reports a server that did not start (« serveur markov-ts failed au démarrage »)
  instead of blaming the agent, and `run_evals.py` gives Claude Code 120 s to connect (`MCP_TIMEOUT`); that was not enough for QT1
  under the heaviest load, hence the reruns.

## [0.3.0] — 2026-12-01

First public version. Figures, an evaluation bench for the agent, optional access to local research documents,
and the fixes found by the evaluation campaigns.

### Added
- **Figures.** Simulation, filtering, smoothing, forecasting, classification, estimation and filter-comparison
  tools of the four backends draw a PNG and return its path (`figure`) and caption (`figure_legende`).
  `MARKOV_TS_FIGURES` = `fichier` (default), `image` (the PNG is also attached to the tool result) or `non`.
  A failed plot never fails the tool (`figure_erreur`). New agent rule: show the figure, and describe what it
  shows only if the image was received.
- **Evaluation bench** (`evals/`): 33 questions (plus 10 in English and 8 in Spanish and Arabic) asked to Claude with only this server connected
  (`claude -p`), graded by explicit rules (tools, numbers with tolerance, required and forbidden claims, figure
  shown). Reports `rapport.md`, `reponses.md`, `resultats.json`.
- **Research documents** (optional, local): `doc_list`, `doc_search`, `doc_read` over a corpus of LaTeX
  manuscripts converted section by section (`python -m markov_ts.documents.build`, needs pandoc): equations and
  statements numbered as in the compiled document, citations resolved, author notes and e-mails removed,
  publication status returned with every read. The source list (`corpus_sources.toml`) and the corpus stay
  out of git and of the package; `corpus_sources.example.toml` shows the format.
- `markov://<library>/readme` resources for the four libraries; agent rule 7: explain notions from these
  resources and the tools' `hypotheses`, and tell an article DOI from a software (Zenodo) DOI.
- `markov-ts --status` also reports the document corpus.
- `pkf_smooth_nonlinear`: awesomePKF's nonlinear smoothers (EPKS, UPKS, particle smoother PPS; UKS on
  non-pairwise models), with filtering and smoothing MSE, smoothing gain, run time and a figure. A smoother
  that degrades the filtered estimate is flagged (`alerte`), a numerical failure reported (`echec`).
- `evals/aggregate.py`: stability report over several campaigns.
- `tmc_reproduce_tac`: reproduces Sections V-A to V-C (Fig. 4) of the awesomeTMC paper submitted to IEEE TAC
  (`awesometmc.experiments.tac_stationary`): exact mean square errors of the CGOMSM1, CGOMSM2 and CGOMSM1
  without autoregression approximations, 100Δ and its regression / weight / interaction decomposition, figure;
  the 18 quadratures run in parallel (≈ 15 s). The manuscript's values are not stored in the package: the agent
  compares with the manuscript through the local document corpus. Section V-D (river data) is not covered.
- `pkf_reproduce_spl`: reproduces the experiment of the awesomePKF letter submitted to IEEE SPL (six smoothers
  against an exact reference): a faithful rewrite of the authors' experiment script restricted to the random
  model families (same generators, seeds and metrics; 60-digit lifted reference solved with mpmath), one stress
  regime per call, run in parallel processes. Raw covariances are captured before the library's in-place
  regularisation. Like `tmc_reproduce_tac`, it stores no manuscript value and asks the agent to compare through
  the corpus; it states that round-off-level errors depend on numpy / BLAS (in this environment the counts match
  the letter to within one model, the maxima within a factor of about 2). `famille="classique"` runs the same
  study on the letter's textbook models y = Hx + v (generators T1, T2 of `conditioning_exact_classical.py`).
  Condition numbers and the Joseph-form variant are not covered.
- `pkf_reproduce_tsp`: reproduces the simulation section of the awesomePKF paper submitted to IEEE TSP, rewritten
  from the authors' scripts shipped with awesomePKF (`prg/run_paper_section4*.py`; same library models, seeds,
  sigma-point set and metrics): illustration model (Tables III and V, MSE over 30 seeds), multiplicative
  observation noise (Table IV, Fig. 2) and back-action against a misspecified Markov EKF (Fig. 3), run in
  parallel processes, with figures. In this environment every tabulated value is found to the printed precision.
  The S&P 500 experiment, the supplementary higher-dimensional models and the timing table are not covered.
- `n_seeds` (default 5) on `pkf_compare_filters`, `pkf_smooth_nonlinear` and `tmc_compare_filters`: results
  averaged over several simulations, with the spread between seeds, the per-seed values and the number of
  seeds where each method wins (not counted for the oracle, nor when the exact TMC filter is present). Seeds
  whose *simulation* fails numerically are set aside and reported. Agent rule 9: a recommendation rests on
  the mean and the spread; a single seed is only indicative.

### Changed
- The `tmc` extra requires `awesometmc>=3.5` with no Python condition: awesomeTMC 3.5 supports Python 3.11
  to 3.14 (3.4 required 3.14), so `markov-ts[all]` brings the four backends on every supported Python.
- The awesomePKF backend imports `awesomepkf` (its import package since awesomepkf 2.18, formerly `prg`) and the
  `pkf` extra requires `awesomepkf>=2.18`.
- pmmforecast is now public (GitHub, and PyPI 0.25.0): new `pmm` extra (`pmmforecast>=0.25`), included in
  `all`, so CI also runs the pmmforecast tests. Its notation and changelog resources, which are not
  installed with the package, point to the GitHub files when the sources are not available.
- The agent answers in the language of the question. Checked with two new bench sets,
  `evals/questions_en.toml` (10 English questions) and `evals/questions_intl.toml` (4 Spanish, 4 Arabic),
  graded with a language criterion (`langue`). With French-only instructions the agent sometimes answered in
  French, copied French result fields, sent forecasting to awesomePMC, and in Arabic or Spanish searched the web
  or local files instead of its own tools. The server instructions now open with a short English header (use
  this server's tools, load them by name; answer in the user's language; insert every figure) and gain a
  language rule, an explicit library-routing rule and a stricter figure rule (opening the PNG does not show it
  to the user). Last campaigns: English 27/30, Spanish/Arabic 19/24 then 9/9 on the three questions that
  had failed, French unchanged (6/6 on a sample).
- The `pmc` extra requires `awesomepmc>=1.7.0`, the first release under the AGPL, so every installed
  backend library is under the same licence as markov-ts.
- Project renamed from `markov-mcp` to **markov-ts** before any public release: distribution, command
  and MCP server `markov-ts`, import package `markov_ts`, output variable `MARKOV_TS_OUTPUT`. The
  resource URIs keep the `markov://` scheme.
- Paper references carry their real status: the awesomeTMC paper is submitted to IEEE TAC, the awesomePKF
  nonlinear paper to IEEE TSP (HAL preprint), the six-smoothers letter to IEEE SPL; papers in preparation
  are labelled as such. `pkf_smooth` now cites the six-smoothers letter. Software (Zenodo) DOIs are in
  a separate `logiciel` field, so that the agent no longer gives one as the article's DOI.
- awesomeTMC outputs include the exact definition of the AB constraint.
- `pmc_estimate` names the initial model and warns that the result depends on it.
- Document corpus: formulas in figure captions are kept as LaTeX instead of MathML.
- Agent rule 3: bibliographic questions start from `markov://ecosysteme` and the `citation` resources (the
  agent used to search the documents for 12–15 turns), and the DOI is always given.
- `matplotlib` is a dependency.

### Fixed
- Loading a one-column CSV: the separator is now read from the header line (pandas' guess split numbers on
  `.` or `-`); a missing column gives an explicit error listing the available ones.
- `pmm_fit` on Y alone no longer reports whether the model is an HMM, which Y alone cannot determine.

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
