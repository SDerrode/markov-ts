# Contributing to markov-ts

## Set-up

```bash
uv venv && uv pip install -e ".[dev]"
uv pip install -e ../pmmforecast     # optional: local pmmforecast sources instead of the PyPI release
pytest && ruff check src tests evals
```

## How the server is organised

```
src/markov_ts/
├── server.py          # builds the MCP server, general agent rules, markov://ecosysteme
├── tooling.py         # explain() decorator (errors reach the agent), shared argument types
├── common.py          # series loading, CSV outputs, warning capture and filtering
├── figures.py         # PNG figures (matplotlib object API), MARKOV_TS_FIGURES
├── documents/         # optional local corpus of manuscripts: build.py (LaTeX -> sections), doc_* tools
└── backends/
    ├── __init__.py    # BACKEND_MODULES + discovery
    └── pmm/           # one backend = one library
        ├── __init__.py    # NAME, DISTRIBUTION, EXTRA, SUMMARY, INSTRUCTIONS, available(), register(mcp)
        └── core.py        # plain-Python facade: library calls → JSON-serialisable dicts
```

## Adding a backend (a new library)

1. Create `src/markov_ts/backends/<name>/` with the same interface as `pmm/`:
   - `available()` returns `(False, reason)` when the library is missing or unusable, so the server still
     starts without it;
   - `register(mcp)` declares the tools (prefix `<name>_`), resources (`markov://<library>/…`) and prompts;
   - `INSTRUCTIONS` holds the rules specific to this library (assumptions, pitfalls).
2. Add the module to `BACKEND_MODULES` and, if the library is on PyPI, an extra in `pyproject.toml`.
3. Keep **all numerical work in the library**. The facade only converts arguments and results, and adds:
   `source` (library function), `article` (paper), `hypotheses`, and a short, cautious interpretation.
4. Wrap every tool with `@explain` and raise `ValueError` with a clear message for invalid or out-of-scope
   requests. Without it, the agent only sees "Error executing tool".
5. Call `finish(result, col, models=[...])` so only library warnings about the returned model reach the agent.
   Tools that produce series add a figure with `figures.attach(result, make, caption)`, which never fails the
   tool.
6. Tests: `tests/test_<name>_backend.py`, skipped when `available()` is false, through the MCP client
   (`mcp.Client(server)`), with reference values from the paper whenever possible. Number the tests after
   the evaluation questions they cover (`test_q11_…`).

## Language

Tool outputs and agent instructions are in French, the language of the project. Code, README and commit
messages are in English.
