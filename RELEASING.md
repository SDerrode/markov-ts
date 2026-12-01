# Releasing markov-mcp

The distribution is `markov-mcp` on PyPI and the import package is `markov_mcp`. The server is listed in the
[official MCP Registry](https://registry.modelcontextprotocol.io) as `io.github.SDerrode/markov-mcp`.

Publication runs on GitHub with [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/)
(`.github/workflows/publish.yml`): no API token is stored. Pushing a tag publishes nothing. A **published
GitHub Release** uploads to PyPI, and a manual run of the workflow uploads to TestPyPI. The workflow checks
that the tag is exactly `v` + `markov_mcp.__version__`.

## One-time set-up

1. **GitHub repository** `SDerrode/markov-mcp` (public), default branch `main`.
2. **Trusted publishers** (pending publishers until the first upload):

   | Field | PyPI | TestPyPI |
   |---|---|---|
   | Project name | `markov-mcp` | `markov-mcp` |
   | Owner / repository | `SDerrode` / `markov-mcp` | `SDerrode` / `markov-mcp` |
   | Workflow | `publish.yml` | `publish.yml` |
   | Environment | `pypi` | `testpypi` |

3. **GitHub environments** `pypi` and `testpypi` (*Settings → Environments*). Recommended for `pypi`:
   required reviewer = yourself and a deployment tag rule `v*`.
4. **Zenodo**: switch `SDerrode/markov-mcp` on in Zenodo's GitHub settings. Every later published release
   gets a DOI, using the metadata of `.zenodo.json` (keep it in step with `CITATION.cff`).
5. **MCP Registry CLI**: install `mcp-publisher` (see the
   [registry quickstart](https://modelcontextprotocol.io/registry/quickstart)).

## Release checklist (version `X.Y.Z`)

1. `__version__ = "X.Y.Z"` in `src/markov_mcp/__init__.py` (single source of truth).
2. `CHANGELOG.md`: add the `X.Y.Z` section with the date.
3. `CITATION.cff`: `version` and `date-released`; `server.json`: both `version` fields.
4. Full local test suite, with every backend library installed:
   `pytest -m "slow or not slow"` and `ruff check src tests`.
5. Commit, push `main`, wait for a green CI.
6. Tag `vX.Y.Z` and push the tag; wait for a green CI on the tag.
7. Optional dry run: *Actions → Publish to PyPI → Run workflow → testpypi*.
8. Create and **publish** the GitHub Release for the tag. The workflow then uploads to PyPI (after your
   approval if the environment requires it). Zenodo archives the release.
9. **MCP Registry** (after the PyPI upload: the registry checks the `mcp-name` line of the README published
   on PyPI):

   ```bash
   mcp-publisher validate      # checks server.json against the current schema
   mcp-publisher login github
   mcp-publisher publish
   ```

   If `validate` complains about the `$schema` URL, regenerate the file with `mcp-publisher init` and copy
   back the fields of the current `server.json`.
