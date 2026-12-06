# Stet contributor instructions

## Packaging and dependencies

- Write Python 3.12-compatible code. CI checks Python 3.12, 3.13, and 3.14.
- Use uv 0.11 or newer and install with `uv sync --locked`. Declare runtime requirements in `[project.dependencies]` and development tools in the `dev` dependency group. Update `uv.lock` with `uv lock` when dependency declarations change.
- Use the setuptools build backend configured in `pyproject.toml`. Keep distributable code in `src/stet/`, preserve the `py.typed` marker, and keep the `stet` and `python -m stet` entry points working through `stet.cli.main`.

## Code and tests

- Keep strict mypy checks passing for application code and the checkout launcher. Type function signatures and validate external data at the EPUB, configuration, and model boundaries.
- Follow the Ruff lint and formatting rules in `pyproject.toml`. Organize imports, keep functions focused, and fix violations in the code. Keep any necessary lint exception narrow and document its reason.
- Put tests in `tests/` using the `test_*.py`, `Test*`, and `test_*` naming conventions. Use local EPUB fixtures and mocked model calls. Mark live-service tests `external`, long-running tests `slow`, and performance tests `benchmark`. Local integration tests run by default.
- Maintain at least 75% combined statement and branch coverage of the `stet` package. Add a focused regression test for behavior changes that the existing suite does not cover.
- Preserve source EPUBs, untouched archive members, and chapter markup. Keep output writes atomic and preserve CLI configuration precedence. Route feedback through the editor, and keep source text when all correction attempts are rejected. Keep credentials and model payloads out of logs.

Run the local checks before submitting changes. Pre-commit runs the same tools.

```bash
uv sync --locked
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked mypy
uv run --locked pytest
```

## Documentation and releases

- Update the relevant parts of the [README](README.md), [requirements](docs/requirements.md), and [specification](docs/specification.md) when behavior or configuration changes.
- Follow the [development guide](docs/development.md) for builds and releases. Push changes to `develop` and merge into `main` through a pull request after CI passes. For a release, tag the verified `main` commit and attach the wheel and source distribution to the GitHub release.
