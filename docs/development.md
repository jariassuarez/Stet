# Developing Stet

Install Python 3.12 or newer and uv 0.11 or newer. Runtime and contributor dependencies are declared in `pyproject.toml`, and `uv.lock` records the resolved versions.

```bash
uv sync --locked
uv run --locked pre-commit install
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked mypy
uv run --locked pytest
```

Ruff checks Python code for correctness, imports, naming, simplification, and supported Python idioms. Ruff formats source and tests with a 120-character line length. Its line-length lint rule is disabled so that prose literals and URLs can remain intact. Mypy runs in strict mode on installed code and the checkout launcher. Tests use strict pytest marker validation and enforce at least 75% statement and branch coverage together.

Local integration tests use fixture EPUBs and mocked endpoints. The default suite also runs these tests. Tests marked `external`, `slow`, or `benchmark` are opt-in. To run the local integration tests in isolation:

```bash
uv run --locked pytest -m integration --no-cov
```

Use fixtures for EPUB behavior and provide mocked HTTP or service responses for model behavior. Keep the tests reproducible without models, API credentials, or network access. If dependency declarations change, run `uv lock` and commit the updated lockfile.

## Build and release

GitHub Actions runs checks and installs the built wheel on Python 3.12, 3.13, and 3.14. Build the release artifacts locally:

```bash
uv build
```

Set the version in `pyproject.toml`, refresh `uv.lock`, and update `CHANGELOG.md`. Push the verified change to `develop` and merge it into `main` through a pull request after CI passes. Tag the resulting `main` commit with `v` followed by the package version. Create a GitHub release for that tag and attach the wheel and source distribution built from that commit.
