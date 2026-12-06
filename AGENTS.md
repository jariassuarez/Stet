# Development Guide

Stet is a Python 3.12+ command-line tool that edits translated English EPUBs
with OpenAI-compatible models. Package code lives in `src/stet/`, tests in
`tests/`, and project documentation in `docs/`. Development uses uv, pytest,
Ruff, and mypy and targets the `develop` branch.

This guide is the working agreement for humans and AI agents. It applies to
every change, including refactors. The [requirements](docs/requirements.md)
define acceptance criteria, the [implementation specification](docs/specification.md)
describes the architecture and behavior, and the [development guide](docs/development.md)
covers setup and releases. Record decisions that change documented behavior in
the relevant specification and explain their tradeoffs in the pull request.

## Engineering principles

These principles apply to every change. Explain any exception in the pull request.

| Principle | Why it matters for AI coding | What it means in Stet |
| --- | --- | --- |
| **KISS — Keep It Simple** | Limits unnecessary complexity. | Choose the smallest design that satisfies the acceptance criteria. |
| **DRY — Don't Repeat Yourself** | Keeps duplicated rules from diverging. | Reuse the existing configuration resolution, chapter processing, EPUB rendering, and test fixtures. Keep each rule in one place. |
| **SOLID** | Keeps responsibilities and contracts maintainable. | Give the CLI, pipeline, model clients, and archive code distinct responsibilities. Extend existing protocols or composition when a concrete use case warrants it. |
| **Separation of concerns** | Keeps user interaction, editing policy, and I/O independent. | Put command handling in the CLI, correction and review policy in orchestration, and model, EPUB, and filesystem I/O in their respective modules. |
| **YAGNI — You Aren't Gonna Need It** | Keeps the change focused on what was requested. | Leave optional capabilities and speculative generalizations out of the implementation. Record deferred items as non-goals when they affect scope. |

Apply KISS and YAGNI in design, DRY in implementation and refactoring, and SOLID
and separation of concerns when checking boundaries. Review all five before merging.

## Non-negotiables

1. **Specification first.** State the requirement, acceptance criteria, constraints,
   and relevant edge cases. Ask when ambiguity changes the expected behavior.
2. **Test-driven development.** For behavior changes and bug fixes, write or extend
   the smallest regression test first. Run it and verify that it fails for the
   expected reason. Implement the smallest passing change. Refactor with tests green.
3. **Small, incremental changes.** Keep one concern per change. Separate behavior
   changes, refactors, formatting, and dependency updates when they are independent.
4. **Preserve behavior.** Keep existing entry points, configuration precedence,
   and EPUB behavior unless the requirements change them. Verify behavior before
   and after refactoring.
5. **Keep tests meaningful.** Fix the cause of failures. Never weaken assertions,
   add skips, loosen tolerances, or mock away tested behavior to pass a check.
6. **Report actual verification.** Record the commands run, exit statuses, and
   relevant failure output. Report any check or assumption that remains unverified.
7. **Review the entire diff.** Inspect staged, unstaged, and relevant untracked
   files. Explain architecture tradeoffs and known limitations in the final report.
8. **Apply the engineering principles.** Reuse existing behavior, preserve
   module boundaries, and keep the implementation within the specified scope.

## Branch and pull-request policy

- Start from an up-to-date `develop` branch. Open work in a short-lived branch
  such as `feat/<topic>`, `fix/<topic>`, `refactor/<topic>`, `test/<topic>`,
  `docs/<topic>`, or `chore/<topic>`. Target `develop` with the pull request.
- Use `main` for releases and explicitly requested updates to the release branch.
  Promote verified changes from `develop` through a pull request.
- Include the specification and acceptance criteria, engineering-principles check,
  RED command and result for behavior changes, implementation summary, validation
  commands and exit statuses, documentation updates, architecture tradeoffs, and
  unverified assumptions in the pull request description.
- Require the GitHub Actions matrix on Python 3.12, 3.13, and 3.14 to pass before
  merging into `develop` or `main`. It runs Ruff lint and format checks, strict
  mypy, pytest with the 75% coverage floor, package builds, and wheel installation
  and CLI smoke checks. Keep the existing gates enabled.

## Six-stage workflow

### 1. Understand

- Restate the requirement and acceptance criteria. Read the affected code,
  tests, and documentation before editing.
- Identify affected entry points, interfaces, configuration, and documentation.
  Record relevant edge cases, error paths, and non-goals.
- Check constraints such as Python support, EPUB compatibility, model endpoint
  requirements, worker concurrency, and backward compatibility.

### 2. Design

- For non-trivial work, plan responsibilities, interfaces, and dependency
  direction before coding.
- Check the design against the engineering principles and architecture rules
  below. Reuse an existing boundary when it fits the contract.
- Discuss relevant alternatives and tradeoffs for cross-module or public
  interface changes. Add abstractions only for a demonstrated use case.

### 3. Test (RED)

- For a behavior change or bug fix, add or extend the smallest test that
  expresses the desired outcome. Use a unit test for logic and an integration
  test when the boundary itself matters.
- Run the targeted test and verify it fails because of the behavior being
  changed. Resolve fixture, import, and setup errors before recording RED.

### 4. Implement (GREEN)

- Make the smallest production change that passes the test.
- Reuse existing services, validators, model protocols, and fixtures. Inject
  clients and persistence at the existing composition points.
- Keep unrelated renames and reformatting out of the change. Justify and lock
  any new dependency.

### 5. Refactor

- With tests green, remove duplication, improve names, and simplify the
  implementation. Recheck responsibilities and dependency direction.
- Preserve behavior during refactoring. Return to RED if the refactor exposes a
  separate behavior change that the specification requires.

### 6. Validate

- Run targeted tests, then the full suite, Ruff lint and format checks, and
  strict mypy.
- Check the lockfile and run the dependency audit when dependencies or
  packaging change. Build the distribution and smoke-test both entry points
  after packaging changes.
- Review the complete diff, including configuration, generated files, and
  relevant untracked files. Report what changed, verification commands and
  exit statuses, documentation updates, tradeoffs, and unverified assumptions.

## Architecture rules

Keep components focused and dependencies directed toward the domain and the
contracts used by their callers. Keep the application free of import cycles.

### Boundaries

| Module | Responsibility |
| --- | --- |
| `src/stet/cli.py`, `src/stet/config.py` | Parse CLI arguments and resolve configuration. The CLI composes the services and translates handled failures into exit statuses. |
| `src/stet/domain.py` | Represent books and chapters without file, network, or CLI calls. |
| `src/stet/pipeline.py`, `src/stet/services.py` | Orchestrate chapter ranges, worker concurrency, correction, review, and fidelity. Inject model clients into services and pass the repository to the pipeline. |
| `src/stet/llm.py`, `src/stet/models.py`, `src/stet/prompts.py` | Keep the `LLMClient` protocol, OpenAI transport and request retries, validated response schemas, and prompts at the model boundary. |
| `src/stet/epub.py` | Resolve EPUB package paths and reading order, extract editable text, and apply edits to existing HTML or XHTML markup. |
| `src/stet/repository.py` | Validate the output destination, preserve archive members, and publish updates atomically. |
| `src/stet/utils.py` | Keep generic helpers here. Leave editing policy and archive behavior in their owning modules. |

### Separation of concerns

- **CLI and configuration.** Keep `stet`, `python -m stet`, and the checkout
  launcher routed through `stet.cli.main`. Resolve settings once and preserve
  CLI, environment, `.env`, and role fallback precedence.
- **Orchestration and domain.** Keep chapter selection, accepted and rejected
  edits, and worker policy in the pipeline and services. Route corrective
  feedback through the editor. Keep the source chapter after all content
  attempts are rejected.
- **I/O and data access.** Keep OpenAI and filesystem details at their
  boundaries. Preserve the source EPUB, untouched archive members, and chapter
  markup. Keep publication atomic and preserve existing output on failure.

### SOLID, pragmatically

- **Single responsibility.** Give modules and classes one reason to change.
  Split by responsibility when a real boundary emerges.
- **Open/closed.** Use the existing `LLMClient` contract and service composition
  to add model implementations. Keep provider-specific behavior inside the adapter.
- **Liskov substitution.** Model implementations and test doubles honor the
  documented response, return type, and error contracts.
- **Interface segregation.** Keep interfaces focused on their consumers'
  requirements. Avoid adding provider or archive internals to shared contracts.
- **Dependency inversion.** Inject model clients and repositories through the
  existing constructors. Use temporary files and fixture EPUBs to test real I/O.
- Apply the rule of three to repeated code before extracting a general
  abstraction. Introduce a new layer only when a concrete use case justifies it.

## Testing rules

- Add tests under `tests/` using the existing `test_*.py`, `Test*`, and
  `test_*` naming conventions. Reuse shared fixtures in `tests/conftest.py`
  and sample EPUBs in `tests/fixtures/`.
- Prefer deterministic tests. Mock the model or HTTP boundary. Use real local
  files and archives for EPUB parsing, preservation, and persistence tests.
- Test observable behavior and contracts. Assert call order only when the
  interaction order is part of the contract. Every bug fix needs a regression test.
- Run local integration tests in the default suite. Use `integration` for
  multi-component tests and `external` for tests requiring a live service or
  network. Document the prerequisites of external tests and report missing
  prerequisites explicitly.
- Run `external`, `slow`, and `benchmark` tests explicitly when the change
  requires them. The default suite filters out those three markers.
- Use coverage to find missing cases. Maintain the configured 75% floor for
  combined statement and branch coverage of `stet`.

## Quality and security rules

- Validate CLI arguments, configuration, EPUB inputs, and model responses at
  their boundaries. Reuse existing validation and error paths.
- Handle failures explicitly. Preserve exception causes where useful, avoid
  success statuses on failure, and keep provider response bodies out of diagnostics.
- Leave credentials in environment variables, `.env`, or injected settings.
  Keep credentials and book or model payloads out of logs. Use synthetic
  credentials and sample text and responses in fixtures.
- Annotate source functions and public interfaces. Keep strict mypy enabled
  for `src/stet/` and `src/main.py`.
- Use the setuptools build backend in `pyproject.toml`, keep distributable code
  in `src/stet/`, and preserve `py.typed`. Declare runtime dependencies in
  `[project.dependencies]` and development tools in the `dev` dependency group.
  Document dependency changes and update `uv.lock` with `uv lock`.
- Update the README, requirements, and implementation specification where a
  change affects public behavior, configuration, or acceptance criteria. Use
  the development guide for release preparation and artifact publication.

## Required commands

Run from the repository root with uv 0.11 or newer.

```bash
uv sync --locked
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked mypy
uv run --locked pytest tests/test_epub.py -q --no-cov
uv run --locked pytest -q
```

Choose the targeted test file for the change. The full test command enforces
the configured coverage threshold. Pre-commit runs the same lint, format, type,
and full test checks.

For dependency and packaging changes, check the lockfile, audit the locked
runtime dependencies, and build the package.

```bash
uv lock --check
stet_audit_requirements="$(mktemp)"
uv export --locked --format requirements-txt --no-dev --no-emit-project -o "$stet_audit_requirements"
uvx pip-audit@2.9.0 --no-deps --disable-pip -r "$stet_audit_requirements"
uv build
```

- Treat Ruff's enforced rules as a baseline. Fix findings in code and document
  the reason for any narrowly scoped exception. Keep strict mypy enabled.
- Audit commands need access to the package index and advisory service. Report
  when either service is unavailable.
- Marked tests use explicit selection, for example
  `uv run --locked pytest -m "slow or benchmark" --no-cov`. Record unavailable
  live endpoints or credentials when an external check is relevant.

## Definition of done

- [ ] The specification, acceptance criteria, constraints, and relevant edge cases are stated.
- [ ] For behavior changes, the regression test was observed failing for the expected reason.
- [ ] The implementation is the smallest change that satisfies the requirements.
- [ ] Relevant targeted tests and the full suite passed with their assertions and coverage checks intact.
- [ ] Ruff lint, Ruff formatting, and strict mypy checks passed.
- [ ] Relevant dependency, audit, and package checks ran, or the report identifies an unavailable check and why.
- [ ] Documentation reflects any change to public behavior, configuration, or architecture.
- [ ] The full diff was reviewed for unrelated changes, duplicate logic, and boundary violations.
- [ ] Input and failure paths were checked. Source EPUBs, output consistency, and credentials were protected.
- [ ] The report lists results and exit statuses, architecture tradeoffs, known limitations, and anything unverified.
