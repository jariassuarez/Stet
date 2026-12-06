# Stet requirements

| ID | Requirement | Acceptance |
| --- | --- | --- |
| R1 | Install Stet as a Python package on Python 3.12 or newer. Provide a `stet` command, Python module entry point, and version output. | Build a wheel and source distribution, install the wheel in a clean environment, and run both entry points. Run CI on Python 3.12, 3.13, and 3.14. |
| R2 | Accept a single EPUB or select a book from a directory. Apply editor, reviewer, and fidelity settings from the CLI, environment, and working-directory `.env` with documented precedence. | Exercise explicit paths, missing input, role defaults, CLI overrides, and invalid worker settings. |
| R3 | Use EPUB package reading order when available and deterministic filename order otherwise. Resolve local chapter links within the archive. Keep book resources and chapter markup when writing accepted edits. | Test an encoded manifest URI, navigation entries, missing spine, inline markup, and unchanged archive members. |
| R4 | Ask the editor for one result per input paragraph. Support style review and fidelity as independently selectable checks. Apply feedback through the editor and preserve the original chapter when all content attempts are rejected. | Mock accepted and rejected edits, invalid paragraph counts, and each check independently. |
| R5 | Accept zero-based chapter ranges and bound parallel processing by worker count. Allow updating an existing result from the same source. | Exercise an exclusive end index, start-to-end processing, range validation, and partial updates. |
| R6 | Preserve source bytes and publish output as a whole after successful processing. Keep an existing output intact on a failed run. | Reject source/output aliases and trigger an error during an archive update. |
| R7 | Retry transient model requests with a finite attempt budget, fail clearly on fatal input or request errors, and omit keys and model payloads from application diagnostics. | Test retry limits, authentication headers in a mocked HTTP request, and debug logs. |
| R8 | Enforce locked dependencies, linting, formatting, strict source typing, reproducible tests, and at least 75% combined statement and branch coverage. | Run the documented checks and CI with the checked-in lockfile. |
