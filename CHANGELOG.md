# Changelog

## v0.1.0

- Install Stet as a Python package with a `stet` command. Run the existing checkout launcher or `python -m stet` as alternatives.
- Edit selected chapters with configurable editor, reviewer, and fidelity models. Retry rejected edits through the editor and keep source text if checks still reject the result.
- Resolve EPUB chapter order using package metadata, preserve chapter markup, and write corrected books atomically. Continue a range in an existing output with `--no-copy`.
- Add strict Ruff, mypy, and pytest checks, branch coverage, GitHub Actions, and contributor and user documentation.
