# Stet v0.3.0 specification

## Command and configuration

The `stet` console script and `python -m stet` call `stet.cli.main`. Its status is `0` on success, `1` on handled processing errors, `2` on argument parsing errors, and `130` when interrupted. When invoked with no arguments on an interactive TTY (or with `--tui`), Stet launches its Textual interactive console (`stet.tui`). When invoked with CLI flags or `--no-tui` (or on a non-TTY), Stet runs headlessly; a directory with multiple EPUBs presents a naturally sorted selection list, and an explicit EPUB path works without interactive input.

The CLI resolves one URL, API key, model, and optional sampling temperature (`0.0`–`2.0`) per role, plus target language (`English` by default) and edit intensity (`light`, `balanced`, `deep`). Named profiles stored under `profiles` in `config.json` can be selected via `--profile` or `STET_PROFILE` (and managed in the TUI with `/profile`), overlaying top-level stored settings before environment variables and CLI flags. For each value, Stet checks the CLI flag, the process environment variable, `$XDG_CONFIG_HOME/stet/config.json` (default `~/.config/stet/config.json`, stored with `0700`/`0600` permissions on POSIX), and the role fallback. The editor falls back to legacy `LLM_*` environment variables and then built-in defaults. The reviewer inherits resolved editor values, and fidelity inherits resolved reviewer values. Empty role values are treated as unset. Worker count must be positive. `--batch` processes all `.epub` files in an input directory sequentially, and `--bilingual` inserts a `<p class="stet-source">` sibling containing the original text after each modified paragraph.

## EPUB parsing and rendering

The parser reads members directly from the ZIP. It follows the first rootfile in `META-INF/container.xml`, resolves OPF manifest references as relative URL paths, and reads local HTML documents referenced by the spine. It skips EPUB 3 navigation entries and processes a repeated chapter member once. If a usable spine is absent, it sorts HTML filenames naturally, with paths as the tie-breaker. If a spine exists but identifies no editable HTML member, the CLI reports that the book has no editable chapters.

The document parser reads XHTML as XML with external entity resolution disabled. Legacy HTML can fall back to HTML parsing. Editable text is collected from the body at block and explicit line-break boundaries, excluding script, style, SVG, and math text. Output applies accepted changes to the corresponding text nodes. Equal text stays in its original element, and changed spans are distributed across nearby text nodes. Structural elements, links, attributes, and resources are carried through. A rewritten document can differ in serialization and the precise extent of inline emphasis after substantial rephrasing.

## Model calls and decisions

Each selected chapter starts with the editor (automatically split into paragraph-boundary chunks when exceeding `max_chunk_tokens`, passing read-only overlap context from the preceding chunk for continuity). An edit with an empty result, a different paragraph count, or a deterministic guardrail violation (length-ratio bounds, intensity-based similarity floor, dropped numbers, or missing glossary terms) receives corrective feedback naming the offending paragraph. An empty string at one paragraph position can remove a watermark while preserving the document's element structure. Style review compares the original and the current edit per chunk (when chunked) with randomized A/B ordering to eliminate position bias. When enabled, fidelity checks an edit per chunk (when chunked) and reports `issue_type` and chapter-global `flagged_paragraphs`. Each failed content attempt sends feedback to the editor along with the source chapter; when a chapter is chunked and specific paragraphs are flagged, only the affected chunk(s) are re-edited. Optional style-guide instructions (`--style-guide`, `STYLE_GUIDE`, `config.json`, or `/style`) are appended to editor, review, and fidelity system prompts. After three rejected attempts, the source chapter is used in the output.

All roles use structured Chat Completions. Each request uses a 300-second timeout setting and at most three API attempts, including the first, for transport failures, timeouts, rate limits, and HTTP 502, 503, or 504. Retries honor numeric `Retry-After` headers (capped at 60 seconds) when present and otherwise wait one or two seconds. Invalid response schemas, model refusals, and fatal API errors end the run. Application diagnostics omit provider error bodies and request text. When a sampling temperature (`0.0`–`2.0`) is configured for a role, it is passed to Chat Completions; otherwise the provider default is used. API token usage (`prompt_tokens`, `completion_tokens`, `total_tokens`, and request counts) is tracked per client and summarized after a run or written to an optional Markdown/JSON audit report (`--report` / `/report`). `--dry-run` (and `/estimate`) computes chapters, chunks, estimated input tokens, and minimum requests without calling any model. Endpoint model discovery (`list_models`) and the console's `/test` command query `<base_url>/models` with a 10-second timeout and no retries.

## Concurrency and persistence

A worker handles one chapter's editor and enabled checks. When resume is enabled, completed chapter results are recorded atomically to a sidecar checkpoint file (`<output>.stet-checkpoint.json`) keyed by source SHA-256 and cleared once the output EPUB is published. The main thread waits for all selected chapters and applies their decisions in one archive update. The output starts from the source by default or from the previous result with `--no-copy`. In either case, selected chapters are rendered from the source to avoid accumulating changes across runs. Rejected edits restore those chapters to source bytes. Remaining entries are copied from the baseline archive. In update mode, Stet checks the ordered archive member list and the checksums of resources outside the editable chapters against the source.

The repository writes a temporary file beside the output and replaces the destination after the ZIP closes successfully. A failed operation removes its temporary file and preserves any existing destination. Source/output aliases are rejected. Use a single writer per output path.

## Source layout

| Module | Responsibility |
| --- | --- |
| `stet.cli`, `stet.config` | Entry points, TUI dispatch, book selection, option validation, and XDG/env/CLI configuration |
| `stet.tui` | Interactive Textual console, modals, slash commands, and live progress display |
| `stet.domain`, `stet.epub` | Book and chapter data, reading order, and document text mapping |
| `stet.models`, `stet.prompts`, `stet.llm` | Structured responses, prompts, and API requests |
| `stet.services`, `stet.pipeline`, `stet.guards`, `stet.chunking`, `stet.glossary`, `stet.checkpoint` | Editing, bias-free review, fidelity, deterministic guards, chunking, glossary, checkpoint/resume, and chapter orchestration |
| `stet.repository` | Destination validation and atomic archive writes |
