# Stet v0.1.0 specification

## Command and configuration

The `stet` console script and `python -m stet` call `stet.cli.main`. Its status is `0` on success, `1` on handled processing errors, `2` on argument parsing errors, and `130` when interrupted. A directory with multiple EPUBs presents a naturally sorted selection list. An explicit EPUB path works without interactive input.

The CLI resolves one URL, API key, and model per role. For each value, Stet checks the role flag, the role environment variable, and the role fallback. The editor falls back to the legacy `LLM_*` environment variable and then its built-in default. The reviewer inherits resolved editor values, and fidelity inherits resolved reviewer values. Empty role values are treated as unset. Worker count must be positive.

## EPUB parsing and rendering

The parser reads members directly from the ZIP. It follows the first rootfile in `META-INF/container.xml`, resolves OPF manifest references as relative URL paths, and reads local HTML documents referenced by the spine. It skips EPUB 3 navigation entries and processes a repeated chapter member once. If a usable spine is absent, it sorts HTML filenames naturally, with paths as the tie-breaker. If a spine exists but identifies no editable HTML member, the CLI reports that the book has no editable chapters.

The document parser reads XHTML as XML with external entity resolution disabled. Legacy HTML can fall back to HTML parsing. Editable text is collected from the body at block and explicit line-break boundaries, excluding script, style, SVG, and math text. Output applies accepted changes to the corresponding text nodes. Equal text stays in its original element, and changed spans are distributed across nearby text nodes. Structural elements, links, attributes, and resources are carried through. A rewritten document can differ in serialization and the precise extent of inline emphasis after substantial rephrasing.

## Model calls and decisions

Each selected chapter starts with the editor. An edit with an empty result or a different paragraph count receives corrective feedback. An empty string at one paragraph position can remove a watermark while preserving the document's element structure. Style review compares the original and the current edit. When enabled, fidelity checks an edit that passes the preceding checks. Each failed content attempt sends feedback to the editor along with the source chapter. After three rejected attempts, the source chapter is used in the output.

All roles use structured Chat Completions. Each request uses a 300-second timeout setting and at most three API attempts, including the first, for transport failures, timeouts, rate limits, and HTTP 502, 503, or 504. Retries wait one or two seconds. Invalid response schemas, model refusals, and fatal API errors end the run. Application diagnostics omit provider error bodies and request text.

## Concurrency and persistence

A worker handles one chapter's editor and enabled checks. The main thread waits for all selected chapters and applies their decisions in one archive update. The output starts from the source by default or from the previous result with `--no-copy`. In either case, selected chapters are rendered from the source to avoid accumulating changes across runs. Rejected edits restore those chapters to source bytes. Remaining entries are copied from the baseline archive. In update mode, Stet checks the ordered archive member list and the checksums of resources outside the editable chapters against the source.

The repository writes a temporary file beside the output and replaces the destination after the ZIP closes successfully. A failed operation removes its temporary file and preserves any existing destination. Source/output aliases are rejected. Use a single writer per output path.

## Source layout

| Module | Responsibility |
| --- | --- |
| `stet.cli`, `stet.config` | Entry points, book selection, option validation, and role configuration |
| `stet.domain`, `stet.epub` | Book and chapter data, reading order, and document text mapping |
| `stet.models`, `stet.prompts`, `stet.llm` | Structured responses, prompts, and API requests |
| `stet.services`, `stet.pipeline` | Editing, review, fidelity, and chapter orchestration |
| `stet.repository` | Destination validation and atomic archive writes |
