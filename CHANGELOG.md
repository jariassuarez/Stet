# Changelog

## v0.8.0

Correction remains the default. To translate a book, select `/mode translation` in the console or pass `--mode translation --language French` on the command line.

- Skip the paragraph style reviewer in translation mode so it cannot replace translated passages with the source. Keep fidelity checks and manual review available.
- Learn character and place names from accepted chapters and manual commits. View saved terms with `/glossary`. Manual entries take precedence, and learned translations stay separate by target language.
- Record the reason for every rejected attempt and the final decision in `<output>.epub.stet.log`. Mark failed translations in red and retry them on compatible resume. A fresh partial EPUB shows a retry notice for a failed chapter. The CLI exits with status 1 for an incomplete translation.
- Match learned names by source capitalization and allow French articles to change with the sentence. Repair all locally flagged translation paragraphs in a pass and check the whole chapter again.
- Double-click a completed chapter and choose **Re-edit** during or after an automatic run. Keep the previous result if the replacement fails.
- Open active and completed chapters while processing continues. Follow the colored rows and console messages as each chapter moves through editing and review.
- Read the output EPUB as chapters finish. Automatic runs publish after each accepted chapter. Manual review still waits for your commit.
- Recall commands with ↑ and ↓. Reopen chapters after cancellation without bracketed text breaking the review screen.
- Keep paragraphs aligned and suppress reasoning on local Gemma 4 E4B. Bound editor output to 6,144 tokens per request and reject truncated responses. Improve checks for copied prose, numbers, links and ruby text, and send retry feedback to the affected paragraphs.

**Upgrading from v0.7.0**  Finish any in-progress run before upgrading if you need to resume its checkpoint. Checkpoints are version-specific. To continue from a known chapter in an existing output EPUB, use `--no-copy --initial N` with the same source and output directory. Chapter numbers start at zero.

## v0.7.0

- Filter manual review to changed paragraphs, jump between fidelity flags, and revise proposed text before committing.
- Resume interrupted manual reviews with their original diagnostics and confirmed choices. Automatic and manual resume check that the run settings still match.
- Show EPUB 2 and EPUB 3 navigation titles in the chapter list. Exclude individual sections with `/skip` or the repeatable `--skip-chapter` flag.

## v0.6.1

- **EPUB bilingual output:** insert `<p class="stet-source">` inside list, table, and description containers, before loose block tail text, after top-level inline runs, and from comments, entities, or processing instructions without dropping the XHTML namespace or reversing paragraph order.
- **Cancellation and checkpoints:** check cooperative cancellation before every model request and at review/chunk boundaries, stop waiting for in-flight workers on cancel or worker error, clear only the checkpointed chapters published by a partial range, and ignore corrupt, unreadable, non-UTF-8, empty-hash, or non-ASCII-keyed checkpoints.
- **Guardrails:** detect CJK-adjacent numbers and English ordinals/units, preserve three-decimal floats instead of treating them as thousands-grouped integers, compare dominant Unicode scripts so same-script non-Latin edits keep their similarity floors, treat tied stopword scores as uncertain, and match digit-bounded glossary terms in CJK text.
- **Configuration and I/O:** reject missing `--glossary` files, ignore whitespace-only worker/chunk/temperature overrides, let an explicit empty `--style-guide` clear env/stored guides, preserve existing parent directory permissions in owner-only atomic writes, and return no EPUBs for unreadable directories.
- **TUI safety:** reset cached per-book run state on book/profile switches, block review modals and priority shortcuts during active runs or behind open modals, escape user/path/exception/model text before Rich markup, resolve inherited reviewer/fidelity settings from effective parent values, preserve bilingual/update-language/resume flags across `/profile use`, and clear stale glossaries when a new book's glossary cannot load.
- **Reports and repository:** escape Markdown table delimiters and flatten multiline retry feedback, and reject negative or out-of-range chapter indices in repository updates.

## v0.6.0

- **Paragraph-by-paragraph independent style review:** `ReviewService.review()` now evaluates each changed non-empty paragraph independently against its original (with randomized A/B ordering to prevent position bias) and selects the better-written version at every paragraph position; `fidelity` then evaluates the resulting chapter (aggregating flagged paragraphs across all chunks) and gives the final verdict.
- **Deterministic guards & LLM reliability:** Fix CJK glossary enforcement (avoiding `\b` word-boundary failures on non-space-delimited scripts), expand cross-language Latin translation detection and length bounds beyond English, preserve decimal precision in number normalization (`1.5` vs `15`, `1.50` == `1.5`), reject mass paragraph blanking, localize chunk-targeted feedback indices cleanly, extract JSON resiliently from prose-wrapped non-structured responses, and raise `RequestCancelledError` / `PipelineCancelledError` cleanly when cancelled during retry backoff.
- **TUI concurrency, safety & CLI parity:** Snapshot `SessionState` for background workers, block state-mutating slash commands while a run is active, track and make single-chapter `/review N`, `/retry N`, `/diff N`, and `/glossary scan --ai` cancellable, preserve other chapters on `/review N`, signal active events in `on_unmount` to prevent teardown deadlocks, escape Rich markup in `DiffPreviewModal` and console logs, validate `BookSelectModal` ranges transactionally before mutating state, preserve fresh-copy semantics on first manual-review commit, allow keyless local model fetching, forward `--bilingual`, `--update-language`, and `--no-resume` to `--tui`, and add bilingual/language-metadata switches to `OptionsModal`.
- **EPUB, repository, config & DRY refactors:** Harden `container.xml`/OPF XML parsing with `lxml` (`resolve_entities=False, no_network=True`), support full BCP-47 region/script subtags (`pt-BR`, `zh-Hans`) with warning on unrecognized languages, insert bare-`<body>` bilingual source paragraphs in place, fix `--preset` precedence and prevent `"lm-studio"` API key leakage to cloud presets, disambiguate per-book glossary paths, deduplicate atomic file writes, range validation, glossary prompt formatting, version lookup, EPUB discovery, and modal role panes, and sync `docs/specification.md`.

## v0.5.2

- Fix randomized `ReviewService` verdicts so `TEXT A` / `TEXT B` labels in `comparison`, `reasoning`, and `recommendation` are swapped consistently with `better`, and fix flaky TUI review test double.
- Fix TUI `/range` out-of-bounds validation so invalid ranges can no longer crash `_populate_for_run()` and deadlock `_pipeline_running`, reject invalid `/opinion` and `/fidelity` arguments, preserve `structured_output` across TUI runs and `/save`, marshal worker-thread state updates onto the main thread, and make `/retry` honor `--no-copy` and invalidate cached reviews.
- Fix `--preset` precedence so preset model and API key override stored `config.json` consistently without leaking `"lm-studio"` to cloud presets, catch `PackageNotFoundError` in CLI `--version`, and forward `--structured-output` and `--glossary` to `--tui`.
- Fix `--no-copy` after `--update-language` (allow OPF path in `mutable_paths`), preserve forward order for `<br/>`-separated and bare-`<body>` bilingual `<p class="stet-source">` insertions, and fall back to filename sorting when an OPF `<spine>` matches zero HTML files.
- Fix deterministic guard false positives on localized numbers (`1,000` vs `1.000`, `3.5` vs `3,5`), glossary substring matches (use word boundaries), and Latin-to-Latin translations; add chunk-local index hints on multi-paragraph targeted retries; validate resumed checkpoint paragraph counts and empty chapters; and make `retry_api_call` backoff interruptible on cancellation.

## v0.5.1

- Decompose the interactive TUI into focused modules (`stet.tui.commands`, `stet.tui.clients`, and `stet.tui.review`) while preserving all public imports and CLI/TUI behavior.
- Route single-chapter manual review (`/review <chapter>` / double-click) through `BookCorrectionPipeline` instead of duplicating correction, guard, reviewer, and fidelity orchestration.
- Unify chapter commit handling across `/commit` and `ParagraphReviewModal` so `--no-copy` is consistently honored, and reuse canonical `parse_temperature` validation across config, modals, and `/temp`.
- Simplify `BookCorrectionPipeline` by replacing the nested tuple feedback return with `_EvaluationResult`, deduplicating review/fidelity execution, and splitting `run()` into focused phase helpers.

## v0.5.0

- Add interactive **Manual Review** mode in the TUI (`Ctrl+O` -> Manual review, `/review on|off|<chapter>`, persisted in `config.json`) that runs Editor, Guards, Reviewer, and Fidelity on each worker batch, then pauses before editing the next batch until you review and commit.
- Double-clicking (or pressing `Enter` on) any finished chapter in the Chapters table opens a scrollable, paragraph-by-paragraph side-by-side diff modal (`ParagraphReviewModal`) with Original on the left and Edited on the right, word-level diff highlights, full **Reviewer** and **Fidelity** verdicts (including `FLAGGED BY FIDELITY` paragraph badges), per-paragraph `Accepted ✓` / `Original ↺` toggles, `Escape` to return to the main screen without modifying the EPUB, and `Commit chapter` (or `/commit` for the batch).

## v0.4.0

- Add read-only previous-chunk overlap context (`DEFAULT_CHUNK_OVERLAP = 2`) for continuity across chunk boundaries, chunk-aligned style review and fidelity checks with global paragraph index offsetting, and targeted chunk-only re-editing when deterministic guards or fidelity flag specific paragraphs.
- Add per-book and CLI style guides (`--style-guide PATH`, `STYLE_GUIDE`, `config.json`, and `/style [text|file <path>|clear]` in the console) injected into editor, review, and fidelity system prompts.
- Add actual API token usage tracking (`TokenUsage` / `usage_snapshot()`), numeric `Retry-After` header support on transient rate-limit and gateway retries, dry-run workload/token estimation (`--dry-run` / `/estimate`), and atomic Markdown/JSON post-run audit reports (`--report PATH` / `/report [path]`).
- Add named configuration profiles (`--profile NAME`, `STET_PROFILE`, and `/profile [list|use|save|rm]`), sequential batch directory processing (`--batch`), and bilingual/parallel EPUB output (`--bilingual`, inserting `<p class="stet-source">` beneath modified paragraphs).
- Add built-in OpenAI-compatible provider presets (`--preset` / `/preset`: `lm-studio`, `ollama`, `vllm`, `openai`, `openrouter`, `deepseek`, `groq`), interactive single-chapter retries with custom feedback (`/retry <chapter> [feedback]`), and optional OPF `<dc:language>` metadata updates (`--update-language`).
- Add non-JSON-Schema fallback mode (`--no-structured-output`) with markdown-fence stripping for servers without strict JSON Schema support, and AI-assisted glossary extraction (`/glossary scan --ai`).

## v0.3.0

- Add deterministic per-paragraph quality guardrails (`stet.guards`) checking length ratios, intensity-based similarity floors, number preservation, and glossary terms before reviewer/fidelity LLM calls.
- Randomize `TEXT_A`/`TEXT_B` order in `ReviewService` to eliminate LLM position bias, and extend `FidelityCheck` with `issue_type` and `flagged_paragraphs` for targeted re-edit feedback.
- Add automatic paragraph-boundary chapter chunking (`--max-chunk-tokens`, `MAX_CHUNK_TOKENS`, default `3000`) for unusually long EPUB chapters.
- Add cross-chapter glossary persistence (`~/.config/stet/glossaries/<book>.json`, `--glossary`, and `/glossary [add|rm|scan|clear]` in the console) with prompt injection and deterministic enforcement.
- Add incremental chapter-level checkpointing (`<output>.stet-checkpoint.json`) and automatic resume after cancellation or interruption (`--resume` / `--no-resume`).
- Add in-console `/diff [chapter]` preview modal to inspect before/after paragraph changes, similarity ratios, and guard diagnostics without modifying any EPUB file.

## v0.2.0

- Launch an interactive Textual terminal console when running `stet` with no arguments on a TTY (with `--tui` / `--no-tui` overrides and full backward compatibility for headless CLI invocations).
- Add book & chapter-range picker (`/book`, `Ctrl+B`), provider/API key/model manager (`/model`, `Ctrl+K`) with **Apply to all** and automatic `/models` endpoint fetching, editing options modal (`/options`, `Ctrl+O`), live chapter progress & cancellation (`/run`, `/cancel`), and endpoint connectivity testing (`/test`).
- Add single target language (`--language`), edit intensity (`--intensity light|balanced|deep`), and per-role sampling temperature (`--temperature`, `--reviewer-temperature`, `--fidelity-temperature`).
- Replace `.env` / `python-dotenv` with persistent XDG JSON configuration at `$XDG_CONFIG_HOME/stet/config.json` (default `~/.config/stet/config.json`, `0700`/`0600` permissions on POSIX) with precedence CLI > process env > `config.json` > defaults.

## v0.1.0

- Install Stet as a Python package with a `stet` command. Run the existing checkout launcher or `python -m stet` as alternatives.
- Edit selected chapters with configurable editor, reviewer, and fidelity models. Retry rejected edits through the editor and keep source text if checks still reject the result.
- Resolve EPUB chapter order using package metadata, preserve chapter markup, and write corrected books atomically. Continue a range in an existing output with `--no-copy`.
- Add strict Ruff, mypy, and pytest checks, branch coverage, GitHub Actions, and contributor and user documentation.
