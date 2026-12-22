# Stet

Stet corrects and polishes EPUBs, including books that have already been translated. It can also translate books into another language. Stet sends chapter text to an OpenAI-compatible model, optionally checks style and fidelity, and writes a separate EPUB. Accepted edits retain the chapter's markup, links, images, and stylesheets.

## Install

Use Python 3.12 or newer and uv 0.11 or newer. Stet requires a model endpoint that supports Chat Completions with JSON Schema structured responses. The default configuration targets a local server such as LM Studio.

For local Gemma 4 E4B, Stet requests direct answers in all roles and suppresses the model’s thinking tokens. A long translation can still take thousands of output tokens. Stet requests at most 6,144 output tokens per local Gemma editor call, with smaller budgets for short paragraphs. Review and fidelity calls request at most 768 each. Translation skips style review. In correction mode, optional style review makes a separate request for each changed, nonempty paragraph.

```bash
git clone https://github.com/jariassuarez/Stet.git
cd Stet
uv sync --locked
```

To install a wheel from a GitHub release, download it and run `uv tool install ./stet-0.8.0-py3-none-any.whl`.

## Interactive console

Run `stet` with no arguments in an interactive terminal to open Stet's full-screen console:

```bash
uv run --locked stet
```

In the command bar, press ↑ and ↓ to browse the current session’s commands. Press Enter to submit the displayed command.

The console supports keyboard shortcuts and `/` slash commands.

- `Ctrl+B` or `/book [path]` — Select an EPUB, chapter range, output directory, and `--no-copy` update mode.
- `Ctrl+K` or `/model [name]` — Configure provider base URLs, masked API keys, models (with automatic `/models` fetching and **Apply to all**), and per-role temperatures.
- `Ctrl+O` or `/options` — Choose correction or translation, language, edit intensity (`light`, `balanced`, `deep`), temperature, workers, and review/fidelity checks.
- `Ctrl+R` or `/run` — Start processing with live chapter-by-chapter progress and throughput metrics. Yellow rows are in progress. Green rows are finished. Check the status for the outcome. Double-click a running or finished chapter to inspect the text while the rest of the book continues. Select **Re-edit** on a completed chapter to request a replacement.
- `Ctrl+X` or `/cancel` — Cancel the run and keep the chapters already saved.
- `/mode <correction|translation>`, `/language <lang>`, `/intensity <light|balanced|deep>`, `/temp <0-2|default>`, `/workers <N>`, `/range <start> [end]`, `/skip [N ...|clear]`, `/glossary [add|rm|scan|clear]`, `/style [text|file <path>|clear]`, `/profile [list|use|save|rm]`, `/preset [list|<name>]`, `/estimate`, `/report [path]`, `/diff [chapter]`, `/review [on|off|<chapter>]`, `/retry <chapter> [feedback]`, `/test`, `/save`, `/help`, `/quit`.

The chapter list shows EPUB navigation titles when available. In manual review, press `c` to show changed paragraphs, press `f` to jump to the next fidelity flag, or select **Edit** to revise a paragraph before committing. Start the same manual run again to resume saved suggestions and decisions.

See the [interactive console guide](docs/console.md) for the full command reference, provider setup walkthrough, and `config.json` schema.

Settings saved from the console are stored in `$XDG_CONFIG_HOME/stet/config.json` (default `~/.config/stet/config.json`) with owner-only (`0700`/`0600`) permissions on POSIX systems.

## Headless CLI usage

Passing flags runs Stet non-interactively (for scripts and CI). Use `--tui` to open the console pre-populated with CLI flags, or `--no-tui` to force headless execution.

```bash
uv run --locked stet --input "books/Translated Book.epub" --output output --language English --intensity balanced
```

To translate, explicitly select translation mode and name the destination language. Scripts that previously selected translation by changing `--language` alone need the new flag.

```bash
uv run --locked stet --input "books/Book.epub" --output translations --mode translation --language French
```

Chapter indexes start at zero. `--initial` is inclusive, `--final` is exclusive, and `--final 0` means through the end. Edit the first ten chapters, then continue with the same output EPUB:

```bash
uv run --locked stet --input "books/Book.epub" --initial 0 --final 10
uv run --locked stet --input "books/Book.epub" --initial 10 --no-copy
```

| Option | Behavior |
| --- | --- |
| `--input`, `--output` | Select an EPUB file or input directory, and the output directory |
| `--mode` | `correction` (default) edits in the existing language. `translation` translates into the selected language. |
| `--language` | Editing language or translation target (default: `English`) |
| `--intensity` | How heavily to edit prose: `light`, `balanced` (default), or `deep` |
| `--temperature` | Editor sampling temperature (`0.0`–`2.0`; also `--reviewer-temperature`, `--fidelity-temperature`) |
| `--initial`, `--final` | Select a chapter range using the EPUB reading order |
| `--skip-chapter N` | Exclude a zero-based chapter index from the selected range. Repeat to exclude several. |
| `--max-workers N` | Set the number of chapters processed concurrently |
| `--max-chunk-tokens N` | Split long chapters into paragraph chunks of at most `N` estimated tokens (`0` disables chunking; default: `3000`) |
| `--glossary PATH` | JSON file (`{source: target}`) of locked character names and terms |
| `--style-guide PATH` | Text or Markdown file with custom editing or translation style rules |
| `--profile NAME` | Load a named configuration profile stored in `config.json` (also `STET_PROFILE`) |
| `--preset NAME` | Apply a built-in OpenAI-compatible provider preset (`lm-studio`, `ollama`, `vllm`, `openai`, `openrouter`, `deepseek`, `groq`) |
| `--batch` | Process all `.epub` files in the input directory sequentially |
| `--bilingual` | Include the original source paragraph (`<p class="stet-source">`) beneath each edited paragraph |
| `--update-language` | Update OPF `<dc:language>` metadata to match `--language` if at least one selected chapter changes |
| `--no-structured-output` | Fall back to plain JSON-prompted Chat Completions for servers without JSON Schema structured outputs |
| `--dry-run` | Estimate chapters, chunks, tokens, and requests for one successful pass. The range covers zero to all paragraphs needing review and excludes retries and resume savings |
| `--report PATH` | Write a post-run audit report to a separate path outside the EPUB files (`.json` for JSON, otherwise Markdown) with chapter outcomes, retry feedback, and API token usage |
| `--resume`, `--no-resume` | Automatically checkpoint completed chapters and resume interrupted runs (enabled by default) |
| `--no-opinion` | Skip style review in correction mode |
| `--no-fidelity` | Skip the separate fidelity check |
| `--no-copy` | Update the existing output EPUB |
| `--tui`, `--no-tui` | Force launching or bypassing the interactive console |
| `--debug` | Show Stet's diagnostic logs |
| `--help`, `--version` | Show options or the installed version |

For correction, set `--language` to the language the book already uses (English by default). Choose `light` for proofreading, `balanced` for natural phrasing, or `deep` for literary editing. Changing the language setting alone keeps the selected mode.

Stet learns character and place names as chapters are accepted, or when you commit a manual review. Type `/glossary` during a run to see saved names and manual entries. Correction keeps original spellings. Translation remembers the form used for each target language, such as `London -> Londres` for French. Discovery uses the editor response and costs some extra tokens without a separate model request. You can override an entry with `/glossary add Source=Target`.

Correction enables style review and fidelity by default. Translation skips style review even with `--opinion` and keeps the separate fidelity check enabled by default. Style review compares each changed paragraph in random order and receives the glossary entries whose source terms appear in either version. Fidelity checks the selected text for changes in meaning, facts and tone. Use manual review to inspect the model’s choices.

In translation mode, Stet checks for copied prose and missing link or ruby labels before the fidelity check. These checks use the book’s language metadata and text clues. Inspect mixed-language books, names and short headings manually. During review, keep numbered markers such as `⟦1:chapitre suivant⟧` around the corresponding translated words. Stet removes the markers when writing the EPUB.

**Why did an attempt fail?** Open the decision log beside the output EPUB. For `output/book.epub`, follow it with `tail -f output/book.epub.stet.log`. Stet appends the reason for each rejected attempt, the affected paragraph when available, and the final outcome. The log survives cancellation and omits prose and model replies. Rows and paragraph indices start at zero.

Failed translations appear in red. The CLI exits with status 1 if any remain. In a fresh partial EPUB, the failed chapter shows a retry notice. With `--no-copy`, an existing chapter stays untouched. If no translation succeeds, Stet leaves the destination alone. Use `/retry N` for one row or double-click it and select **Re-edit**. Run again with matching settings and resume enabled to retry pending translations and reuse accepted chapters.

The editor makes up to three content attempts for a chapter. Correction retains the original after three rejections. Translation repairs all locally flagged paragraphs in each pass and checks the combined result. A truncated translation fails immediately so the same oversized request is not repeated. Automatic runs update the output EPUB after each accepted chapter. You can open the book before the run finishes. If your reader caches the file, reopen it to see newer chapters. A cancellation or failure preserves the last successful update. Run again with the same settings to resume from the checkpoint. Manual review still waits for you to commit your choices.

## Configuration

Stet resolves settings with the following precedence: **CLI flags > Process environment variables > `~/.config/stet/config.json` > built-in defaults**. Each missing role setting inherits the corresponding value from the preceding role.

| Role or setting | Environment variables | CLI options | Fallback |
| --- | --- | --- | --- |
| Editor | `EDITOR_BASE_URL`, `EDITOR_API_KEY`, `EDITOR_MODEL`, `EDITOR_TEMPERATURE` | `--base-url`, `--api-key`, `--model`, `--temperature` | Legacy `LLM_*`, then `http://localhost:1234/v1`, `lm-studio`, `local`, provider default |
| Reviewer | `REVIEWER_BASE_URL`, `REVIEWER_API_KEY`, `REVIEWER_MODEL`, `REVIEWER_TEMPERATURE` | `--reviewer-base-url`, `--reviewer-api-key`, `--reviewer-model`, `--reviewer-temperature` | Editor |
| Fidelity | `FIDELITY_BASE_URL`, `FIDELITY_API_KEY`, `FIDELITY_MODEL`, `FIDELITY_TEMPERATURE` | `--fidelity-base-url`, `--fidelity-api-key`, `--fidelity-model`, `--fidelity-temperature` | Reviewer |
| Mode | `STET_MODE` | `--mode` | `correction` |
| Language | `TARGET_LANGUAGE` | `--language` | `English` |
| Intensity | `EDIT_INTENSITY` | `--intensity` | `balanced` |
| Workers | `MAX_WORKERS` | `--max-workers` | `4` |
| Input | `INPUT_PATH` | `--input` | `books` |
| Output | `OUTPUT_PATH` | `--output` | `output` |

## Troubleshooting

| Symptom | Resolution |
| --- | --- |
| No EPUB files found | Supply a readable `.epub` file or directory with `--input` or `/book`. |
| Output EPUB must be separate | Use an output directory that keeps the generated file separate from the source. |
| Model request fails | Check the base URL, key, and exact loaded model name. Confirm that the server supports structured JSON Schema output. |
| A model reaches its context limit | Use a model with a larger context window. Reduce `--max-chunk-tokens` to fit the source and result into the context window. |
| Stet rejects a chapter | Check the adjacent `.epub.stet.log` for each rejection. For a glossary mismatch, inspect `/glossary` before using `/retry N`. |
| Output EPUB is missing in `--no-copy` mode | Run once without `--no-copy` to create the output EPUB. |

Stet is intended for unencrypted, text-based EPUBs. It edits prose inside existing markup. It has no OCR, DRM support, document-level reflow, full EPUB conformance validation, or guarantee that a model catches every change in meaning. Avoid simultaneous runs against the same output file.

See the [interactive console guide](docs/console.md), [requirements](docs/requirements.md), [implementation specification](docs/specification.md), [development guide](docs/development.md), and [changelog](CHANGELOG.md).
