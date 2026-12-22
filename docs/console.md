# Stet Interactive Console Guide

Running `stet` with no arguments in an interactive terminal opens a full-screen, keyboard-driven console for selecting EPUBs, configuring OpenAI-compatible providers, tuning translation/editing behavior, testing connectivity, and monitoring chapter progress live.

```bash
stet
```

You can also pre-populate the console from CLI flags with `stet --tui --input book.epub --mode translation --language Spanish`, or bypass the console for scripts and CI with `stet --no-tui ...` (passing any flags without `--tui` already runs headlessly).

## Workspace layout

- **Top bar**: Displays the installed Stet version, current mode, active editor model, masked API key (`sk••••1234`), target language, edit intensity, and temperature.
- **Session summary**: Shows the selected EPUB, chapter count, selected chapter range, output directory, and active pipeline checks/workers.
- **Chapters pane**: Live table of chapters in the selected range showing status (`ready`, `queued`, `editing...`, `reviewing...`, `fidelity...`, `re-editing`, `accepted`, `kept original`, `skipped`) and attempt count. All columns turn yellow during processing, including retries. Green indicates processing finished, including skipped chapters and chapters that kept the original. Check the status to see which result was selected. In manual review, look for `committed` to confirm publication.
- **Console pane**: Scrollable activity log for command output, `/test` endpoint checks, run summaries, and errors (API keys and raw provider error bodies are never logged).
- **Progress bar & metrics**: Real-time chapter progress, elapsed seconds, and estimated input tokens/second.
- **Command bar (`>`)**: Type `/` slash commands with inline tab/suggestion autocomplete and press `Enter`.

## Keyboard shortcuts

| Shortcut | Action |
| --- | --- |
| `↑` / `↓` | In the command bar, recall older or newer commands for editing. Down past the newest restores your draft. History lasts until you quit. |
| `Ctrl+B` | Open **Book & Output** picker (directory scanner, EPUB path, output dir, chapter range, `--no-copy`) |
| `Ctrl+K` | Open **Providers, API Keys & Models** modal (Editor, Reviewer, Fidelity tabs) |
| `Ctrl+O` | Open **Editing & Translation Options** modal (language, intensity, temperature, workers, checks) |
| `Ctrl+R` | Start processing the selected book |
| `Ctrl+X` | Cancel an active run and keep chapters already saved |
| `Ctrl+Q` | Quit Stet |
| `Esc` | Close the active modal dialog |

## Slash commands

| Command | Description |
| --- | --- |
| `/book [path]` | Open the book picker modal, or select an `.epub` file directly |
| `/model [name]` | Open the provider/API key modal, or set the editor model name directly |
| `/options` | Open the editing & translation options modal |
| `/mode [correction\|translation]` | Show or change the current mode. Correction is the default. Changing modes clears stale review and report state. |
| `/language <lang>` | Set the editing language or translation target (e.g., `English`, `Spanish`, `French`, `Japanese`) |
| `/intensity <level>` | Set how heavily to edit prose: `light`, `balanced`, or `deep` |
| `/temp <0.0-2.0\|default>` | Set the editor sampling temperature, or reset to provider default |
| `/workers <N>` | Set maximum chapters processed concurrently (`>= 1`) |
| `/range <start> [end]` | Set zero-based chapter range (`end = 0` means through the end) |
| `/skip [N ...\|clear]` | Replace the list of excluded zero-based chapter indices, clear it, or show it with no arguments |
| `/opinion <on\|off>` | Enable or disable style review in correction mode. Translation skips this pass. |
| `/fidelity <on\|off>` | Enable or disable the factual-fidelity check |
| `/glossary [add\|rm\|scan [--ai]\|clear]` | Show learned and manual terms, manage entries, or scan the book |
| `/style [text\|file <path>\|clear]` | Set inline custom style rules, load a style-guide file, or clear the active style guide |
| `/profile [list\|use\|save\|rm]` | List, load, save, or delete named configuration profiles in `~/.config/stet/config.json` |
| `/preset [list\|<name>]` | List or apply built-in provider endpoint presets (`lm-studio`, `ollama`, `vllm`, `openai`, `openrouter`, `deepseek`, `groq`). Switching endpoints resets the editor key to the preset default. Supply the new provider’s key if required. |
| `/estimate` | Run a dry-run estimate of editable chapters, chunks, estimated input tokens, and the model request range for one pass |
| `/report [path]` | Show the last run summary (outcomes and API token usage) or export it to a separate Markdown/JSON file. After batch review, counts reflect committed choices |
| `/diff [chapter]` | Run a single-chapter preview edit and inspect before/after diffs, similarity ratios, and guard notes without writing an EPUB |
| `/review [on\|off\|<chapter>]` | Toggle manual review mode (defers EPUB save until you double-click chapters to inspect side-by-side diffs & verdicts or run `/commit`), or review a single chapter directly |
| `/commit` | Commit all reviewed chapters to the output EPUB |
| `/retry <chapter> [feedback]` | Re-edit one chapter with optional feedback and the usual checks. Rejection or cancellation before saving leaves the output intact |
| `/test` | Verify that each configured endpoint and API key works and check whether the configured model is listed |
| `/save` | Persist current settings to `~/.config/stet/config.json` |
| `/run` | Start processing the selected book |
| `/cancel` | Cancel an in-progress run |
| `/help` | Show the in-console command reference |
| `/quit` | Exit Stet |

The chapter list uses EPUB navigation titles where available and filenames otherwise. Use `/skip 0 4` to leave chapters 0 and 4 untouched by a run or estimate. Indices always refer to the original reading order.

During a run, double-click an active or completed chapter, or select its row and press `Enter`. The read-only viewer shows the original beside the current result. The editor fills in each chunk when the model responds. Review advances paragraph by paragraph. The viewer stays open as the chapter moves through checks, retries and acceptance. Press `Esc` to return to the table. The Console pane records each chapter’s stages and outcome, even if other chapters finish first.

Automatic runs save each accepted chapter before marking it accepted. Double-click a row marked `accepted`, `translation failed` or `kept original` and choose **Re-edit** to try again from the source. During an automatic run, the next available worker takes the request before queued chapters. An idle console starts it immediately. Only an accepted replacement changes the output. Use `/retry N "feedback"` for custom instructions. In manual mode, wait for the review pause and open the row again to make changes.

In the review screen, press `c` to toggle changed-only view and `f` to cycle through fidelity flags. **Edit** lets you type your own wording. Choose **Commit chapter** to publish your choices. To resume a paused review, open the same source with the same output, chapter selection, and editing settings, enable manual review, and run again. Changes typed in an open dialog become durable when you commit the chapter.

## Configuring providers & fetching models (`Ctrl+K`)

1. Press `Ctrl+K` (or run `/model`) to open **Providers, API Keys & Models**.
2. Enter the OpenAI-compatible **Base URL** (for example `https://api.openai.com/v1` or `http://localhost:1234/v1`) and **API Key** (masked on screen).
3. Press `Enter`, move focus (`Tab`), or click **Fetch models**. Stet queries `<base_url>/models` in the background and replaces the Model text input with a dropdown of available models. If the endpoint does not expose `/models` or is unreachable, the manual text input remains available.
4. Click **Apply to all** to copy the active tab's Base URL, API key, model, and temperature to **Editor**, **Reviewer**, and **Fidelity** at once.
5. Click **Apply (session)** to use the settings for the current session only, or **Save to config** to persist them.
6. Run `/test` in the console to verify endpoint reachability, authentication, and model availability before starting a book run.

## Edit intensity levels & guardrails

Use **Correction** to polish a book in its current language, including an existing translation. Intensity controls how heavily the editor revises the prose. To translate, use **Ctrl+O** to select **Translation** and the destination language, or run `/mode translation` followed by `/language French`. Use `/mode correction` to switch back. Use `/save` to persist your selection.

When manually editing translations, keep each numbered link or ruby marker, such as `⟦1:chapitre suivant⟧`, around the equivalent phrase. You can move the phrase within the paragraph while keeping the numbers in order. The markers do not appear in the saved book.

| Intensity | Behavior |
| --- | --- |
| `light` | Proofreads with minimal changes to phrasing and rhythm. Uses the strictest length and similarity checks for same-language edits. |
| `balanced` *(default)* | Produces natural, idiomatic prose in the target language, restructuring awkward sentences while preserving meaning, tone, and facts. |
| `deep` | Heavy literary polish: freely restructures sentences and elevates rhythm and voice while strictly preserving plot events, facts, names, numbers, and dialogue intent. |

All runs automatically preserve numbers, enforce locked glossary terms, chunk long chapters at paragraph boundaries, and checkpoint completed chapters next to the output EPUB so interrupted or cancelled runs resume automatically.

Correction randomizes style-review A/B order. Translation bypasses style review, including on retries and in manual mode. Switching back to correction restores the previous preference. Fidelity remains independently configurable.

## Diagnosing a failed attempt

Each rejection appears in the console and in the log beside the output EPUB. For example, `row 04 chapter 3 attempt 1/3 rejected — guard — learned glossary required form missing — paragraph 46` means the first attempt failed the automatic glossary check. Rows and paragraphs start at zero. The chapter number, when available, comes from the book. Use the row number in commands.

For a missing name, inspect `/glossary` and correct the entry if necessary. Stet retries each affected paragraph in context, then checks the chapter again. Failed translations appear in red. In a new partial EPUB these rows display a retry notice. If no translations pass, no new EPUB is published. An incomplete run lists the failed rows. Use `/retry 4` while idle or open the row and choose **Re-edit**. A failed replacement leaves the previous output intact. A matching automatic resume reuses accepted chapters and retries failed rows. Correction can still keep the original.

## Book glossary

Type `/glossary` or `glossary` to print the current mappings, even during a run. Stet learns character and place names from accepted chapters. Manual review saves names on commit. Earlier runs may have no saved names. In that case the console shows possible names from the opening pages when available. These suggestions do not affect editing.

- `/glossary add Mira=Mira` locks the spelling for this book across modes. Manual entries take precedence.
- `/glossary rm Mira` removes the manual entry and any learned mapping for that name in the current mode and translation language. A later chapter can teach Stet the name again.
- `/glossary clear` clears the book’s manual terms and the current set of learned names. Other translation languages keep their learned names.
- `/glossary scan` lists recurring names from the full book. `/glossary scan --ai` sends an excerpt to the editor and adds its suggestions to the manual glossary.

These changes and scans require an idle console. For chapter-order learning use `/workers 1`. With multiple workers the first accepted spelling wins.

## Persistent configuration (`~/.config/stet/config.json`)

Stet stores saved settings in `$XDG_CONFIG_HOME/stet/config.json` (defaulting to `~/.config/stet/config.json`). On POSIX systems, the directory is created with mode `0700` and the file is written atomically with mode `0600` (owner read/write only).

Settings are resolved in this precedence order:

1. **CLI flags** (`--model`, `--mode`, `--language`, `--intensity`, `--temperature`, etc.)
2. **Process environment variables** (`EDITOR_*`, `REVIEWER_*`, `FIDELITY_*`, `STET_MODE`, `TARGET_LANGUAGE`, `EDIT_INTENSITY`, `MAX_WORKERS`, `INPUT_PATH`, `OUTPUT_PATH`)
3. **Config file** (`~/.config/stet/config.json`)
4. **Built-in defaults** (`http://localhost:1234/v1`, `lm-studio`, `local`, `English`, `balanced`, `4` workers)

Example `config.json`:

```json
{
  "edit_intensity": "balanced",
  "editor_api_key": "sk-...",
  "editor_base_url": "https://api.openai.com/v1",
  "editor_model": "gpt-4.1",
  "editor_temperature": 0.4,
  "fidelity": true,
  "input_path": "books",
  "max_workers": 4,
  "opinion": true,
  "output_path": "output",
  "mode": "correction",
  "target_language": "English"
}
```
