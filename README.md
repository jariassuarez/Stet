# Stet

Stet edits translated English EPUBs with an OpenAI-compatible language model. It sends chapter text to an editor, optionally checks style and fidelity, and writes a separate EPUB. Accepted edits retain the chapter's markup, links, images, and stylesheets.

## Install

Use Python 3.12 or newer and uv 0.11 or newer. Stet requires a model endpoint that supports Chat Completions with JSON Schema structured responses. The default configuration targets a local server such as LM Studio.

```bash
git clone https://github.com/jariassuarez/Stet.git
cd Stet
uv sync --locked
cp .env.example .env
```

Set the endpoint, model name, and API key in `.env` if they differ from the defaults. When using a hosted service, the editor, reviewer, and fidelity endpoints receive chapter text. Keep credentials in the environment or `.env` to avoid putting them in shell history.

To install a wheel from a GitHub release, download it and run `uv tool install ./stet-0.1.0-py3-none-any.whl`. Then run `stet` directly from the directory containing your `.env`.

## Edit a book

```bash
uv run --locked stet --input "books/Translated Book.epub" --output output
```

The default input directory is `books/`. Stet automatically chooses a single EPUB and prompts if the directory contains several. It saves the result under the original filename in `output/` by default. From a checkout, `uv run --locked python -m stet` and `uv run --locked python src/main.py` also work.

Chapter indexes start at zero. `--initial` is inclusive, `--final` is exclusive, and `--final 0` means through the end. Edit the first ten chapters, then continue with the same output EPUB:

```bash
uv run --locked stet --initial 0 --final 10
uv run --locked stet --initial 10 --no-copy
```

Use `--no-copy` with an existing output built from the same source. The selected chapters are edited again from the source and the other output chapters are preserved. A successful run without `--no-copy` replaces an existing output of the same name with a new result based on the source.

| Option | Behavior |
| --- | --- |
| `--input`, `--output` | Select an EPUB file or input directory, and the output directory |
| `--initial`, `--final` | Select a chapter range using the EPUB reading order |
| `--max-workers N` | Set the number of chapters processed concurrently |
| `--no-opinion` | Skip style review |
| `--no-fidelity` | Skip the separate fidelity check |
| `--no-copy` | Update the existing output EPUB |
| `--debug` | Show Stet's diagnostic logs |
| `--help`, `--version` | Show options or the installed version |

Both checks are enabled by default. The editor makes up to three content attempts for a chapter. If every attempt fails the enabled checks or returns the wrong number of paragraphs, Stet uses the source chapter. A fatal request or file error leaves any existing output intact.

## Configuration

Stet loads `.env` from the directory where you run the command. Process environment values take precedence over the same variables in `.env`. A CLI option takes precedence for its role, and each missing role setting inherits the corresponding value from the preceding role.

| Role or setting | Environment variables | CLI options | Fallback |
| --- | --- | --- | --- |
| Editor | `EDITOR_BASE_URL`, `EDITOR_API_KEY`, `EDITOR_MODEL` | `--base-url`, `--api-key`, `--model` | Legacy `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, then `http://localhost:1234/v1`, `lm-studio`, `local` |
| Reviewer | `REVIEWER_BASE_URL`, `REVIEWER_API_KEY`, `REVIEWER_MODEL` | `--reviewer-base-url`, `--reviewer-api-key`, `--reviewer-model` | Editor |
| Fidelity | `FIDELITY_BASE_URL`, `FIDELITY_API_KEY`, `FIDELITY_MODEL` | `--fidelity-base-url`, `--fidelity-api-key`, `--fidelity-model` | Reviewer |
| Workers | `MAX_WORKERS` | `--max-workers` | `4` |
| Input | `INPUT_PATH` | `--input` | `books` |
| Output | `OUTPUT_PATH` | `--output` | `output` |

## Troubleshooting

| Symptom | Resolution |
| --- | --- |
| No EPUB files found | Supply a readable `.epub` file or directory with `--input`. |
| Output EPUB must be separate | Use an output directory that keeps the generated file separate from the source. |
| Model request fails | Check the base URL, key, and exact loaded model name. Confirm that the server supports structured JSON Schema output. |
| A model reaches its context limit | Use a model with a larger context window. Stet sends a full chapter in each request, and the review and fidelity requests contain both versions. |
| Stet keeps the original text | Check the logs for rejected edits or use a model that can preserve paragraph count and satisfy the enabled checks. |
| Output EPUB is missing in `--no-copy` mode | Run once without `--no-copy` to create the output EPUB. |

Stet is intended for unencrypted, text-based EPUBs. It edits prose inside existing markup. It has no OCR, DRM support, document-level reflow, full EPUB conformance validation, or guarantee that a model catches every change in meaning. Avoid simultaneous runs against the same output file.

See the [requirements](docs/requirements.md), [implementation specification](docs/specification.md), [development guide](docs/development.md), and [changelog](CHANGELOG.md).
