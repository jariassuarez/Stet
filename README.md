# Stet

An LLM-powered tool for cleaning up translated EPUB books. It corrects grammar, fixes awkward phrasing, removes watermarks, and runs a review loop — all while preserving the original meaning and structure.

## Features

- **EPUB parsing** via OPF spine/manifest for correct chapter ordering
- **LLM correction** with structured JSON output and retry logic
- **Review loop** that compares original vs. corrected text and re-corrects if needed
- **Parallel processing** with configurable worker threads

## Setup

Requires Python ≥3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Copy `.env.example` to `.env` and adjust values:

```bash
cp .env.example .env
```

## Configuration

Settings are loaded from a `.env` file and can be overridden with CLI flags:

| Variable        | CLI flag       | Default                   |
|-----------------|----------------|---------------------------|
| `LLM_BASE_URL`  | `--base-url`   | `http://localhost:1234/v1`|
| `LLM_API_KEY`   | `--api-key`    | `lm-studio`               |
| `LLM_MODEL`     | `--model`      | `local`                   |
| `MAX_WORKERS`   | `--max-workers`| `4`                       |
| `INPUT_PATH`    | `--input`      | `books`                   |
| `OUTPUT_PATH`   | `--output`     | `output`                  |

## Usage

Place EPUB files in the `books/` directory and run:

```bash
uv run python src/main.py
```

Process a specific range of chapters:

```bash
uv run python src/main.py --initial 10 --final 20 --max-workers 2
```

Disable the review/opinion step for faster processing:

```bash
uv run python src/main.py --no-opinion
```

## Project Structure

```
├── src/
│   ├── cli.py         # CLI entry point
│   ├── config.py      # Environment-based configuration
│   ├── domain.py      # Core entities (Book, Chapter)
│   ├── epub.py        # EPUB parsing and serialization
│   ├── llm.py         # LLM client abstraction
│   ├── main.py        # Thin wrapper for CLI
│   ├── models.py      # Pydantic structured-output models
│   ├── pipeline.py    # Correction orchestration
│   ├── prompts.py     # LLM system prompts
│   ├── repository.py  # EPUB file I/O
│   ├── services.py    # Correction and review services
│   └── utils.py       # Token estimation and batching
├── books/             # Input EPUBs
└── output/            # Corrected EPUBs
```
