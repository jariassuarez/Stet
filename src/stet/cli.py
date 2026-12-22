"""Command-line interface for Stet."""

import argparse
import logging
import sys
import threading
import zipfile
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path

from lxml.etree import LxmlError
from openai import OpenAIError

from stet.checkpoint import settings_fingerprint
from stet.chunking import DEFAULT_CHUNK_OVERLAP
from stet.config import PROVIDER_PRESETS, Config, load_config, load_style_guide
from stet.epub import EpubParser
from stet.glossary import LearnedGlossary, glossary_path, load_glossary
from stet.llm import OpenAILLMClient, TokenUsage
from stet.pipeline import BookCorrectionPipeline, style_review_enabled
from stet.prompts import VALID_INTENSITIES, VALID_MODES
from stet.report import DecisionLog, estimate_book_run, format_run_estimate, validate_report_path, write_report
from stet.repository import EpubRepository
from stet.services import CorrectionService, ReviewService
from stet.utils import discover_epubs, select_chapters, stet_version

logger = logging.getLogger(__name__)


def _discover_books(directory: Path) -> list[Path]:
    books = discover_epubs(directory)
    if not books:
        raise ValueError(f"No EPUB files in {directory}")
    return books


def _select_book(directory: Path) -> Path:
    books = _discover_books(directory)
    if len(books) == 1:
        return books[0]

    print("Multiple EPUB files found:")
    for index, book in enumerate(books, start=1):
        print(f"  {index}. {book.name}")
    while True:
        try:
            choice = int(input("Select a book (number): "))
        except EOFError as exc:
            raise ValueError("No EPUB selected. Use --input with the desired EPUB file.") from exc
        except ValueError:
            print("Please enter a valid number.")
            continue
        if 1 <= choice <= len(books):
            return books[choice - 1]
        print("Invalid selection. Please try again.")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Edit or translate EPUBs with language models")
    parser.add_argument("--version", action="version", version=f"stet {stet_version()}")
    parser.add_argument("--input", type=Path, help="EPUB file or directory containing EPUBs")
    parser.add_argument("--output", type=Path, help="Output directory")
    for role, prefix in [("editor", ""), ("reviewer", "reviewer-"), ("fidelity", "fidelity-")]:
        parser.add_argument(f"--{prefix}base-url", help=f"{role.capitalize()} API base URL")
        parser.add_argument(f"--{prefix}api-key", help=f"{role.capitalize()} API key")
        parser.add_argument(f"--{prefix}model", help=f"{role.capitalize()} model name")
        parser.add_argument(
            f"--{prefix}temperature", type=float, help=f"{role.capitalize()} sampling temperature (0-2)"
        )
    parser.add_argument(
        "--mode", choices=VALID_MODES, help="Correct in the original language (default) or translate into --language"
    )
    parser.add_argument("--language", help="Editing language or translation target (default: English)")
    parser.add_argument(
        "--intensity",
        choices=list(VALID_INTENSITIES),
        help="How heavily to edit prose: light, balanced, or deep",
    )
    parser.add_argument("--initial", type=int, default=0, help="First chapter index, inclusive (default: 0)")
    parser.add_argument("--final", type=int, default=0, help="Stop before this chapter index (0 = through the end)")
    parser.add_argument(
        "--skip-chapter", action="append", type=int, default=[], help="Exclude chapter index (zero-based, repeatable)"
    )
    parser.add_argument("--max-workers", type=int, help="Maximum parallel chapters")
    parser.add_argument(
        "--max-chunk-tokens",
        type=int,
        help="Maximum estimated input tokens per chapter chunk (0 disables chunking)",
    )
    parser.add_argument(
        "--opinion", action=argparse.BooleanOptionalAction, default=None, help="Style review in correction mode only"
    )
    parser.add_argument("--fidelity", action=argparse.BooleanOptionalAction, default=None, help="Fidelity check")
    parser.add_argument("--no-copy", action="store_true", help="Update the existing output EPUB")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically checkpoint completed chapters and resume interrupted runs",
    )
    parser.add_argument("--glossary", type=Path, help="JSON glossary file ({source: target}) for consistent terms")
    parser.add_argument(
        "--style-guide",
        type=Path,
        help="Text or Markdown file with custom style rules for the editor and reviewers",
    )
    parser.add_argument("--profile", help="Named configuration profile stored in config.json")
    parser.add_argument(
        "--preset",
        choices=sorted(PROVIDER_PRESETS),
        help="Built-in OpenAI-compatible provider preset (sets base URL and default model)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Estimate chapters, chunks, tokens, and requests without calling any model or writing output",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Write a post-run audit report to this path (.json for JSON, otherwise Markdown)",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Process all EPUB files in the input directory sequentially",
    )
    parser.add_argument(
        "--bilingual",
        action="store_true",
        help="Include the original source paragraph beneath each edited paragraph in the output EPUB",
    )
    parser.add_argument(
        "--update-language",
        action="store_true",
        help="Update OPF <dc:language> metadata in the output EPUB to match --language",
    )
    parser.add_argument(
        "--structured-output",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use OpenAI JSON Schema structured outputs (pass --no-structured-output for plain JSON fallback)",
    )
    parser.add_argument(
        "--tui",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Launch the interactive console (default when run with no arguments on a TTY)",
    )
    parser.add_argument("--debug", action="store_true", help="Enable Stet debug logging")
    return parser


def _should_launch_tui(raw_argv: Sequence[str], tui_flag: bool | None) -> bool:
    if tui_flag is True:
        return True
    if tui_flag is False:
        return False
    return len(raw_argv) == 0 and sys.stdin.isatty() and sys.stdout.isatty()


def _launch_tui(
    *,
    config: Config,
    input_path: Path | None,
    output_dir: Path | None,
    initial: int,
    final: int,
    opinion: bool | None,
    fidelity: bool | None,
    no_copy: bool,
    structured_output: bool | None = None,
    glossary: dict[str, str] | None = None,
    bilingual: bool = False,
    update_language: bool = False,
    resume: bool = True,
    excluded: tuple[int, ...] = (),
) -> int:
    from stet.tui import run_tui

    return run_tui(
        config=config,
        input_path=input_path,
        output_dir=output_dir,
        initial=initial,
        final=final,
        opinion=opinion,
        fidelity=fidelity,
        no_copy=no_copy,
        structured_output=structured_output,
        glossary=glossary,
        bilingual=bilingual,
        update_language=update_language,
        resume=resume,
        excluded=excluded,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Parse command-line options and return an exit status."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    args = parser.parse_args(raw_argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.debug:
        logging.getLogger("stet").setLevel(logging.DEBUG)
    for dependency in ("httpx", "openai"):
        logging.getLogger(dependency).setLevel(logging.WARNING)

    try:
        cli_style_guide = load_style_guide(args.style_guide) if args.style_guide is not None else None
        config = load_config(
            editor=(args.base_url, args.api_key, args.model),
            reviewer=(args.reviewer_base_url, args.reviewer_api_key, args.reviewer_model),
            fidelity=(args.fidelity_base_url, args.fidelity_api_key, args.fidelity_model),
            max_workers=args.max_workers,
            editor_temperature=args.temperature,
            reviewer_temperature=args.reviewer_temperature,
            fidelity_temperature=args.fidelity_temperature,
            mode=args.mode,
            target_language=args.language,
            edit_intensity=args.intensity,
            max_chunk_tokens=args.max_chunk_tokens,
            style_guide=cli_style_guide,
            profile=args.profile,
            preset=args.preset,
        )

        glossary_entries = None
        if args.glossary is not None:
            if not args.glossary.is_file():
                raise ValueError(f"Glossary file not found: {args.glossary}")
            glossary_entries = load_glossary(args.glossary).entries

        if _should_launch_tui(raw_argv, args.tui):
            ignored_flags = [
                flag
                for flag, active in (
                    ("--batch", args.batch),
                    ("--dry-run", args.dry_run),
                    ("--report", args.report is not None),
                )
                if active
            ]
            if ignored_flags:
                logger.warning("Ignoring headless-only flag(s) in TUI mode: %s", ", ".join(ignored_flags))
            return _launch_tui(
                config=config,
                input_path=args.input,
                output_dir=args.output,
                initial=args.initial,
                final=args.final,
                opinion=args.opinion,
                fidelity=args.fidelity,
                no_copy=args.no_copy,
                structured_output=args.structured_output,
                glossary=glossary_entries,
                bilingual=args.bilingual,
                update_language=args.update_language,
                resume=args.resume,
                excluded=tuple(args.skip_chapter),
            )

        use_opinion = style_review_enabled(config.mode, config.opinion if args.opinion is None else args.opinion)
        use_fidelity = config.fidelity if args.fidelity is None else args.fidelity
        use_structured = config.structured_output if args.structured_output is None else args.structured_output

        source = args.input if args.input is not None else Path(config.input_path)
        output = str(args.output) if args.output is not None else config.output_path
        if args.batch:
            if not source.is_dir():
                raise ValueError(f"--batch requires an input directory containing EPUB files: {source}")
            sources = _discover_books(source)
        else:
            if source.is_dir():
                source = _select_book(source)
            if not source.is_file() or source.suffix.lower() != ".epub":
                raise ValueError(f"Input is not an EPUB file or directory: {source}")
            sources = [source]

        repository = EpubRepository()
        style_guide = config.style_guide or None
        chunk_limit = config.max_chunk_tokens or None
        incomplete = False
        for book_source in sources:
            book = EpubParser().parse(str(book_source), protect_inline=config.mode == "translation")
            if not book.chapters:
                raise ValueError(f"No editable HTML chapters in {book_source}")
            select_chapters(len(book.chapters), args.initial, args.final, args.skip_chapter)

            if args.dry_run:
                estimate = estimate_book_run(
                    book,
                    args.initial,
                    args.final,
                    max_chunk_tokens=chunk_limit,
                    opinion=use_opinion,
                    fidelity=use_fidelity,
                    excluded=args.skip_chapter,
                )
                print(format_run_estimate(estimate))
                continue

            report_target = None
            if args.report is not None:
                report_target = (
                    args.report / f"{book_source.stem}.md"
                    if args.report.is_dir()
                    else (
                        args.report.with_name(f"{book_source.stem}-{args.report.name}")
                        if len(sources) > 1
                        else args.report
                    )
                )
                validate_report_path(report_target, sources)

            cancel_event = threading.Event()
            destination = repository.output_path(book, output)
            if args.no_copy and not destination.is_file():
                raise FileNotFoundError(f"Output EPUB not found: {destination}")

            decisions = DecisionLog(destination, book, config.mode, config.target_language)
            logger.info("Decision log: %s", decisions.path)
            manual = (
                glossary_entries if glossary_entries is not None else load_glossary(glossary_path(book_source)).entries
            )
            learned = LearnedGlossary(book_source, config.mode, config.target_language, manual)
            checkpoint_settings = settings_fingerprint(
                language=config.target_language,
                intensity=config.edit_intensity,
                mode=config.mode,
                chunk_limit=chunk_limit,
                glossary=manual,
                style_guide=style_guide,
                structured_output=use_structured,
                editor=(config.editor_base_url, config.editor_model, config.editor_temperature),
                reviewer=(config.reviewer_base_url, config.reviewer_model, config.reviewer_temperature)
                if use_opinion
                else None,
                fidelity=(config.fidelity_base_url, config.fidelity_model, config.fidelity_temperature)
                if use_fidelity
                else None,
            )

            with ExitStack() as stack:
                editor = stack.enter_context(
                    OpenAILLMClient(
                        config.editor_base_url,
                        config.editor_api_key,
                        config.editor_model,
                        temperature=config.editor_temperature,
                        language=config.target_language,
                        intensity=config.edit_intensity,
                        mode=config.mode,
                        glossary=manual or None,
                        learned=learned,
                        style_guide=style_guide,
                        structured_output=use_structured,
                        cancel_event=cancel_event,
                    )
                )
                reviewer = editor
                fidelity = editor
                if use_opinion:
                    reviewer = stack.enter_context(
                        OpenAILLMClient(
                            config.reviewer_base_url,
                            config.reviewer_api_key,
                            config.reviewer_model,
                            temperature=config.reviewer_temperature,
                            language=config.target_language,
                            intensity=config.edit_intensity,
                            mode=config.mode,
                            glossary=manual or None,
                            learned=learned,
                            style_guide=style_guide,
                            structured_output=use_structured,
                            cancel_event=cancel_event,
                        )
                    )
                if use_fidelity:
                    fidelity = stack.enter_context(
                        OpenAILLMClient(
                            config.fidelity_base_url,
                            config.fidelity_api_key,
                            config.fidelity_model,
                            temperature=config.fidelity_temperature,
                            language=config.target_language,
                            intensity=config.edit_intensity,
                            mode=config.mode,
                            glossary=manual or None,
                            learned=learned,
                            style_guide=style_guide,
                            structured_output=use_structured,
                            cancel_event=cancel_event,
                        )
                    )
                pipeline = BookCorrectionPipeline(
                    CorrectionService(
                        editor,
                        max_chunk_tokens=chunk_limit,
                        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                        cancel_event=cancel_event,
                    ),
                    ReviewService(
                        reviewer,
                        fidelity,
                        randomize_order=True,
                        max_chunk_tokens=chunk_limit,
                        cancel_event=cancel_event,
                    ),
                    repository,
                    max_workers=config.default_max_workers,
                    opinion=use_opinion,
                    fidelity=use_fidelity,
                    output_dir=output,
                    fresh_copy=not args.no_copy,
                    publish_incrementally=True,
                    decision_log=decisions,
                    intensity=config.edit_intensity,
                    mode=config.mode,
                    enable_guards=True,
                    glossary=manual or None,
                    learned=learned,
                    resume=args.resume,
                    settings_hash=checkpoint_settings,
                    bilingual=args.bilingual,
                    target_language=config.target_language,
                    target_language_metadata=config.target_language if args.update_language else None,
                    cancel_event=cancel_event,
                )
                try:
                    pipeline.run(book, args.initial, args.final, excluded=args.skip_chapter)
                except KeyboardInterrupt:
                    cancel_event.set()
                    raise
                clients = [editor]
                if reviewer is not editor:
                    clients.append(reviewer)
                if fidelity is not editor and fidelity is not reviewer:
                    clients.append(fidelity)
                usage = TokenUsage.combine(
                    client.usage_snapshot() for client in clients if hasattr(client, "usage_snapshot")
                )

            if usage.requests or usage.total_tokens:
                logger.info(
                    "API usage: %d request(s), %d prompt + %d completion = %d total tokens",
                    usage.requests,
                    usage.prompt_tokens,
                    usage.completion_tokens,
                    usage.total_tokens,
                )
            if report_target is not None and pipeline.last_report is not None:
                saved_report = write_report(pipeline.last_report.with_usage(usage), report_target, books=sources)
                logger.info("Saved report %s", saved_report)
            if (
                config.mode == "translation"
                and pipeline.last_report is not None
                and (warning := pipeline.last_report.translation_warning())
            ):
                logger.error("%s", warning)
                incomplete = True
            else:
                logger.info("Saved %s", destination)
        return 1 if incomplete else 0
    except OpenAIError as exc:
        # Remote error bodies can contain request data or credentials.
        logger.error(
            "Model request failed (%s, HTTP status %s)", type(exc).__name__, getattr(exc, "status_code", "n/a")
        )
    except (OSError, ValueError, RuntimeError, LxmlError, zipfile.BadZipFile) as exc:
        logger.error("%s", exc)
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
