"""Command-line interface for the EPUB book corrector."""

import argparse
import logging
import os

from config import load_config
from epub import EpubParser
from llm import OpenAILLMClient
from pipeline import BookCorrectionPipeline
from repository import EpubRepository
from services import CorrectionService, ReviewService


def create_dir_if_not_exists(dir: str) -> None:
    """Create a directory if it does not already exist."""
    os.makedirs(dir, exist_ok=True)


def setup_logging(debug: bool) -> None:
    """Configure root logging level and format."""
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def main() -> None:
    cfg = load_config()

    parser = argparse.ArgumentParser(description="EPUB book corrector using LLMs")
    parser.add_argument("--input", default=cfg.input_path, help="Directory containing EPUB files")
    parser.add_argument("--output", default=cfg.output_path, help="Output directory")
    parser.add_argument("--base-url", default=cfg.editor_base_url, help="Editor LLM API base URL")
    parser.add_argument("--api-key", default=cfg.editor_api_key, help="Editor LLM API key")
    parser.add_argument("--model", default=cfg.editor_model, help="Editor LLM model name")
    parser.add_argument("--reviewer-base-url", default=cfg.reviewer_base_url, help="Reviewer LLM API base URL")
    parser.add_argument("--reviewer-api-key", default=cfg.reviewer_api_key, help="Reviewer LLM API key")
    parser.add_argument("--reviewer-model", default=cfg.reviewer_model, help="Reviewer LLM model name")
    parser.add_argument("--fidelity-base-url", default=cfg.fidelity_base_url, help="Fidelity LLM API base URL")
    parser.add_argument("--fidelity-api-key", default=cfg.fidelity_api_key, help="Fidelity LLM API key")
    parser.add_argument("--fidelity-model", default=cfg.fidelity_model, help="Fidelity LLM model name")
    parser.add_argument("--initial", type=int, default=0, help="First chapter index")
    parser.add_argument("--final", type=int, default=0, help="Last chapter index (0 = all)")
    parser.add_argument("--max-workers", type=int, default=cfg.default_max_workers, help="Parallel workers")
    parser.add_argument("--opinion", action=argparse.BooleanOptionalAction, default=True, help="Review step")
    parser.add_argument("--fidelity", action=argparse.BooleanOptionalAction, default=True, help="Fidelity check step")
    parser.add_argument("--no-copy", action="store_true", help="Do not copy the source EPUB to the output directory")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    setup_logging(args.debug)
    logger = logging.getLogger(__name__)

    logger.debug("Starting with args: %s", args)

    create_dir_if_not_exists(args.output)

    book_names = [
        f for f in os.listdir(args.input)
        if os.path.isfile(os.path.join(args.input, f)) and f.lower().endswith(".epub")
    ]
    if not book_names:
        logger.error("No EPUB files found in input directory: %s", args.input)
        return

    logger.debug("Found %d EPUB file(s) in input directory", len(book_names))

    if len(book_names) == 1:
        selected = book_names[0]
    else:
        print("Multiple EPUB files found:")
        for idx, name in enumerate(book_names, 1):
            print(f"  {idx}. {name}")
        while True:
            try:
                choice = int(input("Select a book (number): "))
                if 1 <= choice <= len(book_names):
                    selected = book_names[choice - 1]
                    break
                print("Invalid selection. Please try again.")
            except ValueError:
                print("Please enter a valid number.")

    parser_obj = EpubParser()
    book = parser_obj.parse(os.path.join(args.input, selected))
    logger.debug("Parsed book '%s' with %d chapter(s)", selected, len(book.chapters))

    editor_llm = OpenAILLMClient(base_url=args.base_url, api_key=args.api_key, model=args.model)
    reviewer_llm = OpenAILLMClient(base_url=args.reviewer_base_url, api_key=args.reviewer_api_key, model=args.reviewer_model)
    fidelity_llm = OpenAILLMClient(base_url=args.fidelity_base_url, api_key=args.fidelity_api_key, model=args.fidelity_model)
    correction = CorrectionService(editor_llm)
    review = ReviewService(reviewer_llm, fidelity_llm)
    repo = EpubRepository()

    logger.debug("Initialized services and repository")

    if not args.no_copy:
        saved_path = repo.save_copy(book, args.output)
        logger.debug("Saved copy to: %s", saved_path)

    pipeline = BookCorrectionPipeline(
        correction_service=correction,
        review_service=review,
        repository=repo,
        max_workers=args.max_workers,
        opinion=args.opinion,
        fidelity=args.fidelity,
        output_dir=args.output,
    )

    pipeline.run(book, initial=args.initial, final=args.final)


if __name__ == "__main__":
    main()
