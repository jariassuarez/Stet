"""LLM client protocol and OpenAI implementation."""

import functools
import json
import logging
import time
from collections.abc import Callable
from typing import Any, Protocol, TypeVar, cast

from openai import APIConnectionError, APIError, APITimeoutError, OpenAI, RateLimitError

from models import CorrectedChapter, FidelityCheck, ReviewVerdict
from prompts import FIDELITY_SYSTEM_PROMPT, REVIEW_SYSTEM_PROMPT, SYSTEM_PROMPT

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


class LLMClient(Protocol):
    """Protocol defining the LLM interface for correction and review."""

    def correct(self, text: str) -> list[str]:
        """Correct the given text and return cleaned paragraphs."""
        ...

    def review(self, text_a: str, text_b: str) -> ReviewVerdict:
        """Review text A against text B."""
        ...

    def check_fidelity(self, original: str, corrected: str) -> FidelityCheck:
        """Check whether the corrected text alters facts or omits content."""
        ...

    def correct_with_feedback(self, text: str, feedback: str) -> list[str]:
        """Re-correct text using reviewer feedback."""
        ...


def retry_api_call(max_retries: int = 3) -> Callable[[F], F]:
    """Decorator that retries OpenAI API calls on transient failures."""

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exception: Exception | None = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except (APIConnectionError, APITimeoutError) as exc:
                    last_exception = exc
                    if attempt < max_retries - 1:
                        wait = 2**attempt
                        logger.debug(
                            "%s attempt %d/%d failed (%s), retrying in %ds",
                            func.__name__,
                            attempt + 1,
                            max_retries,
                            type(exc).__name__,
                            wait,
                        )
                        time.sleep(wait)
                        continue
                    raise
                except RateLimitError as exc:
                    last_exception = exc
                    if attempt < max_retries - 1:
                        wait = 2**attempt
                        logger.debug(
                            "%s attempt %d/%d rate limited, retrying in %ds",
                            func.__name__,
                            attempt + 1,
                            max_retries,
                            wait,
                        )
                        time.sleep(wait)
                        continue
                    raise
                except APIError as exc:
                    last_exception = exc
                    status_code = getattr(exc, "status_code", None)
                    if attempt < max_retries - 1 and status_code in (502, 503, 504):
                        wait = 2**attempt
                        logger.debug(
                            "%s attempt %d/%d failed with HTTP %s, retrying in %ds",
                            func.__name__,
                            attempt + 1,
                            max_retries,
                            status_code,
                            wait,
                        )
                        time.sleep(wait)
                        continue
                    raise
            if last_exception:
                raise last_exception
            return None  # pragma: no cover

        return cast(F, wrapper)

    return decorator


class OpenAILLMClient:
    """OpenAI-compatible LLM client with retry logic."""

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        """Initialize the OpenAI client."""
        self._client = OpenAI(base_url=base_url, api_key=api_key)
        self._model = model
        logger.debug("Initialized OpenAI client for model %s at %s", model, base_url)

    @retry_api_call(max_retries=3)
    def correct(self, text: str) -> list[str]:
        """Send a correction request for the given text."""
        logger.debug("Sending correction request for %d characters", len(text))
        response = self._client.beta.chat.completions.parse(
            model=self._model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Correct the following chapter text. "
                        "Return a JSON object with a 'paragraphs' key containing a list of the corrected paragraphs, "
                        "preserving the original paragraph order and structure.\n\n"
                        f"{text}"
                    ),
                },
            ],
            response_format=CorrectedChapter,
        )
        message = response.choices[0].message
        if message.parsed is not None:
            logger.debug("Correction response parsed successfully (%d paragraphs)", len(message.parsed.paragraphs))
            return [p for p in message.parsed.paragraphs if p]
        elif message.content is not None:
            logger.debug("Correction response not parsed, falling back to JSON parse")
            try:
                parsed = json.loads(message.content)
                return [p for p in parsed["paragraphs"] if p]
            except (json.JSONDecodeError, KeyError) as exc:
                raise RuntimeError(f"Failed to parse correction response: {exc}") from exc
        else:
            logger.warning("Correction response contained no content")
            return []

    @retry_api_call(max_retries=3)
    def review(self, text_a: str, text_b: str) -> ReviewVerdict:
        """Send a review request comparing text A and text B."""
        logger.debug("Sending review request: text_a=%d chars text_b=%d chars", len(text_a), len(text_b))
        response = self._client.beta.chat.completions.parse(
            model=self._model,
            messages=[
                {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "=== TEXT A ===\n\n"
                        f"{text_a}\n\n"
                        "=== TEXT B ===\n\n"
                        f"{text_b}\n\n"
                        "Please review and compare the two versions above."
                    ),
                },
            ],
            response_format=ReviewVerdict,
        )
        message = response.choices[0].message
        if message.parsed is not None:
            logger.debug("Review response parsed successfully")
            return message.parsed
        elif message.content is not None:
            logger.debug("Review response not parsed, falling back to JSON parse")
            try:
                return ReviewVerdict.model_validate_json(message.content)
            except Exception as exc:
                raise RuntimeError(f"Failed to parse review response: {exc}") from exc
        else:
            raise RuntimeError("Review response contained no content")

    @retry_api_call(max_retries=3)
    def check_fidelity(self, original: str, corrected: str) -> FidelityCheck:
        """Send a fidelity check request comparing original and corrected text."""
        logger.debug("Sending fidelity check request: original=%d chars corrected=%d chars", len(original), len(corrected))
        response = self._client.beta.chat.completions.parse(
            model=self._model,
            messages=[
                {"role": "system", "content": FIDELITY_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "=== ORIGINAL ===\n\n"
                        f"{original}\n\n"
                        "=== CORRECTED ===\n\n"
                        f"{corrected}\n\n"
                        "Please check whether the corrected version alters facts or omits content from the original."
                    ),
                },
            ],
            response_format=FidelityCheck,
        )
        message = response.choices[0].message
        if message.parsed is not None:
            logger.debug("Fidelity check response parsed successfully")
            return message.parsed
        elif message.content is not None:
            logger.debug("Fidelity check response not parsed, falling back to JSON parse")
            try:
                return FidelityCheck.model_validate_json(message.content)
            except Exception as exc:
                raise RuntimeError(f"Failed to parse fidelity check response: {exc}") from exc
        else:
            raise RuntimeError("Fidelity check response contained no content")

    @retry_api_call(max_retries=3)
    def correct_with_feedback(self, text: str, feedback: str) -> list[str]:
        """Send a re-correction request with reviewer feedback."""
        logger.debug("Sending re-correction request for %d characters with feedback", len(text))
        response = self._client.beta.chat.completions.parse(
            model=self._model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Your previous correction of this chapter was reviewed and the "
                        "other version was preferred.\n\n"
                        f"Reviewer's feedback: {feedback}\n\n"
                        "Please correct the following source text again, addressing the "
                        "reviewer's concerns. Return a JSON object with a 'paragraphs' key "
                        "containing a list of the corrected paragraphs, preserving the original "
                        "paragraph order and structure.\n\n"
                        f"{text}"
                    ),
                },
            ],
            response_format=CorrectedChapter,
        )
        message = response.choices[0].message
        if message.parsed is not None:
            logger.debug("Re-correction response parsed successfully (%d paragraphs)", len(message.parsed.paragraphs))
            return [p for p in message.parsed.paragraphs if p]
        elif message.content is not None:
            logger.debug("Re-correction response not parsed, falling back to JSON parse")
            try:
                parsed = json.loads(message.content)
                return [p for p in parsed["paragraphs"] if p]
            except (json.JSONDecodeError, KeyError) as exc:
                raise RuntimeError(f"Failed to parse re-correction response: {exc}") from exc
        else:
            logger.warning("Re-correction response contained no content")
            return []
