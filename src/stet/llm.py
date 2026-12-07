"""LLM client protocol and OpenAI implementation."""

import functools
import logging
import math
import time
from collections.abc import Callable
from types import TracebackType
from typing import Protocol, Self

from openai import APIConnectionError, APIError, OpenAI, RateLimitError
from openai.types.chat import ParsedChatCompletion
from pydantic import BaseModel, ValidationError

from stet.models import CorrectedChapter, FidelityCheck, ReviewVerdict
from stet.prompts import (
    EditIntensity,
    build_editor_prompt,
    build_fidelity_prompt,
    build_review_prompt,
)

logger = logging.getLogger(__name__)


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


def retry_api_call[**P, T](max_retries: int = 3) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Retry transient API failures for at most max_retries total attempts."""
    if max_retries < 1:
        raise ValueError("Maximum API attempts must be at least 1")

    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            for attempt in range(max_retries - 1):
                try:
                    return func(*args, **kwargs)
                except APIError as exc:
                    status_code = getattr(exc, "status_code", None)
                    if not isinstance(exc, (APIConnectionError, RateLimitError)) and status_code not in (502, 503, 504):
                        raise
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
            return func(*args, **kwargs)

        return wrapper

    return decorator


def _parse_reply[T: BaseModel](response: ParsedChatCompletion[T], schema: type[T], operation: str) -> T | None:
    if not response.choices:
        raise RuntimeError(f"No choices in {operation} response")
    message = response.choices[0].message
    if message.refusal:
        raise RuntimeError(f"Model refused the {operation} request")
    if message.parsed is not None:
        return message.parsed
    if message.content is None:
        return None
    try:
        return schema.model_validate_json(message.content)
    except ValidationError as exc:
        raise RuntimeError(f"Failed to parse {operation} response") from exc


class OpenAILLMClient:
    """OpenAI-compatible LLM client with retry logic."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        temperature: float | None = None,
        language: str = "English",
        intensity: EditIntensity = "balanced",
        glossary: dict[str, str] | None = None,
        style_guide: str | None = None,
    ) -> None:
        """Initialize the OpenAI client."""
        if temperature is not None and (not math.isfinite(temperature) or not (0.0 <= temperature <= 2.0)):
            raise ValueError("Temperature must be between 0.0 and 2.0")
        self._client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=300.0)
        self._model = model
        self._temperature = temperature
        self._editor_prompt = build_editor_prompt(
            language=language, intensity=intensity, glossary=glossary, style_guide=style_guide
        )
        self._review_prompt = build_review_prompt(language=language, style_guide=style_guide)
        self._fidelity_prompt = build_fidelity_prompt(language=language, glossary=glossary, style_guide=style_guide)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self._client.close()

    @retry_api_call(max_retries=3)
    def _request[T: BaseModel](self, system: str, prompt: str, schema: type[T], operation: str) -> T | None:
        logger.debug("Sending %s request (%d characters)", operation, len(prompt))
        try:
            if self._temperature is None:
                response = self._client.chat.completions.parse(
                    model=self._model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                    response_format=schema,
                )
            else:
                response = self._client.chat.completions.parse(
                    model=self._model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                    response_format=schema,
                    temperature=self._temperature,
                )
        except ValidationError as exc:
            raise RuntimeError(f"Failed to parse {operation} response") from exc
        return _parse_reply(response, schema, operation)

    def correct(self, text: str) -> list[str]:
        """Send a correction request for the given text."""
        prompt = (
            "Edit the following chapter. Return exactly one entry per input paragraph, in the same order. "
            "Use an empty string if removing a watermark leaves a paragraph blank.\n\n"
            f"{text}"
        )
        parsed = self._request(self._editor_prompt, prompt, CorrectedChapter, "correction")
        return parsed.paragraphs if parsed is not None else []

    def review(self, text_a: str, text_b: str) -> ReviewVerdict:
        """Send a review request comparing text A and text B."""
        prompt = f"=== TEXT A ===\n\n{text_a}\n\n=== TEXT B ===\n\n{text_b}\n\nCompare the two versions."
        parsed = self._request(self._review_prompt, prompt, ReviewVerdict, "review")
        if parsed is None:
            raise RuntimeError("Review response contained no content")
        return parsed

    def check_fidelity(self, original: str, corrected: str) -> FidelityCheck:
        """Send a fidelity check request comparing original and corrected text."""
        prompt = (
            f"=== ORIGINAL ===\n\n{original}\n\n=== CORRECTED ===\n\n{corrected}\n\n"
            "Check whether the edit alters facts or omits story content."
        )
        parsed = self._request(self._fidelity_prompt, prompt, FidelityCheck, "fidelity check")
        if parsed is None:
            raise RuntimeError("Fidelity check response contained no content")
        return parsed

    def correct_with_feedback(self, text: str, feedback: str) -> list[str]:
        """Send a re-correction request with reviewer feedback."""
        prompt = (
            f"Feedback on the previous edit: {feedback}\n\n"
            "Edit the source chapter again. Return exactly one entry per input paragraph, in the same order. "
            "Use an empty string if removing a watermark leaves a paragraph blank.\n\n"
            f"{text}"
        )
        parsed = self._request(self._editor_prompt, prompt, CorrectedChapter, "re-correction")
        return parsed.paragraphs if parsed is not None else []


def list_models(base_url: str, api_key: str, *, timeout: float = 10.0) -> list[str]:
    """Fetch available model IDs from an OpenAI-compatible endpoint."""
    with OpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=timeout) as client:
        page = client.models.list()
    return sorted({item.id for item in page.data if getattr(item, "id", None)})
