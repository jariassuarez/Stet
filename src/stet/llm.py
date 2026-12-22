"""LLM client protocol and OpenAI implementation."""

import functools
import json
import logging
import math
import re
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from types import TracebackType
from typing import Protocol, Self

from openai import APIConnectionError, APIError, OpenAI, RateLimitError
from openai.types.chat import ChatCompletion, ParsedChatCompletion
from pydantic import BaseModel, ValidationError

from stet.config import parse_temperature
from stet.guards import contains_term
from stet.models import CorrectedChapter, FidelityCheck, GlossaryExtraction, ReviewVerdict
from stet.prompts import (
    EditIntensity,
    build_editor_prompt,
    build_fidelity_prompt,
    build_glossary_prompt,
    build_review_prompt,
    format_glossary_block,
)

logger = logging.getLogger(__name__)

_MAX_RETRY_AFTER_SECONDS = 60.0


class RequestCancelledError(Exception):
    """Raised when an in-flight or retrying LLM request is cancelled."""


@dataclass(frozen=True)
class TokenUsage:
    """Aggregated token usage and request counts reported by the model API."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    requests: int = 0

    @classmethod
    def combine(cls, items: Iterable["TokenUsage"]) -> "TokenUsage":
        """Sum multiple TokenUsage snapshots into one total."""
        prompt = completion = total = requests = 0
        for item in items:
            prompt += item.prompt_tokens
            completion += item.completion_tokens
            total += item.total_tokens
            requests += item.requests
        return cls(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total, requests=requests)


def _retry_after_seconds(exc: APIError) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        parsed = float(str(raw).strip())
    except ValueError:
        return None
    if not math.isfinite(parsed) or parsed <= 0:
        return None
    return min(parsed, _MAX_RETRY_AFTER_SECONDS)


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
                    retry_after = _retry_after_seconds(exc)
                    wait: float = retry_after if retry_after is not None else 2**attempt
                    logger.debug(
                        "%s attempt %d/%d failed (%s), retrying in %gs",
                        func.__name__,
                        attempt + 1,
                        max_retries,
                        type(exc).__name__,
                        wait,
                    )
                    cancel_event = getattr(args[0], "_cancel_event", None) if args else None
                    if isinstance(cancel_event, threading.Event):
                        if cancel_event.wait(wait):
                            raise RequestCancelledError("LLM request cancelled during retry backoff") from exc
                    else:
                        time.sleep(wait)
            return func(*args, **kwargs)

        return wrapper

    return decorator


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL | re.IGNORECASE)


def _strip_json_fences(raw: str) -> str:
    match = _JSON_FENCE_RE.search(raw)
    if match is not None:
        return match.group(1).strip()
    stripped = raw.strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        return stripped[start : end + 1].strip()
    return stripped


def _parse_reply[T: BaseModel](
    response: ParsedChatCompletion[T] | ChatCompletion, schema: type[T], operation: str
) -> T | None:
    if not response.choices:
        raise RuntimeError(f"No choices in {operation} response")
    message = response.choices[0].message
    if getattr(message, "refusal", None):
        raise RuntimeError(f"Model refused the {operation} request")
    parsed = getattr(message, "parsed", None)
    if isinstance(parsed, schema):
        return parsed
    if message.content is None:
        return None
    try:
        return schema.model_validate_json(_strip_json_fences(message.content))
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
        structured_output: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> None:
        """Initialize the OpenAI client."""
        validated_temp = parse_temperature(temperature, "Model") if temperature is not None else None
        self._model = model
        self._temperature = validated_temp
        self._structured_output = structured_output
        self._cancel_event = cancel_event
        self._editor_prompt = build_editor_prompt(
            language=language, intensity=intensity, glossary=glossary, style_guide=style_guide
        )
        self._review_prompt = build_review_prompt(language=language, style_guide=style_guide)
        self._glossary = {src.strip(): dst for src, dst in (glossary or {}).items()}
        self._fidelity_prompt = build_fidelity_prompt(language=language, glossary=glossary, style_guide=style_guide)
        self._glossary_prompt = build_glossary_prompt(language=language)
        self._client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=300.0)
        self._usage_lock = threading.Lock()
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._total_tokens = 0
        self._requests = 0

    def usage_snapshot(self) -> TokenUsage:
        """Return a thread-safe snapshot of recorded token usage for this client."""
        with self._usage_lock:
            return TokenUsage(
                prompt_tokens=self._prompt_tokens,
                completion_tokens=self._completion_tokens,
                total_tokens=self._total_tokens,
                requests=self._requests,
            )

    def _record_usage(self, response: object) -> None:
        usage = getattr(response, "usage", None)
        prompt = getattr(usage, "prompt_tokens", None) if usage is not None else None
        completion = getattr(usage, "completion_tokens", None) if usage is not None else None
        total = getattr(usage, "total_tokens", None) if usage is not None else None
        with self._usage_lock:
            self._requests += 1
            if isinstance(prompt, int):
                self._prompt_tokens += prompt
            if isinstance(completion, int):
                self._completion_tokens += completion
            if isinstance(total, int):
                self._total_tokens += total
            elif isinstance(prompt, int) and isinstance(completion, int):
                self._total_tokens += prompt + completion

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self._client.close()

    def _check_cancelled(self) -> None:
        """Raise when cancellation has been requested before starting a request."""
        if self._cancel_event is not None and self._cancel_event.is_set():
            raise RequestCancelledError("LLM request cancelled")

    @retry_api_call(max_retries=3)
    def _request[T: BaseModel](self, system: str, prompt: str, schema: type[T], operation: str) -> T | None:
        self._check_cancelled()
        logger.debug("Sending %s request (%d characters)", operation, len(prompt))
        try:
            response: ParsedChatCompletion[T] | ChatCompletion
            if self._structured_output:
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
            else:
                schema_hint = json.dumps(schema.model_json_schema(), separators=(",", ":"))
                json_system = (
                    f"{system}\n\nRespond ONLY with a valid JSON object matching this JSON Schema "
                    f"(no prose, no markdown fences):\n{schema_hint}"
                )
                if self._temperature is None:
                    response = self._client.chat.completions.create(
                        model=self._model,
                        messages=[{"role": "system", "content": json_system}, {"role": "user", "content": prompt}],
                    )
                else:
                    response = self._client.chat.completions.create(
                        model=self._model,
                        messages=[{"role": "system", "content": json_system}, {"role": "user", "content": prompt}],
                        temperature=self._temperature,
                    )
        except ValidationError as exc:
            raise RuntimeError(f"Failed to parse {operation} response") from exc
        self._record_usage(response)
        return _parse_reply(response, schema, operation)

    def correct(self, text: str) -> list[str]:
        """Send a correction request for the given text."""
        prompt = f"Edit the following source. Return one entry per editable paragraph in order.\n\n{text}"
        parsed = self._request(self._editor_prompt, prompt, CorrectedChapter, "correction")
        return parsed.paragraphs if parsed is not None else []

    def review(self, text_a: str, text_b: str) -> ReviewVerdict:
        """Send a review request comparing text A and text B."""
        prompt = f"=== TEXT A ===\n\n{text_a}\n\n=== TEXT B ===\n\n{text_b}\n\nCompare the two versions."
        terms = {
            src: dst for src, dst in self._glossary.items() if contains_term(text_a, src) or contains_term(text_b, src)
        }
        parsed = self._request(self._review_prompt + format_glossary_block(terms), prompt, ReviewVerdict, "review")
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
            "Edit the source again. Return one entry per editable paragraph in order.\n\n"
            f"{text}"
        )
        parsed = self._request(self._editor_prompt, prompt, CorrectedChapter, "re-correction")
        return parsed.paragraphs if parsed is not None else []

    def extract_glossary(self, text: str) -> dict[str, str]:
        """Use the model to propose canonical glossary entries from a book excerpt."""
        prompt = f"Extract recurring character names, places, and key terms from this excerpt:\n\n{text}"
        parsed = self._request(self._glossary_prompt, prompt, GlossaryExtraction, "glossary extraction")
        if parsed is None:
            return {}
        return {
            entry.source.strip(): entry.target.strip()
            for entry in parsed.entries
            if entry.source.strip() and entry.target.strip()
        }


def list_models(base_url: str, api_key: str, *, timeout: float = 10.0) -> list[str]:
    """Fetch available model IDs from an OpenAI-compatible endpoint."""
    with OpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=timeout) as client:
        page = client.models.list()
    return sorted({item.id for item in page.data if getattr(item, "id", None)})
