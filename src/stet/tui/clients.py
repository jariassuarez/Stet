"""Shared LLM client lifecycle and error formatting helpers for the Stet TUI."""

import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any

from openai import OpenAIError
from rich.markup import escape as escape_markup

from stet.glossary import LearnedGlossary
from stet.llm import TokenUsage
from stet.tui.state import SessionState

ClientFactory = Callable[..., Any]


@dataclass(frozen=True)
class RoleClients:
    """Active editor, reviewer, and fidelity clients for a pipeline run."""

    editor: Any
    reviewer: Any
    fidelity: Any

    def combined_usage(self) -> TokenUsage:
        """Aggregate token usage across distinct client instances."""
        clients: list[Any] = [self.editor]
        if self.reviewer is not self.editor:
            clients.append(self.reviewer)
        if self.fidelity is not self.editor and self.fidelity is not self.reviewer:
            clients.append(self.fidelity)
        return TokenUsage.combine(client.usage_snapshot() for client in clients if hasattr(client, "usage_snapshot"))


@contextmanager
def open_editor_client(
    client_factory: ClientFactory,
    state: SessionState,
    *,
    learned: LearnedGlossary | None = None,
    include_editing_context: bool = True,
    cancel_event: threading.Event | None = None,
) -> Iterator[Any]:
    """Open a single editor client configured from the current TUI session state."""
    kwargs: dict[str, Any] = {
        "temperature": state.editor_temperature,
        "mode": state.mode,
        "language": state.target_language,
        "intensity": state.edit_intensity,
        "structured_output": state.structured_output,
    }
    if include_editing_context:
        kwargs["learned"] = learned
        kwargs["glossary"] = state.glossary or None
        kwargs["style_guide"] = state.style_guide or None
    if cancel_event is not None:
        kwargs["cancel_event"] = cancel_event
    with client_factory(
        state.editor_base_url,
        state.editor_api_key,
        state.editor_model,
        **kwargs,
    ) as client:
        yield client


@contextmanager
def open_role_clients(
    client_factory: ClientFactory,
    state: SessionState,
    *,
    learned: LearnedGlossary | None = None,
    cancel_event: threading.Event | None = None,
) -> Iterator[RoleClients]:
    """Open editor, reviewer, and fidelity clients under a single ExitStack."""
    rev_url, rev_key, rev_model, rev_temp = state.effective_reviewer()
    fid_url, fid_key, fid_model, fid_temp = state.effective_fidelity()
    common_kwargs: dict[str, Any] = {
        "mode": state.mode,
        "language": state.target_language,
        "intensity": state.edit_intensity,
        "glossary": state.glossary or None,
        "learned": learned,
        "style_guide": state.style_guide or None,
        "structured_output": state.structured_output,
    }
    if cancel_event is not None:
        common_kwargs["cancel_event"] = cancel_event
    with ExitStack() as stack:
        editor = stack.enter_context(
            client_factory(
                state.editor_base_url,
                state.editor_api_key,
                state.editor_model,
                temperature=state.editor_temperature,
                **common_kwargs,
            )
        )
        reviewer = editor
        fidelity = editor
        if state.style_review:
            reviewer = stack.enter_context(
                client_factory(rev_url, rev_key, rev_model, temperature=rev_temp, **common_kwargs)
            )
        if state.fidelity:
            fidelity = stack.enter_context(
                client_factory(fid_url, fid_key, fid_model, temperature=fid_temp, **common_kwargs)
            )
        yield RoleClients(editor=editor, reviewer=reviewer, fidelity=fidelity)


def format_worker_error(action: str, exc: Exception) -> str:
    """Format a background worker exception for the console log without leaking secrets."""
    if isinstance(exc, OpenAIError):
        status = getattr(exc, "status_code", "n/a")
        return f"[bold red]{escape_markup(action)} failed ({type(exc).__name__}, HTTP status {status})[/]"
    return f"[bold red]{escape_markup(action)} error: {escape_markup(str(exc))}[/]"
