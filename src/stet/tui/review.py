"""Diff preview and side-by-side paragraph review modals for the Stet TUI."""

import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from rich.markup import escape as escape_markup
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, RichLog, Static, TextArea

from stet.epub import inline_text
from stet.guards import paragraph_similarity
from stet.pipeline import ChapterReviewContext

_WORD_TOKEN_RE = re.compile(r"\S+|\s+")


def highlight_side_by_side_diff(original: str, edited: str) -> tuple[str, str]:
    """Build Rich-markup side-by-side word diff strings for original (left) and edited (right)."""
    left, right = _styled_diff(original, edited)
    return left.markup, right.markup


def _styled_diff(original: str, edited: str) -> tuple[Text, Text]:
    """Style literal prose directly, even when a diff splits a bracketed phrase."""
    if not edited.strip():
        return Text(original, style="bold red"), Text("(removed watermark)", style="yellow italic")
    if original == edited:
        return Text(original), Text(edited)

    orig_tokens = _WORD_TOKEN_RE.findall(original)
    edit_tokens = _WORD_TOKEN_RE.findall(edited)
    matcher = difflib.SequenceMatcher(None, orig_tokens, edit_tokens, autojunk=False)
    left, right = Text(), Text()
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        left.append("".join(orig_tokens[i1:i2]), style=None if tag == "equal" else "bold red on #3d181e")
        right.append("".join(edit_tokens[j1:j2]), style=None if tag == "equal" else "bold green on #153624")
    return left, right


@dataclass
class LiveChapter:
    """Display state owned by the UI thread, separate from the chapter being edited."""

    status: str
    stage: str = ""
    completed: int = 0
    values: dict[int, str] = field(default_factory=dict)


class LiveChapterModal(ModalScreen[bool]):
    """Read-only view that keeps the reader's scroll position as results arrive."""

    BINDINGS = [("escape", "close", "Close")]

    def __init__(
        self, index: int, originals: tuple[str, ...], progress: LiveChapter, *, can_reedit: bool = False
    ) -> None:
        super().__init__()
        self.index = index
        self._originals = originals
        self.progress = progress
        self._can_reedit = can_reedit

    def compose(self) -> ComposeResult:
        with Vertical(classes="modal-card review-card"):
            yield Static(f"Chapter {self.index:02d} · Read only", classes="modal-title")
            yield Static(id="live-status", markup=False)
            with Horizontal(id="review-columns-header"):
                yield Static("Original", id="review-col-left", classes="review-col-title")
                yield Static("Current result", classes="review-col-title")
            with VerticalScroll(id="review-scroll"):
                for i, original in enumerate(self._originals):
                    with Vertical(classes="para-block"):
                        yield Static(f"#{i}", classes="para-label")
                        with Horizontal(classes="para-split"):
                            yield Static(original, markup=False, id=f"original-{i}", classes="para-left")
                            yield Static(markup=False, id=f"edited-{i}", classes="para-right")
            with Horizontal(classes="modal-actions"):
                yield Button("Re-edit", id="reedit-btn")
                yield Button("Close (Esc)", id="close-btn")

    def on_mount(self) -> None:
        self.refresh_progress()
        self.query_one("#review-scroll", VerticalScroll).focus()

    def refresh_progress(self, changed: range | None = None) -> None:
        total = len(self._originals)
        status = self.progress.status
        self.query_one("#reedit-btn", Button).display = self._can_reedit and status in (
            "accepted",
            "kept original",
            "translation failed",
        )
        if self.progress.stage in ("editing", "re_editing", "reviewing"):
            status += f" · {self.progress.completed}/{total} paragraphs"
        self.query_one("#live-status", Static).update(status)
        for i in range(total) if changed is None else changed:
            value = self.progress.values.get(i, "Waiting for edit…")
            self.query_one(f"#edited-{i}", Static).update(value or "(removed)")

    def action_close(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "reedit-btn")


class DiffPreviewModal(ModalScreen[None]):
    """Scrollable before/after diff preview for a single chapter."""

    BINDINGS = [("escape", "close", "Close")]

    def __init__(
        self,
        *,
        chapter_index: int,
        chapter_name: str,
        originals: list[str],
        edited: list[str],
        guard_note: str | None = None,
    ) -> None:
        super().__init__()
        self._chapter_index = chapter_index
        self._chapter_name = chapter_name
        self._originals = originals
        self._edited = edited
        self._guard_note = guard_note

    def compose(self) -> ComposeResult:
        with Vertical(classes="modal-card diff-card"):
            yield Static(
                f"Diff Preview — Chapter {self._chapter_index:02d} ({escape_markup(self._chapter_name)})",
                classes="modal-title",
            )
            yield Static(self._summary_line(), id="diff-summary")
            yield RichLog(id="diff-log", highlight=False, markup=True, wrap=True)
            with Horizontal(classes="modal-actions"):
                yield Button("Close", variant="primary", id="close-btn")

    def _summary_line(self) -> str:
        total = len(self._originals)
        if len(self._edited) != total:
            return f"[yellow]Paragraph count mismatch: {total} original vs {len(self._edited)} edited[/]"
        changed = sum(1 for o, n in zip(self._originals, self._edited, strict=True) if o != n)
        sims = [paragraph_similarity(o, n) for o, n in zip(self._originals, self._edited, strict=True) if n.strip()]
        avg_sim = (sum(sims) / len(sims)) if sims else 1.0
        note = (
            f" · [yellow]Guard: {escape_markup(self._guard_note)}[/]" if self._guard_note else " · [green]Guards OK[/]"
        )
        return f"{changed}/{total} paragraphs changed · avg similarity {avg_sim:.0%}{note}"

    def on_mount(self) -> None:
        log = self.query_one("#diff-log", RichLog)
        if len(self._originals) != len(self._edited):
            log.write(
                f"[yellow]Cannot align diff: {len(self._originals)} original vs {len(self._edited)} edited paragraphs.[/]"
            )
            return
        for idx, (orig, new) in enumerate(zip(self._originals, self._edited, strict=True)):
            safe_orig = escape_markup(orig)
            safe_new = escape_markup(new)
            if orig == new:
                log.write(f"[dim][{idx}] (unchanged) {safe_orig}[/]")
            elif not new.strip():
                log.write(f"[red]- [{idx}] {safe_orig}[/]\n[yellow]+ [{idx}] (removed watermark)[/]")
            else:
                sim = paragraph_similarity(orig, new)
                log.write(
                    f"[red]- [{idx}] {safe_orig}[/]\n[green]+ [{idx}] {safe_new}[/]\n[dim]  similarity {sim:.0%}[/]"
                )

    def action_close(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "close-btn":
            self.dismiss(None)


class ParagraphEditModal(ModalScreen[str | None]):
    """Edit a single paragraph before choosing whether to commit it."""

    BINDINGS = [("escape", "cancel", "Back")]

    def __init__(self, paragraph: str) -> None:
        super().__init__()
        self._paragraph = paragraph

    def compose(self) -> ComposeResult:
        with Vertical(classes="modal-card diff-card"):
            yield Static("Edit paragraph", classes="modal-title")
            yield TextArea(self._paragraph)
            with Horizontal(classes="modal-actions"):
                yield Button("Apply", variant="primary", id="apply-paragraph")

    def action_cancel(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "apply-paragraph":
            self.dismiss(self.query_one(TextArea).text.strip())


class ParagraphReviewModal(ModalScreen[list[str] | Literal["reedit"] | None]):
    """Scrollable side-by-side paragraph diff viewer/reviewer with reviewer & fidelity verdicts."""

    BINDINGS = [
        ("escape", "cancel", "Back"),
        ("A", "accept_all", "Accept all"),
        ("K", "keep_all", "Keep all"),
        ("c", "toggle_changed", "Changed only"),
        ("f", "next_flagged", "Next flag"),
    ]

    def __init__(self, ctx: ChapterReviewContext, *, can_reedit: bool = False) -> None:
        super().__init__()
        self._ctx = ctx
        self._can_reedit = can_reedit
        default_accept = ctx.auto_outcome == "accepted"
        self._accepted: list[bool] = [default_accept for _ in ctx.originals]
        self._edited = list(ctx.edited)
        self._changed_only = False
        self._flag_cursor = -1
        fidelity = ctx.fidelity_check
        self._flagged = (
            sorted({index for index in fidelity.flagged_paragraphs if 0 <= index < len(ctx.originals)})
            if fidelity is not None and fidelity.has_issues
            else []
        )

    def compose(self) -> ComposeResult:
        total = len(self._ctx.originals)
        name = escape_markup(Path(self._ctx.source_path).name or self._ctx.source_path)
        with Vertical(classes="modal-card review-card"):
            yield Static(
                f"Chapter {self._ctx.chapter_index:02d} ({name}) — {total} paragraph(s)  [dim](Esc to return)[/]",
                id="review-title",
                classes="modal-title",
            )
            yield Static(self._verdicts_markup(), id="review-verdicts")
            with Horizontal(id="review-columns-header"):
                yield Static("Original (Left)", id="review-col-left", classes="review-col-title")
                yield Static("Edited (Right)", id="review-col-right", classes="review-col-title")
            with VerticalScroll(id="review-scroll"):
                if total == 0:
                    yield Static("[dim]Empty chapter[/]")
                for idx, (orig, edited) in enumerate(zip(self._ctx.originals, self._edited, strict=True)):
                    left, right = _styled_diff(orig, edited)
                    sim = paragraph_similarity(orig, edited) if edited.strip() else 0.0
                    flag_badge = " · [bold red]FLAGGED BY FIDELITY[/]" if idx in self._flagged else ""
                    with Vertical(classes="para-block", id=f"paragraph-{idx}"):
                        with Horizontal(classes="para-header"):
                            yield Static(
                                f"[bold]#{idx}[/] · similarity {sim:.0%}{flag_badge}",
                                classes="para-label",
                            )
                            yield Button(
                                self._toggle_label(idx),
                                variant="success" if self._accepted[idx] else "warning",
                                id=f"toggle-{idx}",
                                classes="para-toggle",
                            )
                            yield Button("Edit", id=f"edit-{idx}", classes="para-toggle")
                        with Horizontal(classes="para-split"):
                            yield Static(left, id=f"original-{idx}", classes="para-left")
                            yield Static(right, id=f"edited-{idx}", classes="para-right")
            yield Static(self._status_markup(), id="review-status")
            with Horizontal(classes="modal-actions"):
                if self._can_reedit:
                    yield Button("Re-edit", id="reedit-btn")
                yield Button("Accept all (A)", id="accept-all-btn")
                yield Button("Keep all (K)", id="keep-all-btn")
                yield Button("Back (Esc)", id="cancel-btn")
                yield Button("Commit chapter", variant="primary", id="commit-btn")

    def on_mount(self) -> None:
        self.query_one("#review-scroll", VerticalScroll).focus()

    def _toggle_label(self, idx: int) -> str:
        return "Accepted ✓" if self._accepted[idx] else "Original ↺"

    def _status_markup(self) -> str:
        total = len(self._ctx.originals)
        accepted_count = sum(1 for flag in self._accepted if flag)
        return (
            f"{accepted_count}/{total} paragraphs accepted · Scroll with wheel/arrows · "
            f"{'C shows all' if self._changed_only else 'C shows changes only'} · F jumps to next flag"
        )

    def _verdicts_markup(self) -> str:
        lines: list[str] = []
        verdict = self._ctx.review_verdict
        if verdict is None:
            lines.append("[dim]Reviewer:[/] not run (disabled)")
        else:
            winner = "[green]TEXT_B (edited)[/]" if verdict.better == "TEXT_B" else "[yellow]TEXT_A (original)[/]"
            parts = [p for p in (verdict.comparison, verdict.reasoning) if p]
            detail = escape_markup(" ".join(parts))
            rec = f" · [cyan]Rec: {escape_markup(verdict.recommendation)}[/]" if verdict.recommendation else ""
            lines.append(f"[bold]Reviewer:[/] {winner} — {detail}{rec}")

        fidelity = self._ctx.fidelity_check
        if fidelity is None:
            lines.append("[dim]Fidelity:[/] not run (disabled)")
        elif not fidelity.has_issues:
            lines.append("[bold]Fidelity:[/] [green]OK — no omissions, additions, or factual drift[/]")
        else:
            flagged = ", ".join(str(i) for i in fidelity.flagged_paragraphs) if fidelity.flagged_paragraphs else "none"
            issue = escape_markup(fidelity.issues or "Issue detected")
            rec = f" · [cyan]Rec: {escape_markup(fidelity.recommendation)}[/]" if fidelity.recommendation else ""
            lines.append(
                f"[bold]Fidelity:[/] [yellow]ISSUE ({escape_markup(fidelity.issue_type)}, flagged: {flagged})[/] — "
                f"{issue}{rec}"
            )

        if self._ctx.guard_note:
            lines.append(f"[bold]Guards:[/] [yellow]{escape_markup(self._ctx.guard_note)}[/]")
        else:
            lines.append("[bold]Guards:[/] [green]OK[/]")
        return "\n".join(lines)

    def _sync_toggles(self) -> None:
        for idx in range(len(self._accepted)):
            btn = self.query_one(f"#toggle-{idx}", Button)
            btn.label = self._toggle_label(idx)
            btn.variant = "success" if self._accepted[idx] else "warning"
        self.query_one("#review-status", Static).update(self._status_markup())

    def action_accept_all(self) -> None:
        self._accepted = [True for _ in self._ctx.originals]
        self._sync_toggles()

    def action_keep_all(self) -> None:
        self._accepted = [False for _ in self._ctx.originals]
        self._sync_toggles()

    def action_toggle_changed(self) -> None:
        self._changed_only = not self._changed_only
        self._update_filter()

    def _update_filter(self) -> None:
        for idx, (original, edited) in enumerate(zip(self._ctx.originals, self._edited, strict=True)):
            self.query_one(f"#paragraph-{idx}").display = not self._changed_only or original != edited
        self.query_one("#review-status", Static).update(self._status_markup())

    def action_next_flagged(self) -> None:
        if not self._flagged:
            return
        self._flag_cursor = (self._flag_cursor + 1) % len(self._flagged)
        idx = self._flagged[self._flag_cursor]
        self._update_filter()
        self.query_one(f"#paragraph-{idx}").display = True
        self.query_one(f"#toggle-{idx}", Button).focus()

    def _edit_paragraph(self, idx: int) -> None:
        initial = self._edited[idx] if self._accepted[idx] else self._ctx.originals[idx]

        def apply(edited: str | None) -> None:
            if edited is None:
                return
            self._edited[idx] = edited
            self._accepted[idx] = True
            left, right = _styled_diff(self._ctx.originals[idx], edited)
            self.query_one(f"#original-{idx}", Static).update(left)
            self.query_one(f"#edited-{idx}", Static).update(right)
            self._sync_toggles()
            self._update_filter()

        self.app.push_screen(ParagraphEditModal(initial), apply)

    def action_commit(self) -> None:
        chosen = [
            edited if keep_edited else orig
            for orig, edited, keep_edited in zip(self._ctx.originals, self._edited, self._accepted, strict=True)
        ]
        for index, (source, edited) in enumerate(zip(self._ctx.originals, chosen, strict=True)):
            if "⟦" in source and source != edited and inline_text(source, edited) is None:
                self.notify(f"Keep the numbered markers in paragraph {index} or choose Original.", severity="error")
                return
        self.dismiss(chosen)

    def action_cancel(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        btn_id = event.button.id or ""
        if btn_id.startswith("edit-"):
            self._edit_paragraph(int(btn_id.split("-", 1)[1]))
            return
        if btn_id.startswith("toggle-"):
            idx = int(btn_id.split("-", 1)[1])
            self._accepted[idx] = not self._accepted[idx]
            self._sync_toggles()
            return
        if btn_id == "reedit-btn":
            self.dismiss("reedit")
        elif btn_id == "accept-all-btn":
            self.action_accept_all()
        elif btn_id == "keep-all-btn":
            self.action_keep_all()
        elif btn_id == "commit-btn":
            self.action_commit()
        elif btn_id == "cancel-btn":
            self.action_cancel()
