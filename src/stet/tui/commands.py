"""Slash-command parser and handlers for the Stet interactive console."""

import shlex
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from rich.markup import escape as escape_markup

from stet.config import (
    PROVIDER_PRESETS,
    delete_profile,
    list_profiles,
    load_config,
    load_style_guide,
    parse_temperature,
    resolve_provider_preset,
    save_profile,
)
from stet.epub import EpubParser
from stet.glossary import extract_glossary_candidates
from stet.prompts import validate_intensity, validate_language, validate_mode
from stet.report import estimate_book_run, format_run_estimate, write_report
from stet.tui.state import SessionState
from stet.utils import select_chapters, validate_chapter_range

if TYPE_CHECKING:
    from stet.tui.app import StetApp

SLASH_COMMANDS = [
    "/book",
    "/model",
    "/options",
    "/mode",
    "/language",
    "/intensity",
    "/temp",
    "/workers",
    "/range",
    "/skip",
    "/opinion",
    "/fidelity",
    "/glossary",
    "/style",
    "/profile",
    "/preset",
    "/estimate",
    "/report",
    "/diff",
    "/review",
    "/commit",
    "/retry",
    "/test",
    "/run",
    "/cancel",
    "/save",
    "/help",
    "/quit",
]

HELP_TEXT = (
    "[bold]Commands:[/]\n"
    "  [cyan]/book[/] [path]           Open book picker or select an EPUB\n"
    "  [cyan]/model[/] [name]          Open provider/API key modal or set editor model\n"
    "  [cyan]/options[/]               Open editing & translation options modal\n"
    "  [cyan]/mode[/] <mode>          Choose correction (default) or translation\n"
    "  [cyan]/language[/] <lang>       Set target language (e.g. English, Spanish)\n"
    "  [cyan]/intensity[/] <level>     Set edit intensity: light, balanced, deep\n"
    "  [cyan]/temp[/] <0-2|default>    Set editor temperature\n"
    "  [cyan]/workers[/] <N>           Set max parallel chapters\n"
    "  [cyan]/range[/] <start> [end]   Set chapter range (0-based)\n"
    "  [cyan]/skip[/] [N ...|clear]   Set or clear excluded chapters (0-based)\n"
    "  [cyan]/opinion[/] <on|off>      Toggle style review for correction\n"
    "  [cyan]/fidelity[/] <on|off>     Toggle fidelity check\n"
    "  [cyan]/glossary[/] [add|rm|scan|clear] Show or edit learned and manual terms\n"
    "  [cyan]/style[/] [text|file <path>|clear] Set custom editing/translation style rules\n"
    "  [cyan]/profile[/] [list|use|save|rm] Manage named configuration profiles\n"
    "  [cyan]/preset[/] [list|<name>]  Apply a built-in provider preset (ollama, openai, ...)\n"
    "  [cyan]/estimate[/]              Estimate chunks, tokens, and requests (dry run)\n"
    "  [cyan]/report[/] [path]         Show last run summary or export to Markdown/JSON\n"
    "  [cyan]/diff[/] [chapter]        Preview before/after edits for one chapter\n"
    "  [cyan]/review[/] [on|off|N]     Toggle manual side-by-side review or review chapter N\n"
    "  [cyan]/commit[/]                Commit all reviewed chapters to the output EPUB\n"
    "  [cyan]/retry[/] <chapter> [note] Re-edit one chapter with optional custom feedback\n"
    "  [cyan]/test[/]                  Test configured endpoint(s) & API key(s)\n"
    "  [cyan]/save[/]                  Save settings to ~/.config/stet/config.json\n"
    "  [cyan]/run[/]                   Start processing the selected book\n"
    "  [cyan]/cancel[/]                Cancel an active run\n"
    "  [cyan]/quit[/]                  Exit Stet"
)

_TRUTHY_TOKENS = frozenset({"on", "true", "1", "yes"})
_FALSY_TOKENS = frozenset({"off", "false", "0", "no"})


def _require_idle(app: "StetApp", action: str) -> bool:
    if app._pipeline_running:
        app._write_log(f"[yellow]Cannot {action} while a run is in progress.[/]")
        return False
    return True


def _validate_chapter_index(app: "StetApp", raw: str | int) -> int:
    index = raw if isinstance(raw, int) else int(raw)
    if not (0 <= index < app.state.chapter_count):
        raise ValueError(f"Chapter index must be between 0 and {app.state.chapter_count - 1}")
    return index


def _cmd_quit(app: "StetApp", _args: list[str]) -> None:
    app.action_quit_app()


def _cmd_help(app: "StetApp", _args: list[str]) -> None:
    app._write_log(HELP_TEXT)


def _cmd_book(app: "StetApp", args: list[str]) -> None:
    if not args:
        app.action_open_book_modal()
        return
    if not _require_idle(app, "change book"):
        return
    app.state.select_book(Path(" ".join(args)))
    app.reset_run_state()
    app._refresh_ui()
    app._write_log(f"[green]Selected[/] {escape_markup(str(app.state.book_path))} ({app.state.chapter_count} chapters)")


def _cmd_model(app: "StetApp", args: list[str]) -> None:
    if not args:
        app.action_open_model_modal()
        return
    if not _require_idle(app, "change model settings"):
        return
    app.state.editor_model = " ".join(args)
    app._refresh_ui()
    app._write_log(f"[green]Editor model set to[/] {escape_markup(app.state.editor_model)}")


def _cmd_options(app: "StetApp", _args: list[str]) -> None:
    app.action_open_options_modal()


def _cmd_skip(app: "StetApp", args: list[str]) -> None:
    if args and _require_idle(app, "change excluded chapters"):
        excluded = () if args == ["clear"] else tuple(sorted({_validate_chapter_index(app, arg) for arg in args}))
        select_chapters(app.state.chapter_count, app.state.initial, app.state.final, excluded)
        app.state.excluded = excluded
        app._refresh_ui()
    indices = ", ".join(str(idx) for idx in app.state.excluded) or "none"
    app._write_log(f"Excluded chapters: {indices}")


def _cmd_mode(app: "StetApp", args: list[str]) -> None:
    if args:
        if not _require_idle(app, "change mode"):
            return
        mode = validate_mode(" ".join(args))
        if mode != app.state.mode:
            app.state.mode = mode
            app.reset_run_state()
            app._refresh_ui()
    app._write_log(f"Mode: [bold]{app.state.mode}[/]")


def _cmd_language(app: "StetApp", args: list[str]) -> None:
    if not args:
        app._write_log(f"Target language: [bold]{escape_markup(app.state.target_language)}[/]")
        return
    if not _require_idle(app, "change target language"):
        return
    language = validate_language(" ".join(args))
    if language != app.state.target_language:
        app.state.target_language = language
        app.reset_run_state()
    app._refresh_ui()
    app._write_log(f"[green]Target language set to[/] {escape_markup(app.state.target_language)}")


def _cmd_intensity(app: "StetApp", args: list[str]) -> None:
    if not args:
        app._write_log(f"Edit intensity: [bold]{app.state.edit_intensity}[/]")
        return
    if not _require_idle(app, "change edit intensity"):
        return
    app.state.edit_intensity = validate_intensity(args[0])
    app._refresh_ui()
    app._write_log(f"[green]Edit intensity set to[/] {app.state.edit_intensity}")


def _cmd_temp(app: "StetApp", args: list[str]) -> None:
    if not args:
        cur = "default" if app.state.editor_temperature is None else str(app.state.editor_temperature)
        app._write_log(f"Editor temperature: [bold]{cur}[/]")
        return
    if not _require_idle(app, "change temperature"):
        return
    if args[0].lower() in ("default", "none", "unset"):
        app.state.editor_temperature = None
        app._refresh_ui()
        app._write_log("[green]Editor temperature reset to provider default[/]")
        return
    val = parse_temperature(args[0], "Editor")
    if val is None:
        raise ValueError("Editor temperature must be a number between 0.0 and 2.0")
    app.state.editor_temperature = val
    app._refresh_ui()
    app._write_log(f"[green]Editor temperature set to[/] {val:g}")


def _cmd_workers(app: "StetApp", args: list[str]) -> None:
    if not args:
        app._write_log(f"Max workers: [bold]{app.state.max_workers}[/]")
        return
    if not _require_idle(app, "change max workers"):
        return
    workers = int(args[0])
    if workers < 1:
        raise ValueError("Max workers must be at least 1")
    app.state.max_workers = workers
    app._refresh_ui()
    app._write_log(f"[green]Max workers set to[/] {workers}")


def _parse_bool_toggle(raw: str) -> bool:
    token = raw.lower()
    if token in _TRUTHY_TOKENS:
        return True
    if token in _FALSY_TOKENS:
        return False
    raise ValueError(f"Expected 'on' or 'off', got {raw!r}")


def _cmd_range(app: "StetApp", args: list[str]) -> None:
    if not args:
        app._write_log(f"Range: {app.state.initial}..{app.state.final or 'end'}")
        return
    if not _require_idle(app, "change chapter range"):
        return
    initial = int(args[0])
    final = int(args[1]) if len(args) > 1 else 0
    if initial < 0 or final < 0 or (final and final < initial):
        raise ValueError("Invalid chapter range")
    if app.state.book_path is not None:
        validate_chapter_range(app.state.chapter_count, initial, final)
    app.state.initial = initial
    app.state.final = final
    app._refresh_ui()
    app._write_log(f"[green]Chapter range set to[/] {initial}..{final or 'end'}")


def _cmd_opinion(app: "StetApp", args: list[str]) -> None:
    if app.state.mode == "translation":
        app._write_log("[dim]Style review is off for translation. Switch to correction to configure it.[/]")
        return
    if not args:
        app._write_log(f"Style review: {'on' if app.state.opinion else 'off'}")
        return
    if not _require_idle(app, "change style review setting"):
        return
    app.state.opinion = _parse_bool_toggle(args[0])
    app._refresh_ui()
    app._write_log(f"[green]Style review:[/] {'on' if app.state.opinion else 'off'}")


def _cmd_fidelity(app: "StetApp", args: list[str]) -> None:
    if not args:
        app._write_log(f"Fidelity check: {'on' if app.state.fidelity else 'off'}")
        return
    if not _require_idle(app, "change fidelity setting"):
        return
    app.state.fidelity = _parse_bool_toggle(args[0])
    app._refresh_ui()
    app._write_log(f"[green]Fidelity check:[/] {'on' if app.state.fidelity else 'off'}")


def _cmd_glossary(app: "StetApp", args: list[str]) -> None:
    learned = app.state.learned_glossary()
    automatic = learned.entries if learned else {}
    manual = app.state.glossary
    if not args:
        if not automatic and not manual:
            if app.state.book_path is None:
                app._write_log("[dim]Select a book with /book to see its glossary.[/]")
                return
            lines = ["[bold]Glossary · 0 saved[/]", "Names are saved on acceptance or manual commit."]
            if app.state.glossary_candidates:
                lines.append("[cyan]Unconfirmed suggestions from the opening pages[/]")
                lines.append(", ".join(app.state.glossary_candidates))
            lines.append("Use /glossary add Source=Target to lock a term or /glossary scan --ai to scan.")
            app._write_log("\n".join(lines))
            return
        lines = ["[bold]Glossary[/]"]
        for label, terms in (("Learned", automatic), ("Manual", manual)):
            if terms:
                lines.append(f"[cyan]{label} ({len(terms)})[/]")
                lines.extend(f"  {escape_markup(src)} -> {escape_markup(dst)}" for src, dst in sorted(terms.items()))
        app._write_log("\n".join(lines))
        return

    action = args[0].lower()
    rest = args[1:]
    if not _require_idle(app, "modify or scan glossary"):
        return
    if action == "add" and rest:
        spec = " ".join(rest)
        src, dst = spec.split("=", 1) if "=" in spec else (spec, spec)
        src, dst = src.strip(), dst.strip()
        if not src or not dst:
            raise ValueError("Usage: /glossary add Source=Target")
        app.state.glossary[src] = dst
        app.state.save_book_glossary()
        app._write_log(f"[green]Glossary added:[/] {escape_markup(src)} -> {escape_markup(dst)}")
    elif action in ("rm", "remove", "del") and rest:
        key = " ".join(rest).strip()
        if key not in manual and key not in automatic:
            app._write_log(f"[yellow]Term not in glossary:[/] {escape_markup(key)}")
            return
        if learned:
            learned.forget(key)
        if key in app.state.glossary:
            del app.state.glossary[key]
            app.state.save_book_glossary()
        app._write_log(f"[green]Removed from glossary:[/] {escape_markup(key)}")
    elif action == "clear":
        if learned:
            learned.forget()
        app.state.glossary.clear()
        app.state.save_book_glossary()
        app._write_log("[green]Glossary cleared.[/]")
    elif action == "scan":
        if app.state.book_path is None:
            app._write_log("[red]Select a book first (/book).[/]")
            return
        if "--ai" in rest:
            app._write_log("[cyan]Scanning book excerpt with AI for glossary terms...[/]")
            app._start_ai_glossary_scan()
            return
        book = EpubParser().parse(str(app.state.book_path))
        all_paragraphs = [p for ch in book.chapters for p in ch.paragraphs]
        candidates = extract_glossary_candidates(all_paragraphs, min_count=2, limit=25)
        if not candidates:
            app._write_log("[dim]No recurring proper-noun candidates found.[/]")
        else:
            app._write_log("[bold]Glossary candidates:[/] " + escape_markup(", ".join(candidates)))
    else:
        app._write_log("Usage: /glossary [add Source=Target | rm Source | scan [--ai] | clear]")


def _cmd_style(app: "StetApp", args: list[str]) -> None:
    if not args:
        if not app.state.style_guide:
            app._write_log("[dim]No style guide set. Use /style <rules>, /style file <path>, or /style clear.[/]")
        else:
            app._write_log(f"[bold]Style guide:[/]\n{escape_markup(app.state.style_guide)}")
        return
    if not _require_idle(app, "change style guide"):
        return
    action = args[0].lower()
    if action == "clear":
        app.state.style_guide = ""
        app._write_log("[green]Style guide cleared.[/]")
    elif action == "file" and len(args) >= 2:
        path = Path(" ".join(args[1:]))
        app.state.style_guide = load_style_guide(path)
        app._write_log(f"[green]Loaded style guide from[/] {escape_markup(str(path))}")
    else:
        app.state.style_guide = " ".join(args).strip()
        app._write_log("[green]Style guide updated.[/]")


def _cmd_profile(app: "StetApp", args: list[str]) -> None:
    if not args or args[0].lower() == "list":
        names = list_profiles()
        if not names:
            app._write_log("[dim]No saved profiles. Use /profile save <name> to create one.[/]")
        else:
            app._write_log("[bold]Profiles:[/] " + escape_markup(", ".join(names)))
        return
    action = args[0].lower()
    name = " ".join(args[1:]).strip()
    if action == "save" and name:
        save_profile(name, app.state.to_stored_dict())
        app._write_log(f"[green]Saved profile[/] {escape_markup(name)}")
    elif action == "use" and name:
        if not _require_idle(app, "switch profile"):
            return
        previous = app.state
        cfg = load_config(profile=name)
        app.state = SessionState.from_config(
            cfg,
            input_path=previous.book_path,
            initial=previous.initial,
            final=previous.final,
            no_copy=previous.no_copy,
            bilingual=previous.bilingual,
            update_language=previous.update_language,
            resume=previous.resume,
            excluded=previous.excluded,
        )
        app.reset_run_state()
        app._refresh_ui()
        app._write_log(f"[green]Loaded profile[/] {escape_markup(name)}")
    elif action in ("rm", "delete", "del") and name:
        if delete_profile(name):
            app._write_log(f"[green]Deleted profile[/] {escape_markup(name)}")
        else:
            app._write_log(f"[yellow]Profile not found:[/] {escape_markup(name)}")
    else:
        app._write_log("Usage: /profile [list | use <name> | save <name> | rm <name>]")


def _cmd_preset(app: "StetApp", args: list[str]) -> None:
    if not args or args[0].lower() == "list":
        lines = [f"  [cyan]{p.name}[/] — {p.base_url} ({p.description})" for p in PROVIDER_PRESETS.values()]
        app._write_log("[bold]Provider presets:[/]\n" + "\n".join(lines))
        return
    if not _require_idle(app, "apply preset"):
        return
    preset = resolve_provider_preset(args[0])
    if preset.default_api_key or preset.base_url != app.state.editor_base_url:
        app.state.editor_api_key = preset.default_api_key
    app.state.editor_base_url = preset.base_url
    if preset.default_model:
        app.state.editor_model = preset.default_model
    app._refresh_ui()
    note = " Set your API key with ^K (/model)." if not preset.default_api_key else ""
    app._write_log(f"[green]Applied preset {preset.name}[/] ({preset.base_url}, model {preset.default_model}).{note}")


def _cmd_estimate(app: "StetApp", _args: list[str]) -> None:
    if app.state.book_path is None:
        app._write_log("[red]No book selected. Use /book or ^B first.[/]")
        return
    book = EpubParser().parse(str(app.state.book_path), protect_inline=app.state.mode == "translation")
    estimate = estimate_book_run(
        book,
        app.state.initial,
        app.state.final,
        max_chunk_tokens=app.state.max_chunk_tokens or None,
        opinion=app.state.style_review,
        fidelity=app.state.fidelity,
        excluded=app.state.excluded,
    )
    app._write_log(f"[cyan]{escape_markup(format_run_estimate(estimate))}[/]")


def _cmd_report(app: "StetApp", args: list[str]) -> None:
    if app._last_report is None:
        app._write_log("[dim]No completed run yet. Run /run first.[/]")
        return
    if args:
        target = Path(" ".join(args))
        books = [app.state.book_path] if app.state.book_path is not None else []
        saved = write_report(app._last_report, target, books=books)
        app._write_log(f"[green]Saved run report to[/] {escape_markup(str(saved))}")
        return
    rep = app._last_report
    app._write_log(
        f"[bold]Last run ({escape_markup(rep.book_name)}):[/] "
        f"{rep.accepted_count} accepted, {rep.kept_original_count} kept original, "
        f"{rep.failed_count} failed, {rep.skipped_count} skipped in {rep.elapsed_seconds:.1f}s "
        f"({rep.usage.total_tokens:,} tokens / {rep.usage.requests:,} requests)."
    )


def _cmd_diff(app: "StetApp", args: list[str]) -> None:
    if not _require_idle(app, "preview diff"):
        return
    if app.state.book_path is None:
        app._write_log("[red]No book selected. Use /book or ^B first.[/]")
        return
    index = _validate_chapter_index(app, args[0] if args else app.state.initial)
    app._write_log(f"[cyan]Generating diff preview for chapter {index:02d}...[/]")
    app._start_diff_preview(index)


def _cmd_retry(app: "StetApp", args: list[str]) -> None:
    if not _require_idle(app, "retry a chapter"):
        return
    if app.state.book_path is None:
        app._write_log("[red]No book selected. Use /book or ^B first.[/]")
        return
    if not args:
        app._write_log("Usage: /retry <chapter_index> [custom feedback]")
        return
    index = _validate_chapter_index(app, args[0])
    feedback = " ".join(args[1:]).strip()
    app._write_log(f"[cyan]Retrying chapter {index:02d}...[/]")
    app._start_retry_chapter(index, feedback)


def _cmd_review(app: "StetApp", args: list[str]) -> None:
    if not args:
        app._write_log(f"Manual review before commit: [bold]{'on' if app.state.manual_review else 'off'}[/]")
        return
    token = args[0].lower()
    if token in ("on", "true", "yes"):
        if not _require_idle(app, "change manual review setting"):
            return
        app.state.manual_review = True
        app._refresh_ui()
        app._write_log("[green]Manual review mode enabled.[/] /run will show side-by-side diffs before commit.")
        return
    if token in _FALSY_TOKENS - {"0"}:
        if not _require_idle(app, "change manual review setting"):
            return
        app.state.manual_review = False
        app._refresh_ui()
        app._write_log("[green]Manual review mode disabled.[/]")
        return
    if not _require_idle(app, "start single-chapter review"):
        return
    if app.state.book_path is None:
        app._write_log("[red]No book selected. Use /book or ^B first.[/]")
        return
    index = _validate_chapter_index(app, args[0])
    app._write_log(f"[cyan]Running edit & checks for manual review of chapter {index:02d}...[/]")
    app._start_single_chapter_review(index)


def _cmd_commit(app: "StetApp", _args: list[str]) -> None:
    app._handle_commit_command()


def _cmd_save(app: "StetApp", _args: list[str]) -> None:
    saved = app.state.save()
    app._write_log(f"[green]Saved configuration to[/] {escape_markup(str(saved))}")


def _cmd_test(app: "StetApp", _args: list[str]) -> None:
    app._test_endpoints()


def _cmd_run(app: "StetApp", _args: list[str]) -> None:
    app.action_start_run()


def _cmd_cancel(app: "StetApp", _args: list[str]) -> None:
    app.action_cancel_run()


_CommandHandler = Callable[["StetApp", list[str]], None]

_COMMAND_HANDLERS: dict[str, _CommandHandler] = {
    "/quit": _cmd_quit,
    "/exit": _cmd_quit,
    "/help": _cmd_help,
    "/book": _cmd_book,
    "/model": _cmd_model,
    "/options": _cmd_options,
    "/language": _cmd_language,
    "/mode": _cmd_mode,
    "/intensity": _cmd_intensity,
    "/temp": _cmd_temp,
    "/workers": _cmd_workers,
    "/range": _cmd_range,
    "/skip": _cmd_skip,
    "/opinion": _cmd_opinion,
    "/fidelity": _cmd_fidelity,
    "/glossary": _cmd_glossary,
    "/style": _cmd_style,
    "/profile": _cmd_profile,
    "/preset": _cmd_preset,
    "/estimate": _cmd_estimate,
    "/report": _cmd_report,
    "/diff": _cmd_diff,
    "/review": _cmd_review,
    "/commit": _cmd_commit,
    "/retry": _cmd_retry,
    "/save": _cmd_save,
    "/test": _cmd_test,
    "/run": _cmd_run,
    "/cancel": _cmd_cancel,
}


def execute_command(app: "StetApp", raw: str) -> None:
    """Parse and execute a slash command against the given StetApp."""
    try:
        parts = shlex.split(raw)
    except ValueError as exc:
        app._write_log(f"[red]Invalid command syntax: {escape_markup(str(exc))}[/]")
        return
    if not parts:
        return
    cmd = parts[0].lower()
    if cmd == "glossary" and len(parts) == 1:
        cmd = "/glossary"
    handler = _COMMAND_HANDLERS.get(cmd)
    if handler is None:
        app._write_log(f"[yellow]Unknown command:[/] {escape_markup(cmd)}. Type [bold]/help[/] for available commands.")
        return
    try:
        handler(app, parts[1:])
    except Exception as exc:
        app._write_log(f"[red]{escape_markup(str(exc))}[/]")
