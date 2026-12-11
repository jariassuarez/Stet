"""Interactive terminal console for Stet."""

from pathlib import Path

from stet.config import Config
from stet.tui.app import StetApp
from stet.tui.state import SessionState


def run_tui(
    *,
    config: Config,
    input_path: Path | None = None,
    output_dir: Path | None = None,
    initial: int = 0,
    final: int = 0,
    opinion: bool | None = None,
    fidelity: bool | None = None,
    no_copy: bool = False,
    structured_output: bool | None = None,
    glossary: dict[str, str] | None = None,
    bilingual: bool = False,
    update_language: bool = False,
    resume: bool = True,
    excluded: tuple[int, ...] = (),
) -> int:
    """Launch Stet's interactive console and return its exit code."""
    state = SessionState.from_config(
        config,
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
    app = StetApp(state)
    result = app.run()
    return 0 if result is None else result


__all__ = ["StetApp", "run_tui"]
