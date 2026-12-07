from typing import Never

import typer


def abort(message: str) -> Never:
    """Print ``message`` in red and abort; the note keeps it in tracebacks the TUI shows."""
    typer.secho(message, fg=typer.colors.RED, err=True)
    e = typer.Abort()
    e.add_note(message)
    raise e
