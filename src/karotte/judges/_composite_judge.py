# pyright: reportImportCycles=false

import json
from enum import Enum
from typing import Any, Final, final, override

from karotte.judges.judge import Judge
from karotte.schemas.scoring import Scoring
from karotte.schemas.transcript import Transcript

_MAX_INLINE_CHARS = 200
_PREVIEW_CHARS = 60


class _ShortCircuitMode(Enum):
    AND = "AND"  # short-circuit on failure
    OR = "OR"  # short-circuit on success


def _heading(name: str, scoring: Scoring) -> str:
    icon = "✔ " if scoring.continue_task else "❗"
    return f"{icon} {name} (score: {scoring.score})"


def _format_metadata_tree(
    metadata: Any, prefix: str, details: dict[str, str]
) -> list[str]:
    if not metadata:
        return []
    if not isinstance(metadata, dict):
        metadata = {"metadata": metadata}

    lines: list[str] = []
    for index, (key, value) in enumerate(metadata.items()):
        last = index == len(metadata) - 1
        branch = "└─ " if last else "├─ "
        text = _format_value(value)
        if len(text) > _MAX_INLINE_CHARS:
            ref = details.setdefault(text, f"detail_{len(details) + 1}")
            preview = text[:_PREVIEW_CHARS].splitlines()[0].rstrip()
            text = f"{preview}… → {ref} ({len(text):,} chars)"

        first, *rest = f"{key}: {text}".splitlines()
        lines.append(f"{prefix}{branch}{first}")
        indent = "   " if last else "│  "
        lines.extend(f"{prefix}{indent}{line}" for line in rest)

    return lines


def _format_value(value: Any) -> str:
    """Format a value for display. Uses JSON for complex types."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str | int | float):
        return str(value)
    try:
        return json.dumps(value)
    except (TypeError, ValueError):
        return str(value)


class _CompositeJudge(Judge):
    """Base class for composite judges that evaluate multiple judges in sequence."""

    _display_name: str  # Subclasses must define this

    def __init__(self, judges: list[Judge], mode: _ShortCircuitMode) -> None:
        if not judges:
            raise ValueError("Composite judge requires at least one judge")
        self.judges: Final = judges
        self._mode: Final = mode

    @override
    def evaluate(self, transcript: Transcript) -> Scoring:
        details: dict[str, str] = {}
        scoring, lines = self._evaluate(transcript, "", details)
        tree = "\n".join([_heading(self._display_name, scoring), *lines])
        metadata = {"judges": tree}
        metadata.update({ref: text for text, ref in details.items()})
        return Scoring(scoring.score, metadata, scoring.continue_task)

    def _evaluate(
        self, transcript: Transcript, prefix: str, details: dict[str, str]
    ) -> tuple[Scoring, list[str]]:
        lines = [prefix + "│"]
        scoring: Scoring | None = None
        stop = False
        for i, judge in enumerate(self.judges):
            last = i == len(self.judges) - 1
            branch = prefix + ("└─ " if last else "├─ ")
            child_prefix = prefix + ("   " if last else "│  ")
            name = getattr(judge, "_display_name", type(judge).__name__)
            if stop:
                lines.append(f"{branch}⊘  {name} (not evaluated)")
                continue

            if isinstance(judge, _CompositeJudge):
                scoring, children = judge._evaluate(transcript, child_prefix, details)
            else:
                scoring = judge.evaluate(transcript)
                children = _format_metadata_tree(
                    scoring.metadata, child_prefix, details
                )

            lines.append(branch + _heading(name, scoring))
            lines.extend(children)
            if children and not last:
                lines.append(child_prefix.rstrip())

            stop = (
                scoring.continue_task is False and self._mode == _ShortCircuitMode.AND
            ) or (scoring.continue_task is True and self._mode == _ShortCircuitMode.OR)

        assert scoring is not None
        return scoring, lines


@final
class AndJudge(_CompositeJudge):
    """Evaluates multiple judges in sequence. Short-circuits on first failure.

    Returns the first failing Scoring, or the last Scoring if all pass.
    """

    _display_name = "And"

    def __init__(self, judges: list[Judge]) -> None:
        super().__init__(judges, _ShortCircuitMode.AND)


@final
class OrJudge(_CompositeJudge):
    """Evaluates multiple judges in sequence. Short-circuits on first success.

    Returns the first passing Scoring, or the last Scoring if all fail.
    """

    _display_name = "Or"

    def __init__(self, judges: list[Judge]) -> None:
        super().__init__(judges, _ShortCircuitMode.OR)
