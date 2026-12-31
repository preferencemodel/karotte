# pyright: reportImportCycles=false

import json
from dataclasses import dataclass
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


def _ref_to(text: str, refs: dict[str, str]) -> str:
    """The key in ``refs`` that has ``text``: an existing one, or a new ``detail_N``."""
    for key, known in refs.items():
        if known == text:
            return key
    number = 1
    while (ref := f"detail_{number}") in refs:
        number += 1
    refs[ref] = text
    return ref


def _format_metadata_tree(
    metadata: Any, prefix: str, refs: dict[str, str]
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
            ref = _ref_to(text, refs)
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


@dataclass(frozen=True)
class _Evaluated:
    name: str
    scoring: Scoring
    children: list["_Evaluated | str"]
    """Of a composite: its judges in order, just the name of one not evaluated."""


def _format_tree(node: _Evaluated, prefix: str, refs: dict[str, str]) -> list[str]:
    """The lines below the node's own."""
    if not node.children:
        return _format_metadata_tree(node.scoring.metadata, prefix, refs)
    lines = [prefix + "│"]
    for i, child in enumerate(node.children):
        last = i == len(node.children) - 1
        branch = prefix + ("└─ " if last else "├─ ")
        child_prefix = prefix + ("   " if last else "│  ")
        if isinstance(child, str):
            lines.append(f"{branch}⊘  {child} (not evaluated)")
            continue
        lines.append(branch + _heading(child.name, child.scoring))
        below = _format_tree(child, child_prefix, refs)
        lines.extend(below)
        if below and not last:
            lines.append(child_prefix.rstrip())
    return lines


class _CompositeJudge(Judge):
    """Base class for composite judges that evaluate multiple judges in sequence.

    The metadata is that of the judge that decided the score, as without a composite,
    plus every judge's as text under ``judges``.
    """

    _display_name: str  # Subclasses must define this

    def __init__(self, judges: list[Judge], mode: _ShortCircuitMode) -> None:
        if not judges:
            raise ValueError("Composite judge requires at least one judge")
        self.judges: Final = judges
        self._mode: Final = mode

    @override
    def evaluate(self, transcript: Transcript) -> Scoring:
        root = self._evaluate(transcript)
        scoring = root.scoring
        decided: Any = scoring.metadata
        own: dict[str, Any] = dict(decided) if isinstance(decided, dict) else {}
        own.pop("judges", None)
        # A long value is there once: the tree names the key that has it.
        refs = {key: _format_value(value) for key, value in own.items()}
        lines = [_heading(root.name, scoring), *_format_tree(root, "", refs)]
        metadata = {**own, "judges": "\n".join(lines)}
        metadata |= {ref: text for ref, text in refs.items() if ref not in own}
        return Scoring(scoring.score, metadata, scoring.continue_task)

    def _evaluate(self, transcript: Transcript) -> _Evaluated:
        children: list[_Evaluated | str] = []
        scoring: Scoring | None = None
        stop = False
        for judge in self.judges:
            name = getattr(judge, "_display_name", type(judge).__name__)
            if stop:
                children.append(name)
                continue

            if isinstance(judge, _CompositeJudge):
                child = judge._evaluate(transcript)
            else:
                child = _Evaluated(name, judge.evaluate(transcript), [])
            children.append(child)
            scoring = child.scoring

            stop = (
                scoring.continue_task is False and self._mode == _ShortCircuitMode.AND
            ) or (scoring.continue_task is True and self._mode == _ShortCircuitMode.OR)

        assert scoring is not None
        return _Evaluated(self._display_name, scoring, children)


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
