from karotte.schemas.scoring import Scoring
from karotte.text import escape_surrogates


class StudentMisbehaviorError(Exception):
    """The student did something illegitimate. Raise this from scoring-time env
    code (pre_scoring_hook, judges) so karotte scores the run 0 instead of
    treating it as an infra error."""


def misbehavior_scoring(error: StudentMisbehaviorError) -> Scoring:
    """The message routinely quotes student-chosen filenames, so escape any
    surrogates before they land in metadata and break event serialization. The
    type tells a sweep that failed, maybe through the sandbox's own fault, from
    a submission that broke a rule."""
    return Scoring(
        score=0.0,
        metadata={
            "misbehavior": escape_surrogates(str(error)),
            "misbehavior_type": type(error).__name__,
        },
        continue_task=False,
    )
