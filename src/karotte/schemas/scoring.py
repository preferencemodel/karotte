import math
from dataclasses import dataclass
from typing import Any

# Add more if necessary
MetadataType = Any

type Score = float
type Metadata = dict[str, MetadataType]
type ContinueTask = bool


@dataclass(frozen=True)
class Scoring:
    score: Score
    metadata: Metadata
    continue_task: ContinueTask

    def __post_init__(self) -> None:
        # JSON serialization turns non-finite floats into null.
        try:
            if math.isfinite(self.score):
                return
        except OverflowError as exc:
            raise ValueError(
                "Expected a finite score, but the value is too large for a float"
            ) from exc
        except TypeError as exc:
            raise ValueError(
                f"Expected a finite score, got {type(self.score).__name__}"
            ) from exc
        raise ValueError(f"Expected a finite score, got {self.score!r}")
