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
            finite = math.isfinite(self.score)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError("The score must be representable as a finite float")
