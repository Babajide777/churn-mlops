"""Where predictions are recorded, so they can be checked later."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class PredictionRecord:
    prediction_id: str
    model_version: str
    churn_probability: float
    flagged: bool
    features: Mapping[str, object]


class PredictionLog(Protocol):
    def write(self, records: Sequence[PredictionRecord]) -> None:
        """Store the records. Must never raise: a logging fault shouldn't fail a request."""
        ...


class NoPredictionLog:
    """Used when logging is turned off."""

    def write(self, records: Sequence[PredictionRecord]) -> None:
        pass
