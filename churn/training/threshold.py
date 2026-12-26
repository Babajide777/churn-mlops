"""Choose the churn probability above which a customer is flagged."""

from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

# Assumption: losing a customer costs as much as five wasted discounts. The dataset has no
# cost figures, so replace this with real ones when they're known.
MISSED_CHURNER_COST: Final = 5.0
WASTED_DISCOUNT_COST: Final = 1.0


@dataclass(frozen=True)
class ThresholdResult:
    """What happens when customers at or above `threshold` are flagged."""

    threshold: float
    caught: int
    missed: int
    wasted: int
    cost: float

    @property
    def recall(self) -> float:
        return self.caught / (self.caught + self.missed)

    @property
    def precision(self) -> float:
        flagged = self.caught + self.wasted
        return self.caught / flagged if flagged else 0.0


def evaluate_threshold(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    threshold: float,
    missed_cost: float = MISSED_CHURNER_COST,
    wasted_cost: float = WASTED_DISCOUNT_COST,
) -> ThresholdResult:
    churned = np.asarray(y_true) == 1
    flagged = np.asarray(probabilities) >= threshold
    missed = int((churned & ~flagged).sum())
    wasted = int((~churned & flagged).sum())
    return ThresholdResult(
        threshold=threshold,
        caught=int((churned & flagged).sum()),
        missed=missed,
        wasted=wasted,
        cost=missed * missed_cost + wasted * wasted_cost,
    )


def choose_threshold(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    missed_cost: float = MISSED_CHURNER_COST,
    wasted_cost: float = WASTED_DISCOUNT_COST,
) -> ThresholdResult:
    """Return the cheapest threshold from 0.01 to 0.99.

    Pass out-of-fold probabilities. A model is overconfident on data it was fitted on.
    """
    results = [
        evaluate_threshold(y_true, probabilities, i / 100, missed_cost, wasted_cost)
        for i in range(1, 100)
    ]
    return min(results, key=lambda result: result.cost)
