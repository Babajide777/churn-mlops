"""Summarise what the training customers looked like, so later customers can be compared.

Training saves this next to the model. For a live model that doesn't have one yet:
    uv run python -m churn.monitoring.reference
"""

import json
from dataclasses import asdict, dataclass
from typing import Final

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd

from churn.data.clean import clean
from churn.data.load import load_raw
from churn.data.schema import ALLOWED_VALUES
from churn.features.columns import ONE_HOT_COLS, SCALED_COLS
from churn.paths import MODEL_FILE, MODELS_DIR, REFERENCE_FILE
from churn.training.compare import out_of_fold_probabilities
from churn.training.split import split

PROBABILITY: Final = "churn_probability"
BINS: Final = 10


@dataclass(frozen=True)
class NumberProfile:
    """Bin edges, and the share of customers in each bin."""

    edges: list[float]
    shares: list[float]


@dataclass(frozen=True)
class Reference:
    customers: int
    numbers: dict[str, NumberProfile]
    categories: dict[str, dict[str, float]]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "Reference":
        raw = json.loads(text)
        return cls(
            customers=raw["customers"],
            numbers={name: NumberProfile(**profile) for name, profile in raw["numbers"].items()},
            categories=raw["categories"],
        )


def build_reference(X: pd.DataFrame, probabilities: npt.ArrayLike) -> Reference:
    data = X.assign(**{PROBABILITY: np.asarray(probabilities)})
    numbers = {}
    for name in (*SCALED_COLS, PROBABILITY):
        # Bins that each hold about a tenth of customers. The ends are left open, so new values
        # outside the training range are still counted.
        edges = np.unique(np.quantile(data[name], np.linspace(0, 1, BINS + 1)))[1:-1]
        numbers[name] = NumberProfile(edges.tolist(), number_shares(data[name], edges))
    return Reference(
        customers=len(data),
        numbers=numbers,
        categories={name: category_shares(data[name], name) for name in ONE_HOT_COLS},
    )


def number_shares(values: pd.Series, edges: npt.ArrayLike) -> list[float]:
    bins = np.digitize(values, np.asarray(edges))
    counts = np.bincount(bins, minlength=np.size(edges) + 1)
    shares: list[float] = (counts / len(values)).tolist()
    return shares


def category_shares(values: pd.Series, name: str) -> dict[str, float]:
    shares = values.value_counts(normalize=True)
    return {str(c): float(shares.get(c, 0.0)) for c in sorted(map(str, ALLOWED_VALUES[name]))}


def main() -> None:
    data = split(clean(load_raw()))
    model = joblib.load(MODELS_DIR / MODEL_FILE)
    probabilities = out_of_fold_probabilities(model, data.X_train, data.y_train)
    path = MODELS_DIR / REFERENCE_FILE
    path.write_text(build_reference(data.X_train, probabilities).to_json(), encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
