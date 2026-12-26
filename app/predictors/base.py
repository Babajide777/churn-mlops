"""What the API needs from a model, whatever library or file format is behind it."""

from collections.abc import Mapping, Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class ModelMetadata(BaseModel):
    """The `metadata.json` that training saves next to the model."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    model: str
    threshold: float = Field(ge=0, le=1)
    features: list[str]
    mlflow_model_version: str
    mlflow_run_id: str

    # Added by churn.training.evaluate, so missing until that has been run.
    test_avg_precision: float | None = None
    test_roc_auc: float | None = None
    test_recall: float | None = None
    test_precision: float | None = None


class ChurnPredictor(Protocol):
    @property
    def metadata(self) -> ModelMetadata: ...

    def predict(self, customers: Sequence[Mapping[str, object]]) -> list[float]:
        """Return each customer's churn probability, in the order given.

        Each customer maps every training column to its value.
        """
        ...


class ModelLoadError(Exception):
    """The model files are missing, unreadable or don't match this code."""
