from pydantic import BaseModel, Field


class HeldOutScores(BaseModel):
    """How the model did on customers it never saw during training."""

    avg_precision: float
    roc_auc: float
    recall: float = Field(description="Share of churners it catches.")
    precision: float = Field(description="Share of flagged customers who really churn.")


class ModelRead(BaseModel):
    name: str = Field(examples=["logistic_regression"])
    version: str = Field(examples=["1"])
    mlflow_run_id: str
    threshold: float
    features: list[str]
    test_scores: HeldOutScores | None = Field(description="Null if it hasn't been evaluated.")
