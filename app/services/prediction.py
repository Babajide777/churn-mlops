"""Turn customers into predictions."""

from collections.abc import Sequence
from typing import Final
from uuid import uuid4

from app.prediction_log import PredictionLog, PredictionRecord
from app.predictors import ChurnPredictor
from app.schemas.model import HeldOutScores, ModelRead
from app.schemas.prediction import (
    BatchPredictionResponse,
    Customer,
    Prediction,
    PredictionResponse,
)

# API field -> training column.
TRAINING_COLUMNS: Final = {
    "tenure": "tenure",
    "monthly_charges": "MonthlyCharges",
    "partner": "Partner",
    "dependents": "Dependents",
    "phone_service": "PhoneService",
    "multiple_lines": "MultipleLines",
    "internet_service": "InternetService",
    "online_security": "OnlineSecurity",
    "online_backup": "OnlineBackup",
    "device_protection": "DeviceProtection",
    "tech_support": "TechSupport",
    "streaming_tv": "StreamingTV",
    "streaming_movies": "StreamingMovies",
    "contract": "Contract",
    "paperless_billing": "PaperlessBilling",
    "payment_method": "PaymentMethod",
}


def to_features(customer: Customer) -> dict[str, object]:
    """Build the same columns and values the model was trained on."""
    return {TRAINING_COLUMNS[field]: _to_training_value(value) for field, value in customer}


def _to_training_value(value: object) -> object:
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return value


class PredictionService:
    def __init__(self, predictor: ChurnPredictor, log: PredictionLog) -> None:
        self._predictor = predictor
        self._log = log
        self._metadata = predictor.metadata

    def predict(self, customer: Customer) -> PredictionResponse:
        prediction = self._score([customer])[0]
        return PredictionResponse(
            prediction_id=prediction.prediction_id,
            churn_probability=prediction.churn_probability,
            flagged=prediction.flagged,
            threshold=self._metadata.threshold,
            model_version=self._metadata.mlflow_model_version,
        )

    def predict_batch(self, customers: Sequence[Customer]) -> BatchPredictionResponse:
        return BatchPredictionResponse(
            predictions=self._score(customers),
            threshold=self._metadata.threshold,
            model_version=self._metadata.mlflow_model_version,
        )

    def describe_model(self) -> ModelRead:
        meta = self._metadata
        scores = None
        if (
            meta.test_avg_precision is not None
            and meta.test_roc_auc is not None
            and meta.test_recall is not None
            and meta.test_precision is not None
        ):
            scores = HeldOutScores(
                avg_precision=meta.test_avg_precision,
                roc_auc=meta.test_roc_auc,
                recall=meta.test_recall,
                precision=meta.test_precision,
            )
        return ModelRead(
            name=meta.model,
            version=meta.mlflow_model_version,
            mlflow_run_id=meta.mlflow_run_id,
            threshold=meta.threshold,
            features=meta.features,
            test_scores=scores,
        )

    def _score(self, customers: Sequence[Customer]) -> list[Prediction]:
        features = [to_features(customer) for customer in customers]
        predictions = [
            Prediction(
                prediction_id=uuid4().hex,
                churn_probability=probability,
                flagged=probability >= self._metadata.threshold,
            )
            for probability in self._predictor.predict(features)
        ]
        self._log.write(
            [
                PredictionRecord(
                    prediction_id=prediction.prediction_id,
                    model_version=self._metadata.mlflow_model_version,
                    churn_probability=prediction.churn_probability,
                    flagged=prediction.flagged,
                    features=customer_features,
                )
                for prediction, customer_features in zip(predictions, features, strict=True)
            ]
        )
        return predictions
