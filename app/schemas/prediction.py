"""Request and response bodies for predictions."""

from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_BATCH_SIZE: Final = 1000

InternetService = Literal["DSL", "Fiber optic", "No"]
Contract = Literal["Month-to-month", "One year", "Two year"]
PaymentMethod = Literal[
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]


class Customer(BaseModel):
    """One customer to score.

    Strict on purpose: unknown fields, wrong types and contradictions are errors, because a
    model returns a confident answer even when its input makes no sense.
    """

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        json_schema_extra={
            "example": {
                "tenure": 2,
                "monthly_charges": 85.5,
                "partner": False,
                "dependents": False,
                "phone_service": True,
                "multiple_lines": False,
                "internet_service": "Fiber optic",
                "online_security": False,
                "online_backup": False,
                "device_protection": False,
                "tech_support": False,
                "streaming_tv": True,
                "streaming_movies": True,
                "contract": "Month-to-month",
                "paperless_billing": True,
                "payment_method": "Electronic check",
            }
        },
    )

    tenure: int = Field(ge=0, le=600, description="Whole months as a customer; 0 if new.")
    monthly_charges: float = Field(gt=0, le=10_000, allow_inf_nan=False)
    partner: bool
    dependents: bool
    phone_service: bool
    multiple_lines: bool = Field(description="Needs `phone_service`.")
    internet_service: InternetService
    online_security: bool = Field(description="Needs `internet_service`, like all add-ons.")
    online_backup: bool
    device_protection: bool
    tech_support: bool
    streaming_tv: bool
    streaming_movies: bool
    contract: Contract
    paperless_billing: bool
    payment_method: PaymentMethod

    @model_validator(mode="after")
    def _services_must_agree(self) -> Self:
        if self.multiple_lines and not self.phone_service:
            raise ValueError("multiple_lines can't be true when phone_service is false")
        if self.internet_service == "No":
            add_ons = (
                "online_security",
                "online_backup",
                "device_protection",
                "tech_support",
                "streaming_tv",
                "streaming_movies",
            )
            active = [name for name in add_ons if getattr(self, name)]
            if active:
                raise ValueError(f"{', '.join(active)} can't be true without internet_service")
        return self


class Prediction(BaseModel):
    prediction_id: str = Field(
        description="Keep this with the customer, to match the prediction to what they did later."
    )
    churn_probability: float = Field(ge=0, le=1, examples=[0.71])
    flagged: bool = Field(description="True when the probability reaches the threshold.")


class ModelReference(BaseModel):
    """What produced a prediction, so it can be traced later."""

    threshold: float = Field(examples=[0.16])
    model_version: str = Field(examples=["1"])


class PredictionResponse(Prediction, ModelReference):
    pass


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customers: Annotated[list[Customer], Field(min_length=1, max_length=MAX_BATCH_SIZE)]


class BatchPredictionResponse(ModelReference):
    predictions: list[Prediction] = Field(description="In the same order as `customers`.")
