"""Application settings, loaded from environment variables (and `.env` in local dev)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from churn.paths import MODELS_DIR

Environment = Literal["local", "test", "staging", "production"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Churn Prediction API"
    app_version: str = "0.1.0"
    environment: Environment = "local"

    api_v1_prefix: str = "/api/v1"

    # Callers send this in the X-API-Key header. Required in staging and production; when it's
    # unset locally, no key is needed.
    api_key: SecretStr | None = Field(default=None, min_length=32)

    # Requests allowed per minute, across all callers. Counted in memory, so each running copy
    # of the API has its own count.
    rate_limit_per_minute: int = Field(default=120, ge=1)

    # Defaults to on everywhere except production.
    enable_docs: bool | None = None

    log_level: LogLevel = "INFO"
    log_json: bool = True

    cors_origins: list[str] = Field(default_factory=list)

    # Folder holding model.onnx and metadata.json.
    model_dir: Path = MODELS_DIR

    # Folder for a record of every prediction, used to check for drift. Off when unset.
    # It holds customer details (no names or IDs), so treat it as personal data.
    prediction_log_dir: Path | None = None

    # Enough for a full batch of 1,000 customers.
    max_request_body_bytes: int = Field(default=1024 * 1024, gt=0)

    @property
    def docs_enabled(self) -> bool:
        if self.enable_docs is not None:
            return self.enable_docs
        return self.environment != "production"

    @field_validator("api_key", mode="before")
    @classmethod
    def _blank_key_means_unset(cls, value: object) -> object:
        # `API_KEY=` (as copied from .env.example) means "not set", not "".
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def _require_key_when_deployed(self) -> Self:
        if self.environment in {"staging", "production"} and self.api_key is None:
            raise ValueError("API_KEY must be set in staging and production.")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
