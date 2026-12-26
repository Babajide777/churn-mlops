"""Application settings, loaded from environment variables (and `.env` in local dev)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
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
        return self.environment != "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()
