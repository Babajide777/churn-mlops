"""Append predictions to a daily file, one JSON object per line."""

import json
import os
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

from app.core.logging import get_logger
from app.prediction_log.base import PredictionRecord

logger = get_logger(__name__)


class JsonlPredictionLog:
    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._lock = Lock()  # requests run in several threads

    def write(self, records: Sequence[PredictionRecord]) -> None:
        now = datetime.now(UTC)
        lines = "".join(
            json.dumps({"timestamp": now.isoformat(), **asdict(record)}) + "\n"
            for record in records
        )
        # The process ID keeps several API workers from writing to the same file.
        path = self._folder / f"predictions-{now:%Y-%m-%d}-{os.getpid()}.jsonl"
        try:
            with self._lock, path.open("a", encoding="utf-8") as file:
                file.write(lines)
        except OSError as error:
            logger.error("prediction_log_failed", reason=str(error), records=len(records))
