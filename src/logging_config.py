from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone


class DualFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:  # type: ignore[override]
        timestamp = datetime.now(timezone.utc).isoformat()
        pretty = f"{timestamp} | {record.levelname:<8} | {record.name} | {record.getMessage()}"
        payload = {
            "ts": timestamp,
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        json_line = json.dumps(payload, ensure_ascii=True)
        return f"{pretty}\n{json_line}"


def setup_logging() -> None:
    level = os.getenv("LOG_LEVEL", "INFO").upper()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(DualFormatter())
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers = [handler]


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
