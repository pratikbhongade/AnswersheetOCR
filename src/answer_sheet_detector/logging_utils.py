from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
from typing import Any


LOG_DIR = Path("logs")
LOG_FILE = LOG_DIR / "inferentics.log"
_CONFIGURED = False


def configure_logging() -> Path:
    global _CONFIGURED
    if _CONFIGURED:
        return LOG_FILE

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger("answer_sheet_detector")
    root_logger.setLevel(logging.INFO)
    root_logger.propagate = False

    if not root_logger.handlers:
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler = RotatingFileHandler(
            LOG_FILE,
            maxBytes=1_500_000,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    _CONFIGURED = True
    return LOG_FILE


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(f"answer_sheet_detector.{name}")


def log_event(logger: logging.Logger, message: str, **fields: Any) -> None:
    if fields:
        serialized = json.dumps(fields, ensure_ascii=True, sort_keys=True, default=str)
        logger.info("%s | %s", message, serialized)
    else:
        logger.info("%s", message)
