from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from backend.a01_config.a01_3_config_loader import get_config


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging() -> None:
    cfg = get_config().logging.logging

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(getattr(logging, str(cfg.get("level", "INFO")).upper()))

    formatter = (
        JsonFormatter()
        if str(cfg.get("format_type", "text")).lower() == "json"
        else logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
    )

    console_cfg = cfg.get("console", {})
    if console_cfg.get("enabled", True):
        handler = logging.StreamHandler()
        handler.setLevel(
            getattr(logging, str(console_cfg.get("level", "INFO")).upper())
        )
        handler.setFormatter(formatter)
        root.addHandler(handler)

    file_cfg = cfg.get("file", {})
    if file_cfg.get("enabled", True):
        directory = Path(file_cfg.get("directory", "logs"))
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / file_cfg.get("filename", "hybrid_rag.log")

        rotation = cfg.get("rotation", {})
        handler = RotatingFileHandler(
            path,
            maxBytes=int(rotation.get("max_bytes", 10_485_760)),
            backupCount=int(rotation.get("backup_count", 5)),
            encoding="utf-8",
        )
        handler.setLevel(
            getattr(logging, str(file_cfg.get("level", "DEBUG")).upper())
        )
        handler.setFormatter(formatter)
        root.addHandler(handler)
