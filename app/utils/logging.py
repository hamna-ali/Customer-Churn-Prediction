"""Structured logging with contextual request ID propagation and PII safety."""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any, Dict

# Context variable tracking active HTTP Request ID across async coroutines
request_id_ctx_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


class StructuredJsonFormatter(logging.Formatter):
    """JSON log formatter adhering to cloud-native structured logging standards."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_ctx_var.get(),
        }

        # Include extra fields if provided
        if hasattr(record, "extra") and isinstance(record.extra, dict):
            # Sanitize to prevent accidental PII exposure
            sanitized = {
                k: v
                for k, v in record.extra.items()
                if k not in ("password", "token", "secret", "credit_card", "ssn")
            }
            log_entry.update(sanitized)

        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_entry)


def setup_logging(log_level: str = "INFO", json_format: bool = False) -> logging.Logger:
    """Initialize root and application loggers."""
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level.upper())

    # Avoid duplicate handlers if reloaded
    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        if json_format:
            handler.setFormatter(StructuredJsonFormatter())
        else:
            fmt = "[%(asctime)s] [%(levelname)s] [req:%(request_id)s] %(name)s: %(message)s"
            formatter = logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S")

            # Factory to inject request_id dynamically
            old_factory = logging.getLogRecordFactory()

            def record_factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
                rec = old_factory(*args, **kwargs)
                rec.request_id = request_id_ctx_var.get()
                return rec

            logging.setLogRecordFactory(record_factory)
            handler.setFormatter(formatter)

        root_logger.addHandler(handler)

    logger = logging.getLogger("churn.api")
    logger.setLevel(log_level.upper())
    return logger
