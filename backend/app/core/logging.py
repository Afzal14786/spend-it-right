"""
Module Purpose:
    Configures consistent, human-readable structured logging for the FastAPI
    application, runtime ML agents, optimizer, and Co-Pilot orchestrator.

Layer:
    Backend Core — Logging (Phase 4.1)

Inputs & Outputs:
    Inputs: Log level string (e.g., 'INFO', 'DEBUG').
    Outputs: Configured standard-library Logger instances.

Key Design Decisions / Guardrails:
    1. Reload-Safe: Avoids attaching duplicate StreamHandlers when uvicorn runs
       with --reload during local development.
    2. Noise Control: Dampens overly verbose third-party HTTP client logs while
       keeping Spend It Right request, agent, and solver logs crisp.
"""

from __future__ import annotations

import logging
import sys

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(level: str = "INFO") -> None:
    """Initialize root logging once with a clean stdout handler."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
        root_logger.addHandler(handler)
    else:
        for handler in root_logger.handlers:
            handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))

    # Reduce noise from external SDKs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)
