"""
Module Purpose:
    Loads strongly typed runtime configuration for the FastAPI backend from
    environment variables and central ML project constants.

Layer:
    Backend Core — Configuration (Phase 4.1)

Inputs & Outputs:
    Inputs:
        - Environment variables (loaded via python-dotenv from .env)
        - Shared path & modeling constants from ml/config.py
    Outputs:
        - Frozen BackendSettings instance via cached get_settings().

Key Design Decisions / Guardrails:
    1. Single Source of Truth: Artifact paths and temporal cutoffs are imported
       directly from ml.config so training and serving never drift out of sync.
    2. Safe Defaults: Fails gracefully if GEMINI_API_KEY is absent so unit tests
       and deterministic optimizer endpoints can run offline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

from ml.config import (
    ARTIFACTS_DIR,
    CATALOG_DB_PATH,
    CUTOFF_DATE_T0,
    DEFAULT_CAMPAIGN_BUDGET_INR,
    DEFAULT_RISK_AVERSION_LAMBDA,
    MAX_CREATOR_BUDGET_SHARE,
    MODELS_DIR,
    MULTI_POST_REACH_MULTIPLIERS,
    PROJECT_ROOT,
    REPORTS_DIR,
)

load_dotenv(PROJECT_ROOT / ".env", override=False)

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:3000",
    "http://127.0.0.1:3000",
)


def _parse_cors_origins(raw_value: str | None) -> tuple[str, ...]:
    """Parse comma-separated CORS origins from env into a clean tuple."""
    if not raw_value or not raw_value.strip():
        return DEFAULT_CORS_ORIGINS
    origins = tuple(item.strip() for item in raw_value.split(",") if item.strip())
    return origins or DEFAULT_CORS_ORIGINS


@dataclass(frozen=True)
class BackendSettings:
    """Immutable runtime settings for the Spend It Right FastAPI service."""

    app_name: str
    app_version: str
    environment: str
    log_level: str
    api_prefix: str
    cors_origins: tuple[str, ...]

    # LLM Co-Pilot configuration
    gemini_api_key: str | None
    gemini_chat_model: str
    llm_temperature: float

    # Artifact & catalog paths
    project_root: Path
    artifacts_dir: Path
    models_dir: Path
    reports_dir: Path
    catalog_db_path: Path

    # Modeling & planning defaults
    cutoff_date_t0: str
    default_budget_inr: int
    max_creator_budget_share: float
    default_risk_lambda: float
    multi_post_multipliers: tuple[tuple[int, float], ...]

    @property
    def has_gemini_key(self) -> bool:
        """Return True when a non-placeholder Gemini API key is configured."""
        return bool(
            self.gemini_api_key
            and self.gemini_api_key.strip()
            and self.gemini_api_key != "your_gemini_api_key_here"
        )

    @property
    def multi_post_multiplier_map(self) -> dict[int, float]:
        """Return post-count -> diminishing reach multiplier lookup."""
        return dict(self.multi_post_multipliers)


@lru_cache(maxsize=1)
def get_settings() -> BackendSettings:
    """Return cached singleton runtime settings."""
    return BackendSettings(
        app_name="Spend It Right API",
        app_version="1.0.0",
        environment=os.getenv("APP_ENV", "development"),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        api_prefix="/api/v1",
        cors_origins=_parse_cors_origins(os.getenv("CORS_ORIGINS")),
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        gemini_chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite"),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
        project_root=PROJECT_ROOT,
        artifacts_dir=ARTIFACTS_DIR,
        models_dir=MODELS_DIR,
        reports_dir=REPORTS_DIR,
        catalog_db_path=CATALOG_DB_PATH,
        cutoff_date_t0=CUTOFF_DATE_T0,
        default_budget_inr=DEFAULT_CAMPAIGN_BUDGET_INR,
        max_creator_budget_share=MAX_CREATOR_BUDGET_SHARE,
        default_risk_lambda=DEFAULT_RISK_AVERSION_LAMBDA,
        multi_post_multipliers=tuple(sorted(MULTI_POST_REACH_MULTIPLIERS.items())),
    )
