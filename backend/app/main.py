"""
Module Purpose:
    FastAPI application entry point for Spend It Right. Configures structured
    logging, CORS for local and deployed Next.js frontends, lifespan pre-warming
    of all ML agent bundles, request latency logging, and API routing.

Layer:
    Backend Application Entry Point (Phase 4.5)

Inputs & Outputs:
    Inputs:
        - BackendSettings from backend/app/core/config.py
        - API router from backend/app/api/routes.py
    Outputs:
        - ASGI FastAPI application `app` served via Uvicorn.

Key Design Decisions / Guardrails:
    1. Lifespan Pre-Warming: Loads the SQLite catalog and all 3 trained joblib
       agent bundles once at startup so the first user request never suffers a
       cold-load spike.
    2. Root Health Alias: Exposes /health alongside /api/v1/health for Render
       zero-downtime health probes.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import health_check
from backend.app.api.routes import router as api_v1_router
from backend.app.copilot.orchestrator import get_orchestrator
from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging, get_logger
from backend.app.schemas.chat import HealthStatusResponse

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Pre-warm all trained ML agents and Co-Pilot orchestrator on startup."""
    start = time.perf_counter()
    orchestrator = get_orchestrator()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    logger.info(
        "Spend It Right API ready (%d creators loaded in %.0f ms, cutoff=%s)",
        len(orchestrator.all_handles),
        elapsed_ms,
        settings.cutoff_date_t0,
    )
    yield
    logger.info("Shutting down Spend It Right API")


def create_app() -> FastAPI:
    """Create and configure the Spend It Right FastAPI ASGI application."""
    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "AI-driven creator campaign budget optimizer combining Trend Scout, "
            "Influencer Intel (80% CQR), Campaign Auditor, and HiGHS MILP."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def log_request_latency(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        started = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - started) * 1000.0
        logger.info(
            "%s %s -> %d (%.1f ms)",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )
        return response

    application.include_router(api_v1_router, prefix=settings.api_prefix)

    @application.get("/", tags=["system"])
    def root_info() -> dict[str, str]:
        """Minimal service metadata endpoint."""
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs",
            "health": "/health",
            "api_prefix": settings.api_prefix,
        }

    @application.get("/health", response_model=HealthStatusResponse, tags=["system"])
    def root_health() -> HealthStatusResponse:
        """Render-friendly top-level health probe."""
        return health_check()

    return application


app = create_app()
