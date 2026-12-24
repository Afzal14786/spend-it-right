"""
Module Purpose:
    Exposes the Spend It Right v1 REST API endpoints for zero-form campaign
    planning, grounded Co-Pilot pushback, anonymized creator catalog browsing,
    Trend Scout forecasts, and Phase 3 validation metrics.

Layer:
    Backend API — REST Route Handlers (Phase 4.5)

Inputs & Outputs:
    Inputs:
        - Validated Pydantic request bodies and query parameters
        - Singleton CampaignCopilotOrchestrator & MultiAgentScoringEngine
    Outputs:
        - OpenAPI-documented Pydantic JSON responses consumed by Next.js UI.

Key Design Decisions / Guardrails:
    1. Thin Route Layer: All ML inference, conflict resolution, and HiGHS MILP
       logic live in agents/optimizer/copilot modules; routes only validate,
       dispatch, and map missing resources to clean HTTP 404 responses.
    2. Evidence Transparency: Exposes /validation/summary directly from
       artifacts/reports/validation_report.json so the UI shows real Phase 3
       benchmarks without hardcoding numbers.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException

from backend.app.agents.conflict_resolver import get_scoring_engine
from backend.app.copilot.orchestrator import get_orchestrator
from backend.app.core.config import get_settings
from backend.app.schemas.campaign import (
    PRICING_DISCLOSURE_TEXT,
    VALID_NICHES,
    CampaignConstraints,
    CampaignPlanResponse,
    PlanGenerateRequest,
)
from backend.app.schemas.chat import (
    CreatorSpotlight,
    HealthStatusResponse,
    PushbackRequest,
    PushbackResponse,
    ValidationMetricsResponse,
)

router = APIRouter()


@router.get("/health", response_model=HealthStatusResponse, tags=["system"])
def health_check() -> HealthStatusResponse:
    """Report artifact readiness, loaded ML agents, and Gemini configuration."""
    settings = get_settings()
    engine = get_scoring_engine()
    readiness = engine.get_readiness_info()
    models_loaded: dict[str, bool] = readiness["models_loaded"]
    all_ready = bool(readiness["catalog_loaded"] and all(models_loaded.values()))

    return HealthStatusResponse(
        status="ok" if all_ready else "degraded",
        app_name=settings.app_name,
        app_version=settings.app_version,
        as_of_cutoff_t0=settings.cutoff_date_t0,
        catalog_loaded=bool(readiness["catalog_loaded"]),
        num_creators=int(readiness["num_creators"]),
        models_loaded=models_loaded,
        gemini_configured=settings.has_gemini_key,
    )


@router.post("/plans/generate", response_model=CampaignPlanResponse, tags=["plans"])
def generate_campaign_plan(req: PlanGenerateRequest) -> CampaignPlanResponse:
    """Turn a plain-language campaign goal into an optimized spending plan."""
    orchestrator = get_orchestrator()
    return orchestrator.generate_plan(req)


@router.get("/plans/{plan_id}", response_model=CampaignPlanResponse, tags=["plans"])
def get_cached_plan(plan_id: str) -> CampaignPlanResponse:
    """Fetch a previously generated plan from the in-memory session store."""
    orchestrator = get_orchestrator()
    plan = orchestrator.get_plan_by_id(plan_id)
    if plan is None:
        raise HTTPException(
            status_code=404,
            detail=f"Plan '{plan_id}' was not found in active session cache.",
        )
    return plan


@router.post("/plans/pushback", response_model=PushbackResponse, tags=["plans"])
def handle_plan_pushback(req: PushbackRequest) -> PushbackResponse:
    """Process a manager pushback turn with grounded tools and live plan diffs."""
    orchestrator = get_orchestrator()
    return orchestrator.handle_pushback(req)


@router.get("/creators", tags=["catalog"])
def list_creators(
    niche: str | None = None,
    audit_status: str | None = None,
    search: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Browse anonymized creators with pre-T0 stats, simulated rates, and audit flags."""
    engine = get_scoring_engine()
    safe_limit = max(1, min(limit, 250))
    search_lower = search.strip().lower() if search else None

    items: list[dict[str, Any]] = []
    for rec in engine.catalog_records:
        if niche and rec.niche != niche:
            continue

        audit_prof = engine.auditor_agent.profiles_by_id.get(rec.creator_id, {})
        rec_audit_status = str(audit_prof.get("audit_status", "Verified Consistent"))
        if audit_status and rec_audit_status != audit_status:
            continue

        if search_lower and (
            search_lower not in rec.display_handle.lower()
            and search_lower not in rec.creator_id.lower()
            and search_lower not in rec.niche.lower()
        ):
            continue

        snap = engine.intel_agent.get_snapshot(rec.creator_id)
        primary_topic = str(snap["primary_topic_id"]) if snap else ""
        fc = engine.trend_agent.forecasts_by_id.get(primary_topic, {})

        items.append(
            {
                "creator_id": rec.creator_id,
                "display_handle": rec.display_handle,
                "niche": rec.niche,
                "creator_tier": rec.creator_tier,
                "dominant_format": rec.dominant_format,
                "pre_t0_post_count": rec.pre_t0_post_count,
                "pre_t0_median_views": round(rec.pre_t0_median_views, 1),
                "price_per_post_inr": rec.price_per_post_inr,
                "is_price_simulated": True,
                "primary_topic_label": str(fc.get("topic_label", "General")),
                "trend_status": str(fc.get("status", "Stable")),
                "audit_status": rec_audit_status,
                "trust_score": round(float(audit_prof.get("trust_score", 80.0)), 1),
                "brand_safety_status": str(audit_prof.get("brand_safety_status", "Brand Safe")),
            }
        )

    items.sort(key=lambda x: float(x["pre_t0_median_views"]), reverse=True)
    return {
        "total_matched": len(items),
        "returned": min(len(items), safe_limit),
        "valid_niches": list(VALID_NICHES),
        "pricing_disclosure": PRICING_DISCLOSURE_TEXT,
        "creators": items[:safe_limit],
    }


@router.get("/creators/{creator_query}", response_model=CreatorSpotlight, tags=["catalog"])
def inspect_creator(
    creator_query: str,
    plan_id: str | None = None,
    goal_prompt: str = "",
) -> CreatorSpotlight:
    """Return a 3-agent spotlight card for one creator by ID or display handle."""
    orchestrator = get_orchestrator()
    active_plan = orchestrator.get_plan_by_id(plan_id) if plan_id else None
    constraints = active_plan.constraints_used if active_plan else CampaignConstraints()
    effective_goal = (
        goal_prompt
        or (active_plan.goal_prompt if active_plan else "")
        or "General creator campaign evaluation"
    )

    spotlight = orchestrator.build_creator_spotlight(
        creator_query=creator_query,
        goal_prompt=effective_goal,
        constraints=constraints,
        active_plan=active_plan,
    )
    if spotlight is None:
        raise HTTPException(
            status_code=404,
            detail=f"Creator '{creator_query}' was not found in the anonymized catalog.",
        )
    return spotlight


@router.get("/trends", tags=["trends"])
def list_trend_forecasts(niche: str | None = None) -> dict[str, Any]:
    """Return Trend Scout 4-week Holt-Winters topic forecasts as of T0."""
    engine = get_scoring_engine()
    if niche and niche not in VALID_NICHES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid niche '{niche}'. Valid niches: {list(VALID_NICHES)}",
        )
    topics = engine.trend_agent.list_topics(niche=niche)
    return {
        "as_of_cutoff_t0": engine.trend_agent.as_of_cutoff_t0,
        "count": len(topics),
        "topics": topics,
    }


@router.get("/validation/summary", response_model=ValidationMetricsResponse, tags=["validation"])
def get_validation_summary() -> ValidationMetricsResponse:
    """Serve the consolidated Phase 3 4-check validation report JSON."""
    settings = get_settings()
    report_path = settings.reports_dir / "validation_report.json"
    if not report_path.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                "Validation report not found. "
                "Run `python3 -m ml.evaluation.evaluate_all` first."
            ),
        )
    with report_path.open("r", encoding="utf-8") as fh:
        report_data: dict[str, Any] = json.load(fh)

    return ValidationMetricsResponse(
        as_of_cutoff_t0=str(report_data.get("as_of_cutoff_t0", settings.cutoff_date_t0)),
        all_checks_passed=bool(report_data.get("all_checks_passed", False)),
        report=report_data,
    )
