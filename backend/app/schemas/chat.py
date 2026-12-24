"""
Module Purpose:
    Defines Pydantic v2 contracts for grounded Co-Pilot pushback conversations,
    individual creator deep-dives, and system validation/health endpoints.

Layer:
    Backend Schemas — Co-Pilot & Inspection Contracts (Phase 4.1)

Inputs & Outputs:
    Inputs: Conversational pushback requests referencing an active plan.
    Outputs: Grounded textual responses paired with live recalculated plans
             and explicit before/after diffs.

Key Design Decisions / Guardrails:
    1. Explicit Grounding Contract: Every PushbackResponse records the exact
       structured action taken and attaches a grounding note confirming all
       figures come from trained models, anonymized catalog data, or user input.
    2. Stateless-Friendly Recovery: Accepts either a cached plan_id or the
       client's current constraints/plan so free-tier container restarts never
       break an active manager session.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.app.schemas.campaign import (
    AgentConflictDetail,
    AuditorSignalView,
    CampaignConstraints,
    CampaignPlanResponse,
    IntelPredictionView,
    TrendSignalView,
)

PushbackActionType = Literal[
    "reoptimize",
    "explain_creator",
    "compare_creator",
    "explain_plan",
    "clarify",
]


class ChatTurn(BaseModel):
    """Single historical turn in the Co-Pilot conversation."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class PushbackRequest(BaseModel):
    """Brand manager follow-up question or constraint-change request."""

    plan_id: str | None = Field(
        default=None,
        description="ID of the currently active plan (if cached server-side).",
    )
    message: str = Field(
        ...,
        min_length=2,
        max_length=1500,
        description="Manager question or pushback (e.g., 'Cut budget to ₹6,00,000').",
    )
    current_goal_prompt: str = Field(
        default="",
        description="Original campaign goal text for stateless fallback.",
    )
    current_constraints: CampaignConstraints | None = Field(
        default=None,
        description="Active constraints from the frontend workspace.",
    )
    previous_plan: CampaignPlanResponse | None = Field(
        default=None,
        description="Optional client copy of current plan for diff calculation.",
    )
    history: list[ChatTurn] = Field(
        default_factory=list,
        max_length=12,
        description="Recent conversation turns for multi-turn grounding.",
    )


class PushbackActionSummary(BaseModel):
    """Transparent summary of what the Co-Pilot tool layer executed."""

    action_type: PushbackActionType
    applied_changes: list[str] = Field(default_factory=list)
    target_creator_handles: list[str] = Field(default_factory=list)
    used_llm: bool = True


class CreatorSpotlight(BaseModel):
    """Detailed comparison card returned when a manager asks 'Why not Creator X?'."""

    creator_id: str
    display_handle: str
    niche: str
    creator_tier: str
    dominant_format: str
    price_per_post_inr: int
    is_price_simulated: bool = True
    is_in_current_plan: bool
    posts_in_current_plan: int
    trend_signal: TrendSignalView
    intel_signal: IntelPredictionView
    auditor_signal: AuditorSignalView
    conflicts: list[AgentConflictDetail]
    comparison_verdict: str


class PushbackResponse(BaseModel):
    """Grounded Co-Pilot answer plus optional recalculated plan and diff."""

    reply_markdown: str
    action: PushbackActionSummary
    updated_plan: CampaignPlanResponse | None = None
    creator_spotlight: CreatorSpotlight | None = None
    grounding_note: str = (
        "All reach ranges, trust checks, trend forecasts, and simulated INR costs "
        "come directly from trained ML artifacts and the HiGHS MILP solver."
    )


class HealthStatusResponse(BaseModel):
    """Health & artifact readiness probe for Render / local verification."""

    status: Literal["ok", "degraded"]
    app_name: str
    app_version: str
    as_of_cutoff_t0: str
    catalog_loaded: bool
    num_creators: int
    models_loaded: dict[str, bool]
    gemini_configured: bool


class ValidationMetricsResponse(BaseModel):
    """Exposes Phase 3 validation benchmarks to the UI transparency drawer."""

    as_of_cutoff_t0: str
    all_checks_passed: bool
    report: dict[str, Any]
