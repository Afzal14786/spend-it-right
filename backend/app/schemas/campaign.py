"""
Module Purpose:
    Defines strict Pydantic v2 request and response schemas for campaign
    planning, agent evidence, explicit conflict resolution, runner-ups,
    live before/after diffs, and stakeholder approval briefs.

Layer:
    Backend Schemas — Campaign Planning Contracts (Phase 4.1)

Inputs & Outputs:
    Inputs: HTTP JSON payloads and structured runtime dicts from agents/solver.
    Outputs: Validated, OpenAPI-documented JSON schemas consumed by Next.js UI.

Key Design Decisions / Guardrails:
    1. Honest Pricing Labeling: Every price-bearing object explicitly carries
       `is_price_simulated: bool = True` so UI cards never hide simulated rates.
    2. Unified Decision Surface: Each CreatorAllocationCard combines all three
       agents' signals plus explicit AgentConflictDetail items in one payload.
    3. Grounded Diffs: PlanDiffSummary encodes exact numerical deltas when the
       manager pushes back or changes budget/risk constraints.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ContentFormatPref = Literal["any", "short", "long_form"]
RiskProfile = Literal["conservative", "balanced", "growth"]
ConflictSeverity = Literal["info", "warning", "critical"]

VALID_NICHES: tuple[str, ...] = (
    "skincare_beauty",
    "tech_gadgets",
    "fitness_nutrition",
    "personal_finance",
    "food_lifestyle",
    "college_productivity",
)

PRICING_DISCLOSURE_TEXT: str = (
    "All INR creator sponsorship rates are deterministically simulated from "
    "strictly pre-cutoff (2026-11-24) median views, niche CPM benchmarks, and format."
)


class CampaignConstraints(BaseModel):
    """Structured constraints parsed from a manager's goal or pushback turn."""

    budget_inr: int = Field(
        default=1_000_000,
        ge=25_000,
        le=50_000_000,
        description="Total campaign budget in Indian Rupees (INR).",
    )
    target_niches: list[str] = Field(
        default_factory=list,
        description="Target creator verticals; empty allows cross-niche matching.",
    )
    preferred_format: ContentFormatPref = Field(
        default="any",
        description="Desired content format ('any', 'short', or 'long_form').",
    )
    risk_profile: RiskProfile = Field(
        default="balanced",
        description="Controls downside penalty lambda in the MILP objective.",
    )
    max_creator_budget_share: float = Field(
        default=0.35,
        ge=0.10,
        le=0.60,
        description="Maximum share of total budget allocated to any single creator.",
    )
    min_creators: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Soft target minimum portfolio diversification count.",
    )
    max_creators: int = Field(
        default=12,
        ge=1,
        le=25,
        description="Maximum number of creators in the final plan.",
    )
    exclude_creator_ids: list[str] = Field(
        default_factory=list,
        description="Creator IDs explicitly excluded by the brand manager.",
    )
    lock_creator_ids: list[str] = Field(
        default_factory=list,
        description="Creator IDs the brand manager requested to keep if affordable.",
    )
    avoid_flagged_creators: bool = Field(
        default=False,
        description="If True, excludes 'Needs Check' and 'Verify Closely' creators.",
    )
    avoid_keywords: list[str] = Field(
        default_factory=list,
        description="Content themes or tone keywords the brand wants to avoid.",
    )
    audience_notes: str = Field(
        default="",
        description="Free-text target audience / brand tone description.",
    )


class PlanGenerateRequest(BaseModel):
    """Zero-form campaign planning entry point from plain-language goal."""

    goal_prompt: str = Field(
        ...,
        min_length=5,
        max_length=1500,
        description="Plain-language campaign goal, target audience, and budget.",
    )
    budget_inr: int | None = Field(
        default=None,
        ge=25_000,
        le=50_000_000,
        description="Optional explicit budget override (parsed from goal if omitted).",
    )
    constraints: CampaignConstraints | None = Field(
        default=None,
        description="Optional pre-parsed constraint overrides.",
    )


class TrendSignalView(BaseModel):
    """Trend Scout evidence surfaced for a creator's primary topic."""

    topic_id: str
    topic_label: str
    status: str  # 'Rising' | 'Peaking' | 'Stable' | 'Declining'
    forecast_growth_pct: float
    trend_multiplier: float
    rationale: str


class IntelPredictionView(BaseModel):
    """Influencer Intel calibrated quantile forecast for one creator."""

    baseline_median_views: float
    pred_views_low: float
    pred_views_med: float
    pred_views_high: float
    expected_lift_vs_usual_pct: float
    interval_width_ratio: float
    topic_sample_count: int
    format_sample_count: int
    confidence_label: str  # 'High' | 'Moderate' | 'Wide Range'
    uncertainty_note: str


class AuditorSignalView(BaseModel):
    """Campaign Auditor verification status and brand-fit score."""

    audit_status: str  # 'Verified Consistent' | 'Needs Check' | 'Verify Closely'
    trust_score: float
    audit_haircut: float
    brand_fit_score: float  # 0-100 semantic + tone match to campaign goal
    brand_safety_status: str
    style_tags: list[str]
    verification_notes: list[str]


class AgentConflictDetail(BaseModel):
    """Explicit record of an inter-agent disagreement and how it was resolved."""

    conflict_type: str
    severity: ConflictSeverity
    agents_involved: list[str]
    summary: str
    resolution_policy: str
    impact_note: str


class CreatorAllocationCard(BaseModel):
    """Unified per-creator card rendered on the primary decision workspace."""

    creator_id: str
    display_handle: str
    niche: str
    creator_tier: str
    dominant_format: str
    posts_booked: int = Field(ge=1, le=3)
    price_per_post_inr: int
    total_spend_inr: int
    budget_share_pct: float
    is_price_simulated: bool = True

    expected_views_low: float
    expected_views_med: float
    expected_views_high: float
    effective_cpv_1k_inr: float

    role_label: str
    why_selected: str
    composite_utility_score: float

    trend_signal: TrendSignalView
    intel_signal: IntelPredictionView
    auditor_signal: AuditorSignalView
    conflicts: list[AgentConflictDetail] = Field(default_factory=list)


class RunnerUpCreator(BaseModel):
    """Strong near-miss creator surfaced for trade-off inspection and swaps."""

    creator_id: str
    display_handle: str
    niche: str
    creator_tier: str
    dominant_format: str
    price_per_post_inr: int
    is_price_simulated: bool = True

    expected_views_low: float
    expected_views_med: float
    expected_views_high: float
    effective_cpv_1k_inr: float

    trend_status: str
    audit_status: str
    brand_fit_score: float
    exclusion_reason: str
    trade_off_note: str


class PlanDiffChange(BaseModel):
    """Single creator-level delta between a previous and recalculated plan."""

    creator_id: str
    display_handle: str
    change_type: Literal["added", "removed", "posts_increased", "posts_decreased"]
    previous_posts: int
    new_posts: int
    spend_delta_inr: int


class PlanDiffSummary(BaseModel):
    """Before-vs-after numerical diff shown immediately after manager pushback."""

    previous_budget_inr: int
    new_budget_inr: int
    spend_delta_inr: int
    expected_views_low_delta: float
    expected_views_med_delta: float
    expected_views_high_delta: float
    blended_cpv_delta_inr: float
    changes: list[PlanDiffChange]
    summary_line: str


class PlanSummaryMetrics(BaseModel):
    """Top-level portfolio KPIs for the spending plan."""

    budget_inr: int
    total_spend_inr: int
    unspent_budget_inr: int
    budget_utilization_pct: float
    num_creators: int
    total_posts: int
    total_views_low: float
    total_views_med: float
    total_views_high: float
    blended_cpv_1k_inr: float
    flagged_creators_count: int
    conflicts_resolved_count: int
    is_pricing_simulated: bool = True
    pricing_disclosure: str = PRICING_DISCLOSURE_TEXT


class CampaignPlanResponse(BaseModel):
    """Complete decision-ready campaign spending plan returned by the API."""

    plan_id: str
    generated_at_utc: str
    as_of_cutoff_t0: str
    goal_prompt: str
    interpreted_brief: str
    constraints_used: CampaignConstraints
    summary: PlanSummaryMetrics
    allocations: list[CreatorAllocationCard]
    runner_ups: list[RunnerUpCreator]
    portfolio_risks: list[str]
    conflicts_overview: list[str]
    diff_from_previous: PlanDiffSummary | None = None
    approval_brief_markdown: str
