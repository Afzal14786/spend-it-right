"""
Module Purpose:
    Coordinates all three specialist agents (Trend Scout, Influencer Intel,
    Campaign Auditor) on the anonymized creator catalog, detects explicit
    inter-agent disagreements, and applies deterministic resolution policies
    before passing scored candidates to the HiGHS MILP budget optimizer.

Layer:
    Backend Runtime Agents — Multi-Agent Conflict Resolver (Phase 4.2)

Inputs & Outputs:
    Inputs:
        - artifacts/catalog.db (anonymized creator table)
        - All 3 trained agent bundles via TrendScoutAgent, InfluencerIntelAgent,
          and CampaignAuditorAgent
        - Campaign goal prompt and CampaignConstraints
    Outputs:
        - List of ScoredCreatorCandidate objects carrying unified agent views,
          explicit AgentConflictDetail items, resolved spend/post caps, and
          combined utility multipliers.

Key Design Decisions / Guardrails:
    1. Explicit Inter-Agent Conflict Resolution: Disagreements (e.g., Rising
       trend vs. Needs Check audit, strong reach vs. Peaking trend, strong
       upside vs. Wide uncertainty) are never hidden or averaged silently —
       each triggers a documented policy cap or haircut surfaced to the UI.
    2. Single-Load Caching: Agents and catalog metadata load once via
       get_scoring_engine() so every API planning or pushback call completes
       in milliseconds.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.app.agents.campaign_auditor import CampaignAuditorAgent
from backend.app.agents.influencer_intel import InfluencerIntelAgent
from backend.app.agents.trend_scout import TrendScoutAgent
from backend.app.core.config import BackendSettings, get_settings
from backend.app.core.logging import get_logger
from backend.app.schemas.campaign import (
    AgentConflictDetail,
    AuditorSignalView,
    CampaignConstraints,
    IntelPredictionView,
    TrendSignalView,
)

logger = get_logger(__name__)

# Deterministic conflict-resolution policy bounds (zero magic numbers)
NEEDS_CHECK_MAX_POSTS: int = 1
NEEDS_CHECK_MAX_SHARE: float = 0.15
VERIFY_CLOSELY_MAX_SHARE: float = 0.10
PEAKING_TREND_MAX_POSTS: int = 2
LOW_BRAND_FIT_THRESHOLD: float = 48.0
LOW_BRAND_FIT_HAIRCUT: float = 0.78
TONE_REVIEW_HAIRCUT: float = 0.72
STRONG_LIFT_THRESHOLD_PCT: float = 10.0

TUTORIAL_GOAL_PATTERN = re.compile(
    r"\b(?:tutorial|how[\s-]?to|review|routine|guide|explain|educat|demo|walkthrough)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CreatorCatalogRecord:
    """Immutable metadata loaded from the anonymized creators table."""

    creator_id: str
    display_handle: str
    niche: str
    creator_tier: str
    dominant_format: str
    pre_t0_post_count: int
    pre_t0_median_views: float
    price_per_post_inr: int
    implied_cpm_inr: float


@dataclass(frozen=True)
class ScoredCreatorCandidate:
    """Unified 3-agent evaluation + conflict-resolved bounds for one creator."""

    creator: CreatorCatalogRecord
    trend_signal: TrendSignalView
    intel_signal: IntelPredictionView
    auditor_signal: AuditorSignalView
    conflicts: list[AgentConflictDetail]
    avoid_keyword_hit: bool
    max_posts_allowed: int
    max_budget_share_allowed: float
    brand_fit_multiplier: float
    resolved_multiplier: float


def resolve_agent_conflicts(
    trend: TrendSignalView,
    intel: IntelPredictionView,
    auditor: AuditorSignalView,
    default_max_share: float,
) -> tuple[list[AgentConflictDetail], int, float, float]:
    """Detect inter-agent disagreements and compute deterministic policy caps.

    Returns:
        Tuple of (conflicts, max_posts_allowed, max_budget_share, brand_fit_mult).
    """
    conflicts: list[AgentConflictDetail] = []
    max_posts = 3
    max_share = default_max_share
    brand_fit_mult = 0.75 + 0.35 * (auditor.brand_fit_score / 100.0)

    is_flagged = auditor.audit_status != "Verified Consistent"
    has_upside = (
        trend.status == "Rising"
        or intel.expected_lift_vs_usual_pct >= STRONG_LIFT_THRESHOLD_PCT
    )

    # Conflict 1: Growth/Reach Opportunity vs. Engagement Audit Flag
    if is_flagged:
        severity = "critical" if auditor.audit_status == "Verify Closely" else "warning"
        share_cap = (
            VERIFY_CLOSELY_MAX_SHARE
            if auditor.audit_status == "Verify Closely"
            else NEEDS_CHECK_MAX_SHARE
        )
        max_posts = min(max_posts, NEEDS_CHECK_MAX_POSTS)
        max_share = min(max_share, share_cap)

        agents = ["Campaign Auditor"]
        if trend.status == "Rising":
            agents.append("Trend Scout")
        if intel.expected_lift_vs_usual_pct >= 0.0:
            agents.append("Influencer Intel")
        if len(agents) == 1:
            agents.append("Influencer Intel")

        summary = (
            f"Opportunity signals exist ({trend.status} topic, "
            f"{intel.expected_lift_vs_usual_pct:+.1f}% predicted lift), but Campaign Auditor "
            f"marked engagement patterns as '{auditor.audit_status}'."
            if has_upside
            else f"Campaign Auditor marked engagement patterns as '{auditor.audit_status}' "
            "(statistically unusual vs. niche peers)."
        )
        conflicts.append(
            AgentConflictDetail(
                conflict_type="opportunity_vs_audit_check",
                severity=severity,
                agents_involved=agents,
                summary=summary,
                resolution_policy=(
                    f"Capped at 1 test post, max {int(share_cap * 100)}% budget share, "
                    f"and applied {auditor.audit_haircut:.2f}x risk haircut."
                ),
                impact_note=auditor.verification_notes[0],
            )
        )

    # Conflict 2: Strong Creator Reach vs. Peaking / Declining Topic Wave
    if trend.status in ("Peaking", "Declining") and intel.expected_lift_vs_usual_pct >= -5.0:
        max_posts = min(max_posts, PEAKING_TREND_MAX_POSTS)
        conflicts.append(
            AgentConflictDetail(
                conflict_type="reach_vs_cooling_trend",
                severity="warning",
                agents_involved=["Influencer Intel", "Trend Scout"],
                summary=(
                    f"Influencer Intel projects steady/strong reach "
                    f"({intel.pred_views_med:,.0f} median views), but Trend Scout warns "
                    f"'{trend.topic_label}' is {trend.status} ({trend.forecast_growth_pct:+.1f}%)."
                ),
                resolution_policy=(
                    f"Applied {trend.trend_multiplier:.2f}x trend adjustment and capped "
                    f"at {PEAKING_TREND_MAX_POSTS} posts to avoid late-cycle saturation."
                ),
                impact_note=trend.rationale,
            )
        )

    # Conflict 3: High Median Upside vs. Wide Calibrated Uncertainty Interval
    if (
        intel.confidence_label == "Wide Range"
        and intel.expected_lift_vs_usual_pct >= STRONG_LIFT_THRESHOLD_PCT
    ):
        conflicts.append(
            AgentConflictDetail(
                conflict_type="upside_vs_uncertainty",
                severity="info",
                agents_involved=["Influencer Intel (Median)", "Influencer Intel (80% CQR)"],
                summary=(
                    f"High median upside ({intel.expected_lift_vs_usual_pct:+.1f}% vs. usual), "
                    f"but calibrated 80% interval spans {intel.interval_width_ratio:.1f}x."
                ),
                resolution_policy=(
                    "MILP optimizer penalizes downside spread (median - low) according "
                    "to the active campaign risk profile."
                ),
                impact_note=intel.uncertainty_note,
            )
        )

    # Conflict 4: Reach Potential vs. Low Brand Fit or Tone Caution
    if (
        auditor.brand_safety_status != "Brand Safe"
        or auditor.brand_fit_score < LOW_BRAND_FIT_THRESHOLD
    ):
        if auditor.brand_safety_status != "Brand Safe":
            brand_fit_mult *= TONE_REVIEW_HAIRCUT
            reason = "Brand safety tone review recommended on pre-T0 content."
            severity = "warning"
        else:
            brand_fit_mult *= LOW_BRAND_FIT_HAIRCUT
            reason = f"Low semantic/tone match to brief ({auditor.brand_fit_score:.0f}/100)."
            severity = "info"

        max_posts = min(max_posts, 1)
        conflicts.append(
            AgentConflictDetail(
                conflict_type="reach_vs_brand_fit",
                severity=severity,
                agents_involved=["Influencer Intel", "Campaign Auditor"],
                summary=f"Creator has viable reach, but Campaign Auditor flagged fit: {reason}",
                resolution_policy=(
                    "Discounted utility score for brand-fit gap and capped at 1 post."
                ),
                impact_note="Verify brand tone alignment manually before contracting.",
            )
        )

    return conflicts, max_posts, max_share, round(brand_fit_mult, 4)


class MultiAgentScoringEngine:
    """Loads anonymized catalog + all 3 agents and scores candidates end-to-end."""

    def __init__(self, settings: BackendSettings) -> None:
        self.settings = settings
        self.catalog_records = self._load_catalog(settings.catalog_db_path)
        self.records_by_id = {rec.creator_id: rec for rec in self.catalog_records}
        self.handle_to_id = {
            rec.display_handle.lower(): rec.creator_id for rec in self.catalog_records
        }

        self.trend_agent = TrendScoutAgent(settings.models_dir / "trend_scout_bundle.joblib")
        self.intel_agent = InfluencerIntelAgent(
            settings.models_dir / "influencer_intel_bundle.joblib"
        )
        self.auditor_agent = CampaignAuditorAgent(
            settings.models_dir / "campaign_auditor_bundle.joblib"
        )
        logger.info(
            "MultiAgentScoringEngine ready (%d anonymized creators loaded)",
            len(self.catalog_records),
        )

    @staticmethod
    def _load_catalog(db_path: Path) -> list[CreatorCatalogRecord]:
        if not db_path.exists():
            raise FileNotFoundError(
                f"Anonymized catalog missing at {db_path}. "
                "Run `python3 -m ml.data.anonymize` first."
            )
        conn = sqlite3.connect(db_path)
        try:
            rows = conn.execute(
                """
                SELECT creator_id, display_handle, niche, creator_tier,
                       dominant_format, pre_t0_post_count, pre_t0_median_views,
                       price_per_post_inr, implied_cpm_inr
                FROM creators
                ORDER BY creator_id ASC
                """
            ).fetchall()
        finally:
            conn.close()

        return [
            CreatorCatalogRecord(
                creator_id=str(r[0]),
                display_handle=str(r[1]),
                niche=str(r[2]),
                creator_tier=str(r[3]),
                dominant_format=str(r[4]),
                pre_t0_post_count=int(r[5]),
                pre_t0_median_views=float(r[6]),
                price_per_post_inr=int(r[7]),
                implied_cpm_inr=float(r[8]),
            )
            for r in rows
        ]

    def resolve_creator_identifier(self, query: str) -> str | None:
        """Resolve a creator ID ('CR_012') or display handle ('GlowLab_05')."""
        cleaned = query.strip().lstrip("@")
        upper = cleaned.upper()
        if upper in self.records_by_id:
            return upper
        lower = cleaned.lower()
        if lower in self.handle_to_id:
            return self.handle_to_id[lower]
        for handle_lower, cid in self.handle_to_id.items():
            if lower in handle_lower:
                return cid
        return None

    def score_candidates(
        self,
        goal_prompt: str,
        constraints: CampaignConstraints,
        include_all_niches: bool = False,
    ) -> list[ScoredCreatorCandidate]:
        """Run all 3 specialist agents and conflict resolution across creators."""
        target_niches = (
            []
            if include_all_niches
            else [n for n in constraints.target_niches if n in self.trend_agent.niche_models]
        )
        preferred_topics = self.trend_agent.match_goal_to_niche_topics(
            goal_text=f"{goal_prompt} {constraints.audience_notes}",
            target_niches=target_niches or None,
        )

        # Select candidate pool (always keep locked creators even if outside niche)
        locked_set = set(constraints.lock_creator_ids)
        pool = [
            rec
            for rec in self.catalog_records
            if (not target_niches or rec.niche in target_niches or rec.creator_id in locked_set)
            and self.intel_agent.get_snapshot(rec.creator_id) is not None
        ]

        # 1. Agent 1: Trend Scout
        trend_signals: dict[str, TrendSignalView] = {}
        intel_pairs: list[tuple[str, str]] = []
        for rec in pool:
            snap = self.intel_agent.get_snapshot(rec.creator_id)
            assert snap is not None
            t_sig = self.trend_agent.score_creator(
                niche=rec.niche,
                primary_topic_id=str(snap["primary_topic_id"]),
                preferred_topic_by_niche=preferred_topics,
                creator_topic_stats=snap.get("topic_stats"),
            )
            trend_signals[rec.creator_id] = t_sig
            intel_pairs.append((rec.creator_id, t_sig.topic_id))

        # 2. Agent 2: Influencer Intel (single batched LightGBM pass)
        is_tutorial_goal = bool(
            TUTORIAL_GOAL_PATTERN.search(f"{goal_prompt} {constraints.audience_notes}")
        )
        intel_signals = self.intel_agent.score_creators_batch(
            creator_topic_pairs=intel_pairs,
            preferred_format=constraints.preferred_format,
            is_tutorial_goal=is_tutorial_goal,
        )

        # 3. Agent 3: Campaign Auditor
        auditor_outputs = self.auditor_agent.score_all_creators(
            goal_prompt=goal_prompt,
            audience_notes=constraints.audience_notes,
            target_niches=target_niches,
            avoid_keywords=constraints.avoid_keywords,
        )

        # 4. Deterministic Conflict Resolution
        scored: list[ScoredCreatorCandidate] = []
        for rec in pool:
            cid = rec.creator_id
            if cid not in intel_signals or cid not in auditor_outputs:
                continue

            t_sig = trend_signals[cid]
            i_sig = intel_signals[cid]
            a_sig, avoid_hit = auditor_outputs[cid]

            conflicts, max_posts, max_share, bf_mult = resolve_agent_conflicts(
                trend=t_sig,
                intel=i_sig,
                auditor=a_sig,
                default_max_share=constraints.max_creator_budget_share,
            )
            resolved_mult = round(t_sig.trend_multiplier * a_sig.audit_haircut * bf_mult, 4)

            scored.append(
                ScoredCreatorCandidate(
                    creator=rec,
                    trend_signal=t_sig,
                    intel_signal=i_sig,
                    auditor_signal=a_sig,
                    conflicts=conflicts,
                    avoid_keyword_hit=avoid_hit,
                    max_posts_allowed=max_posts,
                    max_budget_share_allowed=max_share,
                    brand_fit_multiplier=bf_mult,
                    resolved_multiplier=resolved_mult,
                )
            )

        return scored

    def get_readiness_info(self) -> dict[str, Any]:
        """Return artifact readiness summary for /health endpoint."""
        return {
            "catalog_loaded": len(self.catalog_records) > 0,
            "num_creators": len(self.catalog_records),
            "models_loaded": {
                "trend_scout": len(self.trend_agent.forecasts_by_id) > 0,
                "influencer_intel": len(self.intel_agent.models) == 3,
                "campaign_auditor": len(self.auditor_agent.profiles_by_id) > 0,
            },
        }


@lru_cache(maxsize=1)
def get_scoring_engine() -> MultiAgentScoringEngine:
    """Return cached singleton MultiAgentScoringEngine."""
    return MultiAgentScoringEngine(get_settings())
