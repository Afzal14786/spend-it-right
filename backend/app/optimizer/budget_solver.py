"""
Module Purpose:
    Solves constrained creator budget allocation via HiGHS Mixed-Integer Linear
    Programming (scipy.optimize.milp), assembles unified CreatorAllocationCard
    payloads, ranks Runner-Up alternatives, computes before-vs-after plan diffs,
    and renders a grounded Markdown stakeholder approval brief.

Layer:
    Backend Optimizer — HiGHS MILP Budget Allocator (Phase 4.3)

Inputs & Outputs:
    Inputs:
        - goal_prompt, interpreted_brief, CampaignConstraints
        - List of ScoredCreatorCandidate from MultiAgentScoringEngine
        - Optional previous CampaignPlanResponse for live diff calculation
    Outputs:
        - Complete CampaignPlanResponse ready for FastAPI serialization.

Key Design Decisions / Guardrails:
    1. Pure HiGHS MILP (Zero External Solver Binaries): Uses SciPy's bundled
       HiGHS solver so optimization works identically on Linux, macOS, and
       free-tier Render containers in milliseconds.
    2. Explicit Policy Enforcement: Respects Conflict Resolver post/budget caps
       for flagged creators, diminishing multi-post returns, locked/excluded
       creators, and risk-profile downside penalties.
    3. Zero Hallucinated Math: Every KPI, runner-up trade-off, diff delta, and
       approval brief number is computed deterministically in Python.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from backend.app.agents.conflict_resolver import ScoredCreatorCandidate
from backend.app.core.config import BackendSettings, get_settings
from backend.app.core.logging import get_logger
from backend.app.schemas.campaign import (
    PRICING_DISCLOSURE_TEXT,
    CampaignConstraints,
    CampaignPlanResponse,
    CreatorAllocationCard,
    PlanDiffChange,
    PlanDiffSummary,
    PlanSummaryMetrics,
    RiskProfile,
    RunnerUpCreator,
)

logger = get_logger(__name__)

# Risk-aversion lambda applied to downside spread (pred_med - pred_low)
RISK_LAMBDA_BY_PROFILE: dict[RiskProfile, float] = {
    "conservative": 0.50,
    "balanced": 0.25,
    "growth": 0.05,
}

MAX_RUNNER_UPS: int = 5
WIDE_PORTFOLIO_UNCERTAINTY_SHARE: float = 0.40


def compute_risk_adjusted_single_utility(
    cand: ScoredCreatorCandidate,
    risk_lambda: float,
) -> float:
    """Compute risk-adjusted, conflict-resolved utility for 1 booked post."""
    downside = max(0.0, cand.intel_signal.pred_views_med - cand.intel_signal.pred_views_low)
    risk_adj_views = max(1.0, cand.intel_signal.pred_views_med - risk_lambda * downside)
    return float(cand.resolved_multiplier * risk_adj_views)


def _solve_milp_core(
    eligible: list[ScoredCreatorCandidate],
    constraints: CampaignConstraints,
    multi_post_mults: dict[int, float],
    risk_lambda: float,
    enforce_min_creators: int,
    enforce_locks: bool,
) -> dict[str, int]:
    """Run HiGHS binary MILP returning creator_id -> booked posts (1..3)."""
    budget = float(constraints.budget_inr)
    locked_set = set(constraints.lock_creator_ids) if enforce_locks else set()
    post_options = sorted(multi_post_mults.keys())

    var_meta: list[tuple[str, int]] = []
    utilities: list[float] = []
    costs: list[float] = []
    creator_var_indices: dict[str, list[int]] = {}

    for cand in eligible:
        cid = cand.creator.creator_id
        is_locked = cid in locked_set
        single_utility = compute_risk_adjusted_single_utility(cand, risk_lambda)

        # Allow locked creator at least 1 post if individually within total budget
        max_share_cap = budget * min(
            constraints.max_creator_budget_share,
            cand.max_budget_share_allowed,
        )
        allowed_posts = [k for k in post_options if k <= cand.max_posts_allowed]
        if not allowed_posts:
            allowed_posts = [1]

        for k in allowed_posts:
            cost_k = float(cand.creator.price_per_post_inr * k)
            if cost_k > budget:
                continue
            if cost_k > max_share_cap and not (is_locked and k == 1):
                continue

            reach_mult = float(multi_post_mults[k])
            var_idx = len(var_meta)
            var_meta.append((cid, k))
            utilities.append(single_utility * reach_mult)
            costs.append(cost_k)
            creator_var_indices.setdefault(cid, []).append(var_idx)

    n_vars = len(var_meta)
    if n_vars == 0:
        return {}

    rows: list[np.ndarray] = []
    lbs: list[float] = []
    ubs: list[float] = []

    # Constraint 1: Total spend <= budget
    rows.append(np.asarray(costs, dtype=float))
    lbs.append(-np.inf)
    ubs.append(budget)

    # Constraint 2: Total booked creators <= max_creators (and >= min_creators if feasible)
    total_creators_row = np.ones(n_vars, dtype=float)
    rows.append(total_creators_row)
    lbs.append(float(enforce_min_creators) if enforce_min_creators > 0 else 0.0)
    ubs.append(float(constraints.max_creators))

    # Constraint 3: At most 1 post-count slot per creator (exact 1 if locked & affordable)
    for cid, indices in creator_var_indices.items():
        slot_row = np.zeros(n_vars, dtype=float)
        slot_row[indices] = 1.0
        rows.append(slot_row)
        lbs.append(1.0 if cid in locked_set else 0.0)
        ubs.append(1.0)

    a_matrix = np.vstack(rows)
    result = milp(
        c=-np.asarray(utilities, dtype=float),
        integrality=np.ones(n_vars, dtype=int),
        bounds=Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars)),
        constraints=LinearConstraint(a_matrix, lb=np.asarray(lbs), ub=np.asarray(ubs)),
    )
    if not result.success or result.x is None:
        return {}

    selected: dict[str, int] = {}
    for idx, val in enumerate(result.x):
        if val > 0.5:
            cid, k = var_meta[idx]
            selected[cid] = k
    return selected


def _estimate_feasible_min_creators(
    eligible: list[ScoredCreatorCandidate],
    constraints: CampaignConstraints,
) -> int:
    """Compute the largest feasible minimum creator count within budget."""
    prices = sorted(c.creator.price_per_post_inr for c in eligible)
    running = 0
    count = 0
    for price in prices:
        if running + price <= constraints.budget_inr:
            running += price
            count += 1
        else:
            break
    return min(constraints.min_creators, constraints.max_creators, count)


def _assign_role_label(cand: ScoredCreatorCandidate, budget_share_pct: float) -> str:
    """Assign a plain-language portfolio role tag for UI cards."""
    if cand.auditor_signal.audit_status != "Verified Consistent":
        return "Capped Test Bet"
    if budget_share_pct >= 22.0 or cand.creator.creator_tier in ("Macro", "Mid-Tier"):
        if cand.intel_signal.confidence_label == "High":
            return "Anchor Reach"
        return "Scale Driver"
    if cand.trend_signal.status == "Rising" and cand.intel_signal.expected_lift_vs_usual_pct >= 5:
        return "Rising Efficiency Pick"
    if cand.auditor_signal.brand_fit_score >= 72.0:
        return "High Brand-Fit Specialist"
    return "Balanced Reach Builder"


def _build_why_selected(cand: ScoredCreatorCandidate, posts_booked: int) -> str:
    """Build a concise, strictly data-grounded explanation for why a creator made the plan."""
    intel = cand.intel_signal
    trend = cand.trend_signal
    aud = cand.auditor_signal

    parts: list[str] = [
        f"Projected {intel.pred_views_med:,.0f} median views/post "
        f"({intel.expected_lift_vs_usual_pct:+.1f}% vs. usual baseline)",
        f"{trend.status.lower()} '{trend.topic_label}' topic ({trend.forecast_growth_pct:+.1f}%)",
        f"{aud.brand_fit_score:.0f}/100 brand fit ({aud.audit_status})",
    ]
    base_sentence = "; ".join(parts) + "."
    if posts_booked > 1:
        return (
            f"Booked for {posts_booked} posts to capture strong cost-per-view efficiency: "
            f"{base_sentence}"
        )
    if cand.conflicts:
        return f"Capped at 1 post under conflict policy: {base_sentence}"
    return f"Selected for 1 post: {base_sentence}"


def _build_runner_ups(
    all_scored: list[ScoredCreatorCandidate],
    selected_ids: set[str],
    constraints: CampaignConstraints,
    risk_lambda: float,
    booked_median_cpv: float,
) -> list[RunnerUpCreator]:
    """Rank top 5 non-selected candidates with concrete exclusion reasons."""
    excluded_set = set(constraints.exclude_creator_ids)
    max_single_cap = constraints.budget_inr * constraints.max_creator_budget_share

    unselected = [c for c in all_scored if c.creator.creator_id not in selected_ids]
    ranked = sorted(
        unselected,
        key=lambda c: (
            compute_risk_adjusted_single_utility(c, risk_lambda)
            / max(float(c.creator.price_per_post_inr), 1.0)
        ),
        reverse=True,
    )

    runner_ups: list[RunnerUpCreator] = []
    for cand in ranked[:MAX_RUNNER_UPS]:
        cid = cand.creator.creator_id
        price = cand.creator.price_per_post_inr
        intel = cand.intel_signal
        cpv_1k = round((price / max(intel.pred_views_med, 1.0)) * 1000.0, 2)

        if cid in excluded_set:
            reason = "Excluded by brand manager constraint."
        elif constraints.avoid_flagged_creators and (
            cand.auditor_signal.audit_status != "Verified Consistent"
        ):
            reason = (
                f"Filtered out under avoid-flagged rule "
                f"({cand.auditor_signal.audit_status})."
            )
        elif cand.avoid_keyword_hit:
            reason = "Filtered out due to brand avoid-keyword conflict."
        elif price > constraints.budget_inr:
            reason = (
                f"Single-post simulated rate (₹{price:,}) exceeds total campaign budget."
            )
        elif price > max_single_cap:
            reason = (
                f"Simulated rate (₹{price:,}) exceeds the "
                f"{int(constraints.max_creator_budget_share * 100)}% single-creator cap."
            )
        elif cand.auditor_signal.audit_status != "Verified Consistent":
            reason = (
                f"Discounted ({cand.auditor_signal.audit_haircut:.2f}x haircut) due to "
                f"Campaign Auditor '{cand.auditor_signal.audit_status}' flag."
            )
        elif cand.trend_signal.status in ("Peaking", "Declining"):
            reason = (
                f"Outranked after {cand.trend_signal.trend_multiplier:.2f}x "
                f"{cand.trend_signal.status.lower()}-trend discount on "
                f"'{cand.trend_signal.topic_label}'."
            )
        else:
            reason = (
                f"Narrowly outranked on risk-adjusted reach per rupee "
                f"(₹{cpv_1k:,.0f}/1K vs. ₹{booked_median_cpv:,.0f}/1K plan blended CPV)."
            )

        trade_off = (
            f"Swap in for 1 post at ₹{price:,} (simulated) to add "
            f"{intel.pred_views_low:,.0f}–{intel.pred_views_high:,.0f} expected views "
            f"(median {intel.pred_views_med:,.0f})."
        )

        runner_ups.append(
            RunnerUpCreator(
                creator_id=cid,
                display_handle=cand.creator.display_handle,
                niche=cand.creator.niche,
                creator_tier=cand.creator.creator_tier,
                dominant_format=cand.creator.dominant_format,
                price_per_post_inr=price,
                is_price_simulated=True,
                expected_views_low=intel.pred_views_low,
                expected_views_med=intel.pred_views_med,
                expected_views_high=intel.pred_views_high,
                effective_cpv_1k_inr=cpv_1k,
                trend_status=cand.trend_signal.status,
                audit_status=cand.auditor_signal.audit_status,
                brand_fit_score=cand.auditor_signal.brand_fit_score,
                exclusion_reason=reason,
                trade_off_note=trade_off,
            )
        )

    return runner_ups


def compute_plan_diff(
    previous_plan: CampaignPlanResponse,
    new_summary: PlanSummaryMetrics,
    new_allocations: list[CreatorAllocationCard],
) -> PlanDiffSummary:
    """Compute exact numerical and creator-level deltas between two plans."""
    prev_map = {a.creator_id: a for a in previous_plan.allocations}
    new_map = {a.creator_id: a for a in new_allocations}
    all_ids = sorted(set(prev_map.keys()) | set(new_map.keys()))

    changes: list[PlanDiffChange] = []
    for cid in all_ids:
        prev_item = prev_map.get(cid)
        new_item = new_map.get(cid)

        if prev_item is None and new_item is not None:
            changes.append(
                PlanDiffChange(
                    creator_id=cid,
                    display_handle=new_item.display_handle,
                    change_type="added",
                    previous_posts=0,
                    new_posts=new_item.posts_booked,
                    spend_delta_inr=new_item.total_spend_inr,
                )
            )
        elif prev_item is not None and new_item is None:
            changes.append(
                PlanDiffChange(
                    creator_id=cid,
                    display_handle=prev_item.display_handle,
                    change_type="removed",
                    previous_posts=prev_item.posts_booked,
                    new_posts=0,
                    spend_delta_inr=-prev_item.total_spend_inr,
                )
            )
        elif prev_item is not None and new_item is not None:
            if new_item.posts_booked != prev_item.posts_booked:
                change_kind = (
                    "posts_increased"
                    if new_item.posts_booked > prev_item.posts_booked
                    else "posts_decreased"
                )
                changes.append(
                    PlanDiffChange(
                        creator_id=cid,
                        display_handle=new_item.display_handle,
                        change_type=change_kind,
                        previous_posts=prev_item.posts_booked,
                        new_posts=new_item.posts_booked,
                        spend_delta_inr=new_item.total_spend_inr - prev_item.total_spend_inr,
                    )
                )

    changes.sort(key=lambda ch: abs(ch.spend_delta_inr), reverse=True)

    spend_delta = new_summary.total_spend_inr - previous_plan.summary.total_spend_inr
    low_delta = round(new_summary.total_views_low - previous_plan.summary.total_views_low, 1)
    med_delta = round(new_summary.total_views_med - previous_plan.summary.total_views_med, 1)
    high_delta = round(new_summary.total_views_high - previous_plan.summary.total_views_high, 1)
    cpv_delta = round(
        new_summary.blended_cpv_1k_inr - previous_plan.summary.blended_cpv_1k_inr, 2
    )

    added_n = sum(1 for c in changes if c.change_type == "added")
    removed_n = sum(1 for c in changes if c.change_type == "removed")
    adjusted_n = len(changes) - added_n - removed_n

    summary_line = (
        f"Spend shifted by ₹{spend_delta:+,} | Median reach {med_delta:+,.0f} views | "
        f"Blended CPV {cpv_delta:+.1f}/1K | "
        f"{added_n} added, {removed_n} removed, {adjusted_n} adjusted."
    )

    return PlanDiffSummary(
        previous_budget_inr=previous_plan.summary.budget_inr,
        new_budget_inr=new_summary.budget_inr,
        spend_delta_inr=spend_delta,
        expected_views_low_delta=low_delta,
        expected_views_med_delta=med_delta,
        expected_views_high_delta=high_delta,
        blended_cpv_delta_inr=cpv_delta,
        changes=changes,
        summary_line=summary_line,
    )


def _collect_portfolio_risks_and_conflicts(
    allocations: list[CreatorAllocationCard],
    summary: PlanSummaryMetrics,
    unfulfilled_locks: list[str],
) -> tuple[list[str], list[str]]:
    """Distill concrete portfolio-level downside risks and resolved agent conflicts."""
    risks: list[str] = []
    conflicts_overview: list[str] = []

    if unfulfilled_locks:
        risks.append(
            f"Requested locked creator(s) {', '.join(unfulfilled_locks)} could not fit "
            f"within the ₹{summary.budget_inr:,} budget."
        )

    wide_spend = sum(
        a.total_spend_inr
        for a in allocations
        if a.intel_signal.confidence_label == "Wide Range"
    )
    wide_share = wide_spend / max(summary.total_spend_inr, 1)
    if wide_share >= WIDE_PORTFOLIO_UNCERTAINTY_SHARE:
        risks.append(
            f"{wide_share * 100:.0f}% of spend sits with wide-interval creators — "
            f"downside 10th-percentile reach is {summary.total_views_low:,.0f} views."
        )

    peaking_handles = [
        a.display_handle
        for a in allocations
        if a.trend_signal.status in ("Peaking", "Declining")
    ]
    if peaking_handles:
        risks.append(
            f"{len(peaking_handles)} creator(s) ({', '.join(peaking_handles[:3])}) "
            "operate in Peaking/Declining topics — book early to limit trend fatigue."
        )

    flagged_handles = [
        a.display_handle
        for a in allocations
        if a.auditor_signal.audit_status != "Verified Consistent"
    ]
    if flagged_handles:
        risks.append(
            f"{len(flagged_handles)} creator(s) ({', '.join(flagged_handles[:3])}) carry "
            "a Campaign Auditor verification note — capped at 1 test post pending check."
        )

    if summary.budget_utilization_pct < 80.0:
        risks.append(
            f"₹{summary.unspent_budget_inr:,} remains unallocated under current niche, "
            "safety, and single-creator share caps."
        )

    if not risks:
        risks.append(
            "Portfolio is well-diversified across verified creators; primary residual risk "
            "is organic YouTube algorithm variance captured by the 80% CQR reach band."
        )

    for alloc in allocations:
        for conf in alloc.conflicts:
            conflicts_overview.append(
                f"{alloc.display_handle}: {conf.summary} -> {conf.resolution_policy}"
            )

    return risks, conflicts_overview


def _render_approval_brief(
    goal_prompt: str,
    interpreted_brief: str,
    constraints: CampaignConstraints,
    summary: PlanSummaryMetrics,
    allocations: list[CreatorAllocationCard],
    risks: list[str],
    cutoff_t0: str,
) -> str:
    """Render an executive-ready Markdown campaign approval brief."""
    lines: list[str] = [
        "# Campaign Spending Brief — Spend It Right",
        "",
        f"**Campaign Goal:** {goal_prompt}",
        f"**Interpreted Scope:** {interpreted_brief}",
        f"**Forecast Anchor ($T_0$):** `{cutoff_t0}` | "
        f"**Risk Profile:** `{constraints.risk_profile}` | "
        f"**Preferred Format:** `{constraints.preferred_format}`",
        "",
        "## Portfolio KPIs (Simulated INR Rates)",
        f"- **Budget Allocated:** ₹{summary.total_spend_inr:,} / ₹{summary.budget_inr:,} "
        f"({summary.budget_utilization_pct:.1f}% utilized; "
        f"₹{summary.unspent_budget_inr:,} reserve)",
        f"- **Creator Roster:** {summary.num_creators} anonymized creators "
        f"({summary.total_posts} total posts)",
        f"- **Expected Reach (Calibrated 80% Band):** "
        f"{summary.total_views_low:,.0f} – **{summary.total_views_med:,.0f}** – "
        f"{summary.total_views_high:,.0f} views",
        f"- **Blended Effective CPV:** ₹{summary.blended_cpv_1k_inr:,.2f} per 1,000 views",
        "",
        "## Recommended Allocation",
        "| Creator | Niche | Posts | Simulated Spend (₹) | Expected Reach (80% Band) "
        "| Trend | Audit |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
    ]

    for a in allocations:
        reach_str = (
            f"{a.expected_views_low:,.0f} – {a.expected_views_med:,.0f} "
            f"– {a.expected_views_high:,.0f}"
        )
        lines.append(
            f"| {a.display_handle} | {a.niche} | {a.posts_booked} | "
            f"₹{a.total_spend_inr:,} | {reach_str} | "
            f"{a.trend_signal.status} | {a.auditor_signal.audit_status} |"
        )

    lines.extend(["", "## Key Risks & Pre-Sign Checks"])
    for risk in risks:
        lines.append(f"- {risk}")

    lines.extend(
        [
            "",
            "## Transparency Disclosure",
            f"- {PRICING_DISCLOSURE_TEXT}",
            "- Creator identifiers are anonymized; engagement audit notes are statistical "
            "checks for human review and not accusations of inauthentic behavior.",
        ]
    )
    return "\n".join(lines)


def build_optimized_campaign_plan(
    goal_prompt: str,
    interpreted_brief: str,
    constraints: CampaignConstraints,
    scored_candidates: list[ScoredCreatorCandidate],
    previous_plan: CampaignPlanResponse | None = None,
    settings: BackendSettings | None = None,
) -> CampaignPlanResponse:
    """Solve the MILP spending plan and assemble the full CampaignPlanResponse."""
    cfg = settings or get_settings()
    risk_lambda = RISK_LAMBDA_BY_PROFILE[constraints.risk_profile]
    multi_post_mults = cfg.multi_post_multiplier_map

    excluded_set = set(constraints.exclude_creator_ids)
    locked_set = set(constraints.lock_creator_ids)

    # Filter hard exclusions while preserving locked creators unless explicitly excluded
    eligible: list[ScoredCreatorCandidate] = []
    for cand in scored_candidates:
        cid = cand.creator.creator_id
        if cid in excluded_set:
            continue
        is_locked = cid in locked_set
        if not is_locked:
            if (
                constraints.avoid_flagged_creators
                and cand.auditor_signal.audit_status != "Verified Consistent"
            ):
                continue
            if cand.avoid_keyword_hit:
                continue
        eligible.append(cand)

    feasible_min = _estimate_feasible_min_creators(eligible, constraints)

    # Progressive fallback ensures a valid plan even under tight lock/min constraints
    selected = _solve_milp_core(
        eligible=eligible,
        constraints=constraints,
        multi_post_mults=multi_post_mults,
        risk_lambda=risk_lambda,
        enforce_min_creators=feasible_min,
        enforce_locks=True,
    )
    if not selected and feasible_min > 0:
        selected = _solve_milp_core(
            eligible=eligible,
            constraints=constraints,
            multi_post_mults=multi_post_mults,
            risk_lambda=risk_lambda,
            enforce_min_creators=0,
            enforce_locks=True,
        )
    if not selected and locked_set:
        selected = _solve_milp_core(
            eligible=eligible,
            constraints=constraints,
            multi_post_mults=multi_post_mults,
            risk_lambda=risk_lambda,
            enforce_min_creators=0,
            enforce_locks=False,
        )

    cand_by_id = {c.creator.creator_id: c for c in scored_candidates}
    unfulfilled_locks = [
        cand_by_id[cid].creator.display_handle
        for cid in constraints.lock_creator_ids
        if cid in cand_by_id and cid not in selected
    ]

    total_spend = sum(
        cand_by_id[cid].creator.price_per_post_inr * k for cid, k in selected.items()
    )

    allocations: list[CreatorAllocationCard] = []
    total_low = 0.0
    total_med = 0.0
    total_high = 0.0
    flagged_count = 0
    conflicts_count = 0

    ordered_slots = sorted(
        selected.items(),
        key=lambda item: cand_by_id[item[0]].creator.price_per_post_inr * item[1],
        reverse=True,
    )

    for cid, k in ordered_slots:
        cand = cand_by_id[cid]
        reach_mult = float(multi_post_mults.get(k, float(k)))
        spend_k = cand.creator.price_per_post_inr * k
        share_pct = round((spend_k / max(constraints.budget_inr, 1)) * 100.0, 1)

        exp_low = round(cand.intel_signal.pred_views_low * reach_mult, 1)
        exp_med = round(cand.intel_signal.pred_views_med * reach_mult, 1)
        exp_high = round(cand.intel_signal.pred_views_high * reach_mult, 1)
        cpv_1k = round((spend_k / max(exp_med, 1.0)) * 1000.0, 2)

        total_low += exp_low
        total_med += exp_med
        total_high += exp_high
        if cand.auditor_signal.audit_status != "Verified Consistent":
            flagged_count += 1
        conflicts_count += len(cand.conflicts)

        utility_score = round(
            compute_risk_adjusted_single_utility(cand, risk_lambda) * reach_mult, 1
        )
        role_label = _assign_role_label(cand, share_pct)
        why_selected = _build_why_selected(cand, k)

        allocations.append(
            CreatorAllocationCard(
                creator_id=cid,
                display_handle=cand.creator.display_handle,
                niche=cand.creator.niche,
                creator_tier=cand.creator.creator_tier,
                dominant_format=cand.creator.dominant_format,
                posts_booked=k,
                price_per_post_inr=cand.creator.price_per_post_inr,
                total_spend_inr=spend_k,
                budget_share_pct=share_pct,
                is_price_simulated=True,
                expected_views_low=exp_low,
                expected_views_med=exp_med,
                expected_views_high=exp_high,
                effective_cpv_1k_inr=cpv_1k,
                role_label=role_label,
                why_selected=why_selected,
                composite_utility_score=utility_score,
                trend_signal=cand.trend_signal,
                intel_signal=cand.intel_signal,
                auditor_signal=cand.auditor_signal,
                conflicts=cand.conflicts,
            )
        )

    unspent = max(0, constraints.budget_inr - total_spend)
    utilization_pct = round((total_spend / max(constraints.budget_inr, 1)) * 100.0, 1)
    blended_cpv = round((total_spend / max(total_med, 1.0)) * 1000.0, 2)

    summary = PlanSummaryMetrics(
        budget_inr=constraints.budget_inr,
        total_spend_inr=total_spend,
        unspent_budget_inr=unspent,
        budget_utilization_pct=utilization_pct,
        num_creators=len(allocations),
        total_posts=int(sum(a.posts_booked for a in allocations)),
        total_views_low=round(total_low, 1),
        total_views_med=round(total_med, 1),
        total_views_high=round(total_high, 1),
        blended_cpv_1k_inr=blended_cpv,
        flagged_creators_count=flagged_count,
        conflicts_resolved_count=conflicts_count,
        is_pricing_simulated=True,
        pricing_disclosure=PRICING_DISCLOSURE_TEXT,
    )

    runner_ups = _build_runner_ups(
        all_scored=scored_candidates,
        selected_ids=set(selected.keys()),
        constraints=constraints,
        risk_lambda=risk_lambda,
        booked_median_cpv=blended_cpv,
    )

    diff_summary = (
        compute_plan_diff(previous_plan, summary, allocations)
        if previous_plan is not None
        else None
    )

    risks, conflicts_overview = _collect_portfolio_risks_and_conflicts(
        allocations=allocations,
        summary=summary,
        unfulfilled_locks=unfulfilled_locks,
    )

    brief_md = _render_approval_brief(
        goal_prompt=goal_prompt,
        interpreted_brief=interpreted_brief,
        constraints=constraints,
        summary=summary,
        allocations=allocations,
        risks=risks,
        cutoff_t0=cfg.cutoff_date_t0,
    )

    plan_id = f"plan_{uuid.uuid4().hex[:10]}"
    logger.info(
        "Built %s: %d creators (%d posts), ₹%s/%s spent, %.0f median views",
        plan_id,
        summary.num_creators,
        summary.total_posts,
        f"{summary.total_spend_inr:,}",
        f"{summary.budget_inr:,}",
        summary.total_views_med,
    )

    return CampaignPlanResponse(
        plan_id=plan_id,
        generated_at_utc=datetime.now(UTC).isoformat(),
        as_of_cutoff_t0=cfg.cutoff_date_t0,
        goal_prompt=goal_prompt,
        interpreted_brief=interpreted_brief,
        constraints_used=constraints,
        summary=summary,
        allocations=allocations,
        runner_ups=runner_ups,
        portfolio_risks=risks,
        conflicts_overview=conflicts_overview,
        diff_from_previous=diff_summary,
        approval_brief_markdown=brief_md,
    )
