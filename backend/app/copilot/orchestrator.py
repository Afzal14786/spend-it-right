"""
Module Purpose:
    Orchestrates the end-to-end Co-Pilot decision loop:
      1. Goal-first campaign plan generation (zero forms)
      2. Grounded conversational pushback (re-optimization with live diffs,
         "Why not Creator X?" deep dives, and portfolio explanations)
      3. Individual creator inspection & bounded in-memory plan session store.

Layer:
    Backend Co-Pilot — Decision Orchestrator (Phase 4.4)

Inputs & Outputs:
    Inputs:
        - PlanGenerateRequest, PushbackRequest, or creator query strings
        - Singleton MultiAgentScoringEngine + GeminiCopilotClient
    Outputs:
        - CampaignPlanResponse, PushbackResponse, and CreatorSpotlight schemas.

Key Design Decisions / Guardrails:
    1. Plan-First Execution: Every campaign goal immediately runs all 3 ML
       agents + conflict resolution + HiGHS MILP optimization in one round trip.
    2. Stateless Resilience: Caches the latest 100 plans in memory by plan_id
       AND accepts client-supplied previous_plan/current_constraints so free-
       tier container restarts never drop a brand manager's session.
    3. Grounded Fallback Replies: Builds exact deterministic Markdown summaries
       before invoking Gemini prose drafting, guaranteeing factual accuracy.
"""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
from typing import Any

from backend.app.agents.conflict_resolver import (
    MultiAgentScoringEngine,
    ScoredCreatorCandidate,
    get_scoring_engine,
)
from backend.app.copilot.llm_client import GeminiCopilotClient, sanitize_niches
from backend.app.core.config import BackendSettings, get_settings
from backend.app.core.logging import get_logger
from backend.app.optimizer.budget_solver import (
    RISK_LAMBDA_BY_PROFILE,
    build_optimized_campaign_plan,
    compute_risk_adjusted_single_utility,
)
from backend.app.schemas.campaign import (
    CampaignConstraints,
    CampaignPlanResponse,
    PlanGenerateRequest,
)
from backend.app.schemas.chat import (
    CreatorSpotlight,
    PushbackActionSummary,
    PushbackRequest,
    PushbackResponse,
)

logger = get_logger(__name__)

MAX_CACHED_PLANS: int = 100


class PlanSessionStore:
    """Bounded FIFO/LRU in-memory cache of recently generated campaign plans."""

    def __init__(self, max_size: int = MAX_CACHED_PLANS) -> None:
        self._max_size = max_size
        self._plans: OrderedDict[str, CampaignPlanResponse] = OrderedDict()

    def save(self, plan: CampaignPlanResponse) -> None:
        """Store a plan and evict the oldest entry when exceeding capacity."""
        self._plans[plan.plan_id] = plan
        self._plans.move_to_end(plan.plan_id)
        while len(self._plans) > self._max_size:
            self._plans.popitem(last=False)

    def get(self, plan_id: str | None) -> CampaignPlanResponse | None:
        """Retrieve a cached plan by plan_id if present."""
        if not plan_id:
            return None
        plan = self._plans.get(plan_id)
        if plan is not None:
            self._plans.move_to_end(plan_id)
        return plan


class CampaignCopilotOrchestrator:
    """Coordinates LLM intent parsing, 3 ML agents, and HiGHS MILP planning."""

    def __init__(
        self,
        engine: MultiAgentScoringEngine,
        llm_client: GeminiCopilotClient,
        settings: BackendSettings,
    ) -> None:
        self.engine = engine
        self.llm = llm_client
        self.settings = settings
        self.store = PlanSessionStore()
        self.all_handles = [rec.display_handle for rec in engine.catalog_records]

    def generate_plan(
        self,
        req: PlanGenerateRequest,
        previous_plan: CampaignPlanResponse | None = None,
    ) -> CampaignPlanResponse:
        """Turn a plain-language campaign goal into an optimized spending plan."""
        if req.constraints is not None:
            constraints = req.constraints.model_copy(
                update={"budget_inr": req.budget_inr or req.constraints.budget_inr}
            )
            niches_str = (
                ", ".join(n.replace("_", " ") for n in constraints.target_niches)
                or "multi-category"
            )
            interpreted_brief = (
                f"₹{constraints.budget_inr:,} {niches_str} campaign "
                f"({constraints.preferred_format} format, {constraints.risk_profile} risk)."
            )
        else:
            parsed_goal = self.llm.parse_goal_to_constraints(
                goal_prompt=req.goal_prompt,
                budget_override=req.budget_inr,
            )
            constraints = parsed_goal.constraints
            interpreted_brief = parsed_goal.interpreted_brief

        scored = self.engine.score_candidates(
            goal_prompt=req.goal_prompt,
            constraints=constraints,
        )
        plan = build_optimized_campaign_plan(
            goal_prompt=req.goal_prompt,
            interpreted_brief=interpreted_brief,
            constraints=constraints,
            scored_candidates=scored,
            previous_plan=previous_plan,
            settings=self.settings,
        )
        self.store.save(plan)
        return plan

    def get_plan_by_id(self, plan_id: str) -> CampaignPlanResponse | None:
        """Fetch a previously generated plan from the session cache."""
        return self.store.get(plan_id)

    def build_creator_spotlight(
        self,
        creator_query: str,
        goal_prompt: str,
        constraints: CampaignConstraints,
        active_plan: CampaignPlanResponse | None = None,
    ) -> CreatorSpotlight | None:
        """Score one creator against the active campaign and explain their standing."""
        cid = self.engine.resolve_creator_identifier(creator_query)
        if cid is None:
            return None

        scored_all = self.engine.score_candidates(
            goal_prompt=goal_prompt or "general brand campaign",
            constraints=constraints,
            include_all_niches=True,
        )
        cand: ScoredCreatorCandidate | None = next(
            (item for item in scored_all if item.creator.creator_id == cid),
            None,
        )
        if cand is None:
            return None

        alloc_in_plan = None
        if active_plan is not None:
            alloc_in_plan = next(
                (a for a in active_plan.allocations if a.creator_id == cid),
                None,
            )

        is_in_plan = alloc_in_plan is not None
        posts_in_plan = alloc_in_plan.posts_booked if alloc_in_plan else 0
        price = cand.creator.price_per_post_inr
        intel = cand.intel_signal
        cpv_1k = round((price / max(intel.pred_views_med, 1.0)) * 1000.0, 2)

        if is_in_plan:
            verdict = (
                f"{cand.creator.display_handle} IS in the current plan for {posts_in_plan} "
                f"post(s) at ₹{price * posts_in_plan:,} (simulated), contributing "
                f"{intel.pred_views_med:,.0f} median views/post (₹{cpv_1k:,.0f}/1K CPV)."
            )
        else:
            verdict = self._explain_non_selection(cand, constraints, active_plan, cpv_1k)

        return CreatorSpotlight(
            creator_id=cid,
            display_handle=cand.creator.display_handle,
            niche=cand.creator.niche,
            creator_tier=cand.creator.creator_tier,
            dominant_format=cand.creator.dominant_format,
            price_per_post_inr=price,
            is_price_simulated=True,
            is_in_current_plan=is_in_plan,
            posts_in_current_plan=posts_in_plan,
            trend_signal=cand.trend_signal,
            intel_signal=cand.intel_signal,
            auditor_signal=cand.auditor_signal,
            conflicts=cand.conflicts,
            comparison_verdict=verdict,
        )

    @staticmethod
    def _explain_non_selection(
        cand: ScoredCreatorCandidate,
        constraints: CampaignConstraints,
        active_plan: CampaignPlanResponse | None,
        cpv_1k: float,
    ) -> str:
        """Build a concrete, data-backed verdict for why a creator was not selected."""
        cid = cand.creator.creator_id
        handle = cand.creator.display_handle
        price = cand.creator.price_per_post_inr
        reasons: list[str] = []

        if cid in constraints.exclude_creator_ids:
            reasons.append("explicitly excluded by manager constraint")
        if constraints.target_niches and cand.creator.niche not in constraints.target_niches:
            reasons.append(
                f"belongs to '{cand.creator.niche}' outside active target niches "
                f"({', '.join(constraints.target_niches)})"
            )
        if constraints.avoid_flagged_creators and (
            cand.auditor_signal.audit_status != "Verified Consistent"
        ):
            reasons.append(
                f"filtered out by avoid-flagged policy ({cand.auditor_signal.audit_status})"
            )
        if cand.avoid_keyword_hit:
            reasons.append("matched a brand avoid-keyword rule")
        if price > constraints.budget_inr:
            reasons.append(
                f"1-post simulated rate (₹{price:,}) exceeds total budget "
                f"(₹{constraints.budget_inr:,})"
            )
        elif price > constraints.budget_inr * constraints.max_creator_budget_share:
            cap_pct = int(constraints.max_creator_budget_share * 100)
            reasons.append(
                f"1-post simulated rate (₹{price:,}) exceeds the {cap_pct}% single-creator cap"
            )
        if cand.auditor_signal.audit_status != "Verified Consistent":
            reasons.append(
                f"carries Campaign Auditor '{cand.auditor_signal.audit_status}' flag "
                f"({cand.auditor_signal.audit_haircut:.2f}x haircut)"
            )
        if cand.trend_signal.status in ("Peaking", "Declining"):
            reasons.append(
                f"topic '{cand.trend_signal.topic_label}' is {cand.trend_signal.status} "
                f"({cand.trend_signal.trend_multiplier:.2f}x multiplier)"
            )

        plan_cpv = active_plan.summary.blended_cpv_1k_inr if active_plan else 0.0
        if not reasons:
            risk_lambda = RISK_LAMBDA_BY_PROFILE[constraints.risk_profile]
            util_per_lakh = (
                compute_risk_adjusted_single_utility(cand, risk_lambda) / max(price, 1) * 100_000
            )
            reasons.append(
                f"outranked on risk-adjusted reach per rupee (₹{cpv_1k:,.0f}/1K vs. "
                f"₹{plan_cpv:,.0f}/1K plan blended CPV; {util_per_lakh:,.0f} risk-adj views/₹1L)"
            )

        return (
            f"{handle} was not selected because: {'; '.join(reasons)}. "
            f"Adding 1 post costs ₹{price:,} (simulated) for "
            f"{cand.intel_signal.pred_views_low:,.0f}–{cand.intel_signal.pred_views_high:,.0f} "
            f"expected views (median {cand.intel_signal.pred_views_med:,.0f})."
        )

    def _apply_constraint_mutations(
        self,
        base: CampaignConstraints,
        parsed_intent: Any,
    ) -> tuple[CampaignConstraints, list[str]]:
        """Apply parsed manager constraint changes cleanly and log exact deltas."""
        updates: dict[str, Any] = {}
        applied: list[str] = []

        if parsed_intent.new_budget_inr is not None:
            new_b = max(25_000, min(50_000_000, int(parsed_intent.new_budget_inr)))
            if new_b != base.budget_inr:
                updates["budget_inr"] = new_b
                applied.append(f"Budget updated: ₹{base.budget_inr:,} -> ₹{new_b:,}")

        if (
            parsed_intent.new_preferred_format is not None
            and parsed_intent.new_preferred_format != base.preferred_format
        ):
            updates["preferred_format"] = parsed_intent.new_preferred_format
            applied.append(f"Format preference set to '{parsed_intent.new_preferred_format}'")

        if (
            parsed_intent.new_risk_profile is not None
            and parsed_intent.new_risk_profile != base.risk_profile
        ):
            updates["risk_profile"] = parsed_intent.new_risk_profile
            applied.append(f"Risk profile switched to '{parsed_intent.new_risk_profile}'")

        if parsed_intent.new_max_creator_budget_share is not None:
            share = max(0.10, min(0.60, float(parsed_intent.new_max_creator_budget_share)))
            if abs(share - base.max_creator_budget_share) > 1e-3:
                updates["max_creator_budget_share"] = share
                applied.append(f"Max single-creator share cap set to {int(share * 100)}%")

        if parsed_intent.new_min_creators is not None:
            min_c = max(1, min(20, int(parsed_intent.new_min_creators)))
            updates["min_creators"] = min_c
            applied.append(f"Minimum creators target set to {min_c}")

        if parsed_intent.new_max_creators is not None:
            max_c = max(1, min(25, int(parsed_intent.new_max_creators)))
            updates["max_creators"] = max_c
            applied.append(f"Maximum creators cap set to {max_c}")

        if (
            parsed_intent.set_avoid_flagged_creators is not None
            and parsed_intent.set_avoid_flagged_creators != base.avoid_flagged_creators
        ):
            updates["avoid_flagged_creators"] = bool(parsed_intent.set_avoid_flagged_creators)
            is_avoid_on = updates["avoid_flagged_creators"]
            state_lbl = "ON (verified creators only)" if is_avoid_on else "OFF"
            applied.append(f"Avoid flagged creators set to {state_lbl}")

        if parsed_intent.replace_target_niches:
            clean_n = sanitize_niches(parsed_intent.replace_target_niches)
            if clean_n:
                updates["target_niches"] = clean_n
                applied.append(f"Target niches set to {', '.join(clean_n)}")
        elif parsed_intent.add_target_niches:
            clean_add = sanitize_niches(parsed_intent.add_target_niches)
            merged = list(dict.fromkeys([*base.target_niches, *clean_add]))
            if merged != base.target_niches:
                updates["target_niches"] = merged
                applied.append(f"Expanded target niches to {', '.join(merged)}")

        # Resolve handle -> creator_id for exclusions & locks
        excludes = list(base.exclude_creator_ids)
        locks = list(base.lock_creator_ids)

        for raw_h in parsed_intent.add_exclude_handles:
            cid = self.engine.resolve_creator_identifier(raw_h)
            if cid and cid not in excludes:
                excludes.append(cid)
                locks = [x for x in locks if x != cid]
                handle = self.engine.records_by_id[cid].display_handle
                applied.append(f"Excluded {handle}")

        for raw_h in parsed_intent.add_lock_handles:
            cid = self.engine.resolve_creator_identifier(raw_h)
            if cid and cid not in locks:
                locks.append(cid)
                excludes = [x for x in excludes if x != cid]
                handle = self.engine.records_by_id[cid].display_handle
                applied.append(f"Locked/prioritized {handle}")

        for raw_h in parsed_intent.remove_lock_handles:
            cid = self.engine.resolve_creator_identifier(raw_h)
            if cid and cid in locks:
                locks = [x for x in locks if x != cid]
                handle = self.engine.records_by_id[cid].display_handle
                applied.append(f"Unlocked {handle}")

        if excludes != base.exclude_creator_ids:
            updates["exclude_creator_ids"] = excludes
        if locks != base.lock_creator_ids:
            updates["lock_creator_ids"] = locks

        if parsed_intent.add_avoid_keywords:
            clean_kw = [k.strip().lower() for k in parsed_intent.add_avoid_keywords if k.strip()]
            merged_kw = list(dict.fromkeys([*base.avoid_keywords, *clean_kw]))
            if merged_kw != base.avoid_keywords:
                updates["avoid_keywords"] = merged_kw
                applied.append(f"Added brand avoid keywords: {', '.join(clean_kw)}")

        updated = base.model_copy(update=updates)
        if updated.max_creators < updated.min_creators:
            updated = updated.model_copy(update={"min_creators": updated.max_creators})
        return updated, applied

    def handle_pushback(self, req: PushbackRequest) -> PushbackResponse:
        """Process a conversational pushback turn with grounded model/solver tools."""
        active_plan = self.store.get(req.plan_id) or req.previous_plan
        goal_prompt = (
            (active_plan.goal_prompt if active_plan else "")
            or req.current_goal_prompt
            or req.message
        )
        base_constraints = (
            req.current_constraints
            or (active_plan.constraints_used if active_plan else None)
            or CampaignConstraints()
        )

        parse_res = self.llm.parse_pushback_intent(
            message=req.message,
            current_constraints=base_constraints,
            known_handles=self.all_handles,
            history=req.history,
        )
        intent = parse_res.parsed

        # Branch 1: Re-optimize plan with live before/after diff
        if intent.action_type == "reoptimize":
            new_constraints, applied = self._apply_constraint_mutations(base_constraints, intent)
            if applied:
                gen_req = PlanGenerateRequest(
                    goal_prompt=goal_prompt,
                    budget_inr=new_constraints.budget_inr,
                    constraints=new_constraints,
                )
                updated_plan = self.generate_plan(gen_req, previous_plan=active_plan)
                diff = updated_plan.diff_from_previous

                facts = {
                    "applied_changes": applied,
                    "new_summary": updated_plan.summary.model_dump(),
                    "diff_from_previous": diff.model_dump() if diff else None,
                    "top_allocations": [
                        {
                            "handle": a.display_handle,
                            "posts": a.posts_booked,
                            "spend_inr": a.total_spend_inr,
                            "views_80_band": [
                                a.expected_views_low,
                                a.expected_views_med,
                                a.expected_views_high,
                            ],
                            "trend": a.trend_signal.status,
                            "audit": a.auditor_signal.audit_status,
                        }
                        for a in updated_plan.allocations[:6]
                    ],
                    "portfolio_risks": updated_plan.portfolio_risks,
                }
                fallback_reply = (
                    f"Recalculated your plan ({'; '.join(applied)}).\n\n"
                    f"- **New Spend:** ₹{updated_plan.summary.total_spend_inr:,} / "
                    f"₹{updated_plan.summary.budget_inr:,} (simulated rates) across "
                    f"**{updated_plan.summary.num_creators} creators** "
                    f"({updated_plan.summary.total_posts} posts)\n"
                    f"- **Expected Reach (80% CQR Band):** "
                    f"{updated_plan.summary.total_views_low:,.0f} – "
                    f"**{updated_plan.summary.total_views_med:,.0f}** – "
                    f"{updated_plan.summary.total_views_high:,.0f} views "
                    f"(Blended CPV ₹{updated_plan.summary.blended_cpv_1k_inr:,.1f}/1K)\n"
                    + (f"- **Diff:** {diff.summary_line}" if diff else "")
                )
                reply, used_llm = self.llm.draft_grounded_reply(
                    user_message=req.message,
                    action_type="reoptimize",
                    grounded_facts=facts,
                    fallback_reply=fallback_reply,
                    history=req.history,
                )
                return PushbackResponse(
                    reply_markdown=reply,
                    action=PushbackActionSummary(
                        action_type="reoptimize",
                        applied_changes=applied,
                        target_creator_handles=intent.target_handles,
                        used_llm=parse_res.used_llm or used_llm,
                    ),
                    updated_plan=updated_plan,
                )

        # Branch 2: Explain or compare specific creator(s) ("Why not Creator X?")
        if intent.action_type in ("explain_creator", "compare_creator") and intent.target_handles:
            spotlights: list[CreatorSpotlight] = []
            for h in intent.target_handles[:2]:
                spot = self.build_creator_spotlight(
                    creator_query=h,
                    goal_prompt=goal_prompt,
                    constraints=base_constraints,
                    active_plan=active_plan,
                )
                if spot is not None:
                    spotlights.append(spot)

            if spotlights:
                primary = spotlights[0]
                facts = {
                    "inspected_creators": [s.model_dump() for s in spotlights],
                    "active_plan_summary": (
                        active_plan.summary.model_dump() if active_plan else None
                    ),
                }
                fallback_lines = [s.comparison_verdict for s in spotlights]
                reply, used_llm = self.llm.draft_grounded_reply(
                    user_message=req.message,
                    action_type=intent.action_type,
                    grounded_facts=facts,
                    fallback_reply="\n\n".join(fallback_lines),
                    history=req.history,
                )
                return PushbackResponse(
                    reply_markdown=reply,
                    action=PushbackActionSummary(
                        action_type=intent.action_type,
                        target_creator_handles=[s.display_handle for s in spotlights],
                        used_llm=parse_res.used_llm or used_llm,
                    ),
                    creator_spotlight=primary,
                )

        # Branch 3: General plan Q&A / strategy explanation grounded in active plan
        if active_plan is None:
            active_plan = self.generate_plan(
                PlanGenerateRequest(goal_prompt=goal_prompt, constraints=base_constraints)
            )

        facts = {
            "summary": active_plan.summary.model_dump(),
            "portfolio_risks": active_plan.portfolio_risks,
            "conflicts_overview": active_plan.conflicts_overview[:6],
            "runner_ups": [r.model_dump() for r in active_plan.runner_ups[:3]],
            "top_allocations": [
                {
                    "handle": a.display_handle,
                    "role": a.role_label,
                    "posts": a.posts_booked,
                    "spend_inr": a.total_spend_inr,
                    "views_med": a.expected_views_med,
                    "cpv_1k": a.effective_cpv_1k_inr,
                    "why_selected": a.why_selected,
                }
                for a in active_plan.allocations[:6]
            ],
        }
        fallback_reply = (
            f"Your active plan allocates **₹{active_plan.summary.total_spend_inr:,}** "
            f"(simulated) across **{active_plan.summary.num_creators} creators** for "
            f"**{active_plan.summary.total_views_med:,.0f}** median expected views "
            f"(80% band: {active_plan.summary.total_views_low:,.0f} – "
            f"{active_plan.summary.total_views_high:,.0f}). "
            f"Top risk to watch: {active_plan.portfolio_risks[0]}"
        )
        reply, used_llm = self.llm.draft_grounded_reply(
            user_message=req.message,
            action_type=intent.action_type,
            grounded_facts=facts,
            fallback_reply=fallback_reply,
            history=req.history,
        )
        return PushbackResponse(
            reply_markdown=reply,
            action=PushbackActionSummary(
                action_type=intent.action_type,
                target_creator_handles=intent.target_handles,
                used_llm=parse_res.used_llm or used_llm,
            ),
        )


@lru_cache(maxsize=1)
def get_orchestrator() -> CampaignCopilotOrchestrator:
    """Return cached singleton CampaignCopilotOrchestrator."""
    settings = get_settings()
    engine = get_scoring_engine()
    llm_client = GeminiCopilotClient(settings)
    return CampaignCopilotOrchestrator(engine=engine, llm_client=llm_client, settings=settings)
