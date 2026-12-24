"""
Module Purpose:
    Executes Check #4 of the mandatory validation suite (future portfolio
    backtest comparing our 3-agent MILP spending plans against a Most-Followed
    Creators baseline on unseen posts >= CUTOFF_DATE_T0) and verifies that
    changing Influencer Intel predictions causally changes the spending plan.

Layer:
    ML Pipeline — Evaluation & Portfolio Backtesting (Phase 3.2)

Inputs & Outputs:
    Inputs:
        - artifacts/catalog.db (creators + unseen future test posts >= T0)
        - artifacts/models/trend_scout_bundle.joblib (Phase 2.1)
        - artifacts/models/influencer_intel_bundle.joblib (Phase 2.3)
        - artifacts/models/campaign_auditor_bundle.joblib (Phase 2.4)
    Outputs:
        - artifacts/reports/backtest_results.json

Key Design Decisions / Guardrails:
    1. Strict Pre-T0 Planning: Every creator score, trend multiplier, audit
       haircut, and simulated INR price is derived strictly from data before
       CUTOFF_DATE_T0. Future test posts are touched ONLY to score realized ROI.
    2. Apples-to-Apples Baselines: Both Spend It Right (MILP) and the
       Most-Followed Creators baseline share the exact same eligible creator
       pool, ₹10,00,000 budget, 35% single-creator cap, and simulated rates.
    3. Prediction-Sensitivity Assertion: Verifies mathematically that shifting
       Influencer Intel predictions alters creator selection and spend allocation.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from ml.config import (
    CATALOG_DB_PATH,
    CUTOFF_DATE_T0,
    DEFAULT_CAMPAIGN_BUDGET_INR,
    DEFAULT_RISK_AVERSION_LAMBDA,
    MAX_CREATOR_BUDGET_SHARE,
    MODELS_DIR,
    MULTI_POST_REACH_MULTIPLIERS,
    REPORTS_DIR,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Policy bounds for flagged creators (mirrors runtime Conflict Resolver)
FLAGGED_MAX_POSTS: int = 1
FLAGGED_MAX_BUDGET_SHARE: float = 0.15
PERTURBATION_FACTOR: float = 0.50


@dataclass(frozen=True)
class CreatorCandidate:
    """Pre-T0 scored creator candidate fed into both MILP and baseline planners."""

    creator_id: str
    display_handle: str
    niche: str
    creator_tier: str
    price_per_post_inr: int
    subscriber_count_at_fetch: int
    pred_views_low: float
    pred_views_med: float
    pred_views_high: float
    trend_status: str
    trend_multiplier: float
    audit_status: str
    audit_haircut: float


@dataclass(frozen=True)
class StrategyOutcome:
    """Realized future-window performance for one simulated campaign strategy."""

    strategy_name: str
    budget_inr: int
    budget_spent_inr: int
    budget_utilization_pct: float
    num_creators: int
    total_posts_booked: int
    predicted_views_med: float
    realized_total_views: float
    realized_total_engagements: float
    realized_cpv_per_1k_inr: float
    allocations: list[dict[str, Any]]


def load_catalog_and_agent_bundles() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load creators, unseen future test posts, and all 3 trained agent bundles."""
    conn = sqlite3.connect(CATALOG_DB_PATH)
    try:
        creators_df = pd.read_sql_query(
            """
            SELECT creator_id, display_handle, niche, creator_tier,
                   price_per_post_inr, subscriber_count_at_fetch,
                   pre_t0_median_views
            FROM creators
            ORDER BY creator_id ASC
            """,
            conn,
        )
        test_posts_df = pd.read_sql_query(
            """
            SELECT post_id, creator_id, niche, published_at,
                   view_count, like_count, comment_count
            FROM posts
            WHERE split = 'test'
            ORDER BY creator_id ASC, published_at ASC
            """,
            conn,
        )
    finally:
        conn.close()

    bundles = {
        "trend": joblib.load(MODELS_DIR / "trend_scout_bundle.joblib"),
        "intel": joblib.load(MODELS_DIR / "influencer_intel_bundle.joblib"),
        "auditor": joblib.load(MODELS_DIR / "campaign_auditor_bundle.joblib"),
    }
    return creators_df, test_posts_df, bundles


def score_creators_at_t0(
    creators_df: pd.DataFrame,
    bundles: dict[str, Any],
) -> list[CreatorCandidate]:
    """Run all 3 trained agents strictly on pre-T0 snapshots to score every creator."""
    intel = bundles["intel"]
    trend = bundles["trend"]
    auditor = bundles["auditor"]

    models = intel["models"]
    cqr_offset = float(intel["cqr_offset"])
    feature_cols: list[str] = intel["feature_columns"]
    snapshots: dict[str, dict[str, Any]] = intel["creator_t0_snapshots"]
    forecasts_by_id: dict[str, dict[str, Any]] = trend["forecasts_by_id"]
    audits_by_id: dict[str, dict[str, Any]] = auditor["profiles_by_id"]

    eligible_rows = creators_df[creators_df["creator_id"].isin(snapshots)].copy()
    feat_matrix = pd.DataFrame(
        [snapshots[cid]["base_features"] for cid in eligible_rows["creator_id"]],
        columns=feature_cols,
    )

    q10 = np.asarray(models[0.10].predict(feat_matrix), dtype=float)
    q50 = np.asarray(models[0.50].predict(feat_matrix), dtype=float)
    q90 = np.asarray(models[0.90].predict(feat_matrix), dtype=float)
    ordered = np.sort(np.vstack([q10, q50, q90]), axis=0)
    q_low, q_med, q_high = ordered[0], ordered[1], ordered[2]

    candidates: list[CreatorCandidate] = []
    for idx, row in enumerate(eligible_rows.itertuples(index=False)):
        cid = str(row.creator_id)
        snap = snapshots[cid]
        base_log = np.log1p(max(1.0, float(snap["baseline_trailing_median_views"])))

        low_v = float(np.maximum(1.0, np.expm1(np.clip(base_log + q_low[idx] - cqr_offset, 0, 18))))
        med_v = float(np.maximum(1.0, np.expm1(np.clip(base_log + q_med[idx], 0, 18))))
        high_v = float(
            np.maximum(med_v, np.expm1(np.clip(base_log + q_high[idx] + cqr_offset, 0, 18)))
        )
        low_v = min(low_v, med_v)

        topic_fc = forecasts_by_id.get(str(snap["primary_topic_id"]), {})
        audit_prof = audits_by_id.get(cid, {})

        candidates.append(
            CreatorCandidate(
                creator_id=cid,
                display_handle=str(row.display_handle),
                niche=str(row.niche),
                creator_tier=str(row.creator_tier),
                price_per_post_inr=int(row.price_per_post_inr),
                subscriber_count_at_fetch=int(row.subscriber_count_at_fetch),
                pred_views_low=round(low_v, 1),
                pred_views_med=round(med_v, 1),
                pred_views_high=round(high_v, 1),
                trend_status=str(topic_fc.get("status", "Stable")),
                trend_multiplier=float(topic_fc.get("trend_multiplier", 1.0)),
                audit_status=str(audit_prof.get("audit_status", "Verified Consistent")),
                audit_haircut=float(audit_prof.get("audit_haircut", 1.0)),
            )
        )

    return candidates


def solve_milp_plan(
    candidates: list[CreatorCandidate],
    budget_inr: int,
    risk_lambda: float = DEFAULT_RISK_AVERSION_LAMBDA,
) -> dict[str, int]:
    """Allocate campaign budget via HiGHS MILP maximizing risk-adjusted reach.

    Returns:
        Mapping of creator_id -> booked post count (1, 2, or 3).
    """
    post_options = sorted(MULTI_POST_REACH_MULTIPLIERS.keys())
    max_single_spend = budget_inr * MAX_CREATOR_BUDGET_SHARE
    flagged_spend_cap = budget_inr * FLAGGED_MAX_BUDGET_SHARE

    var_meta: list[tuple[str, int]] = []
    utilities: list[float] = []
    costs: list[float] = []
    creator_var_indices: dict[str, list[int]] = {}

    for cand in candidates:
        is_flagged = cand.audit_status != "Verified Consistent"
        allowed_k = [1] if is_flagged else post_options
        creator_cap = min(max_single_spend, flagged_spend_cap) if is_flagged else max_single_spend

        downside = max(0.0, cand.pred_views_med - cand.pred_views_low)
        risk_adj_single = max(1.0, cand.pred_views_med - risk_lambda * downside)

        for k in allowed_k:
            cost_k = float(cand.price_per_post_inr * k)
            if cost_k > creator_cap or cost_k > budget_inr:
                continue

            reach_mult = MULTI_POST_REACH_MULTIPLIERS[k]
            utility = (
                cand.trend_multiplier
                * cand.audit_haircut
                * reach_mult
                * risk_adj_single
            )
            var_idx = len(var_meta)
            var_meta.append((cand.creator_id, k))
            utilities.append(utility)
            costs.append(cost_k)
            creator_var_indices.setdefault(cand.creator_id, []).append(var_idx)

    n_vars = len(var_meta)
    if n_vars == 0:
        return {}

    # Row 0: total spend <= budget_inr; Rows 1..M: at most 1 post-count slot per creator
    creator_groups = list(creator_var_indices.values())
    n_rows = 1 + len(creator_groups)
    a_matrix = np.zeros((n_rows, n_vars), dtype=float)
    ub = np.ones(n_rows, dtype=float)

    a_matrix[0, :] = np.asarray(costs, dtype=float)
    ub[0] = float(budget_inr)
    for row_idx, indices in enumerate(creator_groups, start=1):
        a_matrix[row_idx, indices] = 1.0

    result = milp(
        c=-np.asarray(utilities, dtype=float),
        integrality=np.ones(n_vars, dtype=int),
        bounds=Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars)),
        constraints=LinearConstraint(a_matrix, lb=-np.inf, ub=ub),
    )
    if not result.success or result.x is None:
        logger.warning("MILP solver did not converge: %s", result.message)
        return {}

    selected: dict[str, int] = {}
    for idx, val in enumerate(result.x):
        if val > 0.5:
            cid, k = var_meta[idx]
            selected[cid] = k
    return selected

def solve_most_followed_baseline(
    candidates: list[CreatorCandidate],
    budget_inr: int,
) -> dict[str, int]:
    """Baseline simulating naive follower-count buying under the same budget/caps.

    Sorts eligible creators by subscriber count descending and allocates up to
    3 posts per creator while honoring the same 35% single-creator budget cap.
    """
    ranked = sorted(
        candidates,
        key=lambda c: c.subscriber_count_at_fetch,
        reverse=True,
    )
    max_single_spend = budget_inr * MAX_CREATOR_BUDGET_SHARE
    remaining = budget_inr
    selected: dict[str, int] = {}

    for _round_idx in range(1, 4):
        progressed = False
        for cand in ranked:
            cur_k = selected.get(cand.creator_id, 0)
            if cur_k >= 3:
                continue
            next_cost = cand.price_per_post_inr
            if next_cost <= remaining and (cur_k + 1) * next_cost <= max_single_spend:
                selected[cand.creator_id] = cur_k + 1
                remaining -= next_cost
                progressed = True
        if not progressed:
            break

    return selected


def evaluate_realized_plan(
    strategy_name: str,
    selected: dict[str, int],
    cand_map: dict[str, CreatorCandidate],
    test_posts_by_creator: dict[str, pd.DataFrame],
    budget_inr: int,
) -> StrategyOutcome:
    """Measure actual unseen future-window views & CPV for a booked creator plan.

    For a creator booked for k posts:
      - Uses the actual chronological sum of their first k unseen future posts
        when they published >= k posts after T0.
      - If they published m < k posts in the 30-day window, scales their realized
        future mean by k so both strategies use identical fair accounting.
    """
    total_spend = 0
    total_pred_med = 0.0
    total_realized_views = 0.0
    total_realized_eng = 0.0
    allocation_rows: list[dict[str, Any]] = []

    ordered_slots = sorted(
        selected.items(),
        key=lambda x: x[1] * cand_map[x[0]].price_per_post_inr,
        reverse=True,
    )
    for cid, k in ordered_slots:
        cand = cand_map[cid]
        spend = cand.price_per_post_inr * k
        total_spend += spend

        # Linear per-post views expectation for apples-to-apples comparison
        pred_k_views = cand.pred_views_med * k
        total_pred_med += pred_k_views

        future_df = test_posts_by_creator[cid]
        if len(future_df) >= k:
            realized_slice = future_df.iloc[:k]
            realized_views = float(realized_slice["view_count"].sum())
            realized_eng = float(
                (realized_slice["like_count"] + realized_slice["comment_count"]).sum()
            )
        else:
            realized_views = float(future_df["view_count"].mean()) * k
            realized_eng = (
                float((future_df["like_count"] + future_df["comment_count"]).mean()) * k
            )

        total_realized_views += realized_views
        total_realized_eng += realized_eng

        allocation_rows.append(
            {
                "creator_id": cid,
                "display_handle": cand.display_handle,
                "niche": cand.niche,
                "tier": cand.creator_tier,
                "posts_booked": k,
                "simulated_spend_inr": spend,
                "predicted_views_med": round(pred_k_views, 1),
                "realized_views": round(realized_views, 1),
                "trend_status": cand.trend_status,
                "audit_status": cand.audit_status,
            }
        )

    cpv_1k = (
        round((total_spend / total_realized_views) * 1000.0, 2)
        if total_realized_views > 0
        else 0.0
    )

    return StrategyOutcome(
        strategy_name=strategy_name,
        budget_inr=budget_inr,
        budget_spent_inr=total_spend,
        budget_utilization_pct=round((total_spend / max(budget_inr, 1)) * 100.0, 1),
        num_creators=len(selected),
        total_posts_booked=int(sum(selected.values())),
        predicted_views_med=round(total_pred_med, 1),
        realized_total_views=round(total_realized_views, 1),
        realized_total_engagements=round(total_realized_eng, 1),
        realized_cpv_per_1k_inr=cpv_1k,
        allocations=allocation_rows,
    )


def run_prediction_sensitivity_check(
    candidates: list[CreatorCandidate],
    budget_inr: int,
) -> dict[str, Any]:
    """Verify that perturbing Influencer Intel predictions measurably changes the plan."""
    base_plan = solve_milp_plan(candidates, budget_inr)
    base_creators = set(base_plan.keys())

    perturbed_candidates: list[CreatorCandidate] = []
    for cand in candidates:
        if cand.creator_id in base_creators:
            perturbed_candidates.append(
                CreatorCandidate(
                    creator_id=cand.creator_id,
                    display_handle=cand.display_handle,
                    niche=cand.niche,
                    creator_tier=cand.creator_tier,
                    price_per_post_inr=cand.price_per_post_inr,
                    subscriber_count_at_fetch=cand.subscriber_count_at_fetch,
                    pred_views_low=round(cand.pred_views_low * PERTURBATION_FACTOR, 1),
                    pred_views_med=round(cand.pred_views_med * PERTURBATION_FACTOR, 1),
                    pred_views_high=round(cand.pred_views_high * PERTURBATION_FACTOR, 1),
                    trend_status=cand.trend_status,
                    trend_multiplier=cand.trend_multiplier,
                    audit_status=cand.audit_status,
                    audit_haircut=cand.audit_haircut,
                )
            )
        else:
            perturbed_candidates.append(cand)

    perturbed_plan = solve_milp_plan(perturbed_candidates, budget_inr)
    perturbed_creators = set(perturbed_plan.keys())

    cand_prices = {c.creator_id: c.price_per_post_inr for c in candidates}
    all_ids = base_creators | perturbed_creators
    spend_reallocated = sum(
        abs(base_plan.get(cid, 0) - perturbed_plan.get(cid, 0)) * cand_prices[cid]
        for cid in all_ids
    ) // 2

    dropped = sorted(base_creators - perturbed_creators)
    added = sorted(perturbed_creators - base_creators)
    plan_changed = base_plan != perturbed_plan

    if not plan_changed:
        raise AssertionError(
            "Sensitivity check failed: perturbing Influencer Intel predictions "
            "did not change the spending plan."
        )

    return {
        "scenario": "skincare_beauty (₹10,00,000) — selected creators' predicted views cut by 50%",
        "plan_changed": plan_changed,
        "base_creator_count": len(base_creators),
        "perturbed_creator_count": len(perturbed_creators),
        "creators_dropped_count": len(dropped),
        "creators_added_count": len(added),
        "budget_reallocated_inr": int(spend_reallocated),
    }


def run_portfolio_backtest(budget_inr: int = DEFAULT_CAMPAIGN_BUDGET_INR) -> dict[str, Any]:
    """Run Check #4 across all 6 single-niche campaigns plus 1 cross-niche campaign."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    creators_df, test_posts_df, bundles = load_catalog_and_agent_bundles()
    all_candidates = score_creators_at_t0(creators_df, bundles)

    test_posts_by_creator: dict[str, pd.DataFrame] = {
        str(cid): grp.sort_values("published_at").reset_index(drop=True)
        for cid, grp in test_posts_df.groupby("creator_id", sort=False)
    }

    # Retain creators who actually published >= 1 post in the future test window
    evaluable = [c for c in all_candidates if c.creator_id in test_posts_by_creator]
    cand_map = {c.creator_id: c for c in evaluable}

    niches = sorted({c.niche for c in evaluable})
    scenarios: list[tuple[str, list[CreatorCandidate]]] = [
        (niche, [c for c in evaluable if c.niche == niche]) for niche in niches
    ]
    scenarios.append(("all_niches_multi_category", evaluable))

    campaign_results: list[dict[str, Any]] = []
    wins = 0
    total_copilot_views = 0.0
    total_baseline_views = 0.0
    total_copilot_spend = 0
    total_baseline_spend = 0

    for scenario_name, pool in scenarios:
        copilot_sel = solve_milp_plan(pool, budget_inr)
        baseline_sel = solve_most_followed_baseline(pool, budget_inr)

        copilot_out = evaluate_realized_plan(
            "spend_it_right_copilot", copilot_sel, cand_map, test_posts_by_creator, budget_inr
        )
        baseline_out = evaluate_realized_plan(
            "most_followed_baseline", baseline_sel, cand_map, test_posts_by_creator, budget_inr
        )

        views_lift_pct = (
            (copilot_out.realized_total_views - baseline_out.realized_total_views)
            / max(baseline_out.realized_total_views, 1.0)
            * 100.0
        )
        cpv_savings_pct = (
            (baseline_out.realized_cpv_per_1k_inr - copilot_out.realized_cpv_per_1k_inr)
            / max(baseline_out.realized_cpv_per_1k_inr, 1.0)
            * 100.0
        )

        won = copilot_out.realized_total_views > baseline_out.realized_total_views
        if scenario_name != "all_niches_multi_category":
            if won:
                wins += 1
            total_copilot_views += copilot_out.realized_total_views
            total_baseline_views += baseline_out.realized_total_views
            total_copilot_spend += copilot_out.budget_spent_inr
            total_baseline_spend += baseline_out.budget_spent_inr

        campaign_results.append(
            {
                "scenario": scenario_name,
                "eligible_creators_with_future_posts": len(pool),
                "copilot_won": won,
                "realized_views_lift_pct": round(views_lift_pct, 1),
                "realized_cpv_savings_pct": round(cpv_savings_pct, 1),
                "spend_it_right": asdict(copilot_out),
                "most_followed_baseline": asdict(baseline_out),
            }
        )

    skincare_pool = [c for c in evaluable if c.niche == "skincare_beauty"]
    sensitivity = run_prediction_sensitivity_check(skincare_pool, budget_inr)

    agg_lift_pct = (
        ((total_copilot_views - total_baseline_views) / max(total_baseline_views, 1.0)) * 100.0
    )
    agg_copilot_cpv = round((total_copilot_spend / max(total_copilot_views, 1.0)) * 1000.0, 2)
    agg_baseline_cpv = round((total_baseline_spend / max(total_baseline_views, 1.0)) * 1000.0, 2)

    payload = {
        "as_of_cutoff_t0": CUTOFF_DATE_T0,
        "budget_per_campaign_inr": budget_inr,
        "pricing_disclosure": "All INR rates are simulated deterministically from pre-T0 views.",
        "summary_across_6_niches": {
            "campaigns_tested": len(niches),
            "copilot_wins": wins,
            "win_rate_pct": round((wins / max(len(niches), 1)) * 100.0, 1),
            "aggregate_copilot_realized_views": round(total_copilot_views, 1),
            "aggregate_baseline_realized_views": round(total_baseline_views, 1),
            "aggregate_views_lift_pct": round(agg_lift_pct, 1),
            "aggregate_copilot_cpv_1k_inr": agg_copilot_cpv,
            "aggregate_baseline_cpv_1k_inr": agg_baseline_cpv,
        },
        "prediction_sensitivity_check": sensitivity,
        "campaigns": campaign_results,
    }

    out_path = REPORTS_DIR / "backtest_results.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    logger.info("Saved Check #4 portfolio backtest results to %s", out_path)
    return payload


def main() -> None:
    """CLI entry point for Check #4 future portfolio backtest."""
    results = run_portfolio_backtest()
    summ = results["summary_across_6_niches"]
    sens = results["prediction_sensitivity_check"]

    print(
        f"\n=== CHECK #4: FUTURE PORTFOLIO BACKTEST "
        f"(BUDGET = ₹{results['budget_per_campaign_inr']:,} EACH, POSTS >= {CUTOFF_DATE_T0}) ==="
    )
    for camp in results["campaigns"]:
        co = camp["spend_it_right"]
        ba = camp["most_followed_baseline"]
        tag = "WIN " if camp["copilot_won"] else "LOSS"
        print(
            f"  [{tag}] {camp['scenario']:<26} | "
            f"Co-Pilot: {co['realized_total_views']:>10,.0f} views "
            f"(₹{co['realized_cpv_per_1k_inr']:>7.1f}/1K) vs "
            f"Most-Followed: {ba['realized_total_views']:>10,.0f} views "
            f"(₹{ba['realized_cpv_per_1k_inr']:>7.1f}/1K) | "
            f"Lift: {camp['realized_views_lift_pct']:+6.1f}%"
        )

    print("\n=== AGGREGATE ACROSS 6 NICHE CAMPAIGNS ===")
    print(
        f"  Win Rate             : {summ['copilot_wins']}/{summ['campaigns_tested']} "
        f"({summ['win_rate_pct']:.1f}%)"
    )
    print(f"  Aggregate Views Lift : {summ['aggregate_views_lift_pct']:+.1f}%")
    print(
        f"  Aggregate Realized CPV: Co-Pilot ₹{summ['aggregate_copilot_cpv_1k_inr']:.2f}/1K "
        f"vs Most-Followed ₹{summ['aggregate_baseline_cpv_1k_inr']:.2f}/1K"
    )
    print("\n=== INFLUENCER INTEL SENSITIVITY CHECK ===")
    print(
        f"  Plan Changed: {sens['plan_changed']} | "
        f"Dropped: {sens['creators_dropped_count']} | Added: {sens['creators_added_count']} | "
        f"Spend Reallocated: ₹{sens['budget_reallocated_inr']:,}"
    )


if __name__ == "__main__":
    main()
