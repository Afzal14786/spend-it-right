"use client";

/**
 * Module Purpose:
 *   Executive decision memo header for an active Spend It Right campaign plan.
 *   Renders:
 *     1. Plan header with Export Brief (secondary) & Approve Plan (primary Ink)
 *     2. Responsive 4-column hairline KPI strip with tabular INR & 80% CQR reach
 *     3. Live Before-vs-After Diff strip whenever pushback updates the plan
 *     4. 3-Pillar Decision Brief ("Why This Plan", "What Was Given Up",
 *        "What Could Prove It Wrong") derived strictly from model outputs
 *     5. Explicit Inter-Agent Conflict Settlement callout + simulated pricing note
 *
 * Layer:
 *   Frontend UI Component — Executive Summary & Sign-Off
 */

import { useState } from "react";
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronRight,
  FileText,
  GitCompareArrows,
  RotateCcw,
} from "lucide-react";

import { formatInr, formatInrCompact, formatViewsCompact } from "@/lib/format";
import type { CampaignPlanResponse, PlanDiffChange } from "@/types/api";

/** Props accepted by PlanSummaryStrip. */
export interface PlanSummaryStripProps {
  plan: CampaignPlanResponse;
  onOpenApprovalBrief: () => void;
  onOpenValidation?: () => void;
  isApproved?: boolean;
  onToggleApprove?: () => void;
}

/** Format signed INR delta with explicit +/- sign. */
function formatSignedInr(delta: number): string {
  const prefix = delta > 0 ? "+" : delta < 0 ? "-" : "";
  return `${prefix}${formatInrCompact(Math.abs(delta))}`;
}

/** Format signed compact view count delta with explicit +/- sign. */
function formatSignedViews(delta: number): string {
  const prefix = delta > 0 ? "+" : delta < 0 ? "-" : "";
  return `${prefix}${formatViewsCompact(Math.abs(delta))}`;
}

/** Format individual roster diff change concisely. */
function formatChangeLabel(change: PlanDiffChange): string {
  if (change.change_type === "added") {
    return `+ ${change.display_handle} (${change.new_posts}p)`;
  }
  if (change.change_type === "removed") {
    return `- ${change.display_handle}`;
  }
  return `${change.display_handle} (${change.previous_posts}p -> ${change.new_posts}p)`;
}

/**
 * Renders the editorial KPI band, diff strip, 3-pillar decision brief, and approval state.
 */
export function PlanSummaryStrip({
  plan,
  onOpenApprovalBrief,
  onOpenValidation,
  isApproved: controlledApproved,
  onToggleApprove,
}: PlanSummaryStripProps) {
  const [localApprovedPlanId, setLocalApprovedPlanId] = useState<string | null>(
    null,
  );
  const [conflictsOpen, setConflictsOpen] = useState<boolean>(true);

  const isApproved =
    controlledApproved !== undefined
      ? controlledApproved
      : localApprovedPlanId === plan.plan_id;

  const handleToggleApprove = (): void => {
    if (onToggleApprove) {
      onToggleApprove();
      return;
    }
    setLocalApprovedPlanId((prev) =>
      prev === plan.plan_id ? null : plan.plan_id,
    );
  };

  const {
    summary,
    allocations,
    runner_ups,
    portfolio_risks,
    conflicts_overview,
  } = plan;
  const diff = plan.diff_from_previous;

  // Derive 3-pillar decision brief strictly from live model/MILP outputs
  const risingCount = allocations.filter(
    (a) => a.trend_signal.status === "Rising",
  ).length;
  const verifiedCount = allocations.filter(
    (a) => a.auditor_signal.audit_status === "Verified Consistent",
  ).length;
  const avgBrandFit =
    allocations.length > 0
      ? allocations.reduce(
          (acc, a) => acc + a.auditor_signal.brand_fit_score,
          0,
        ) / allocations.length
      : 0;
  const topAnchor = allocations[0];
  const topRunnerUp = runner_ups[0];

  return (
    <section aria-label="Campaign Plan Executive Summary" className="space-y-3">
      {/* Approved Sign-Off Confirmation Banner */}
      {isApproved && (
        <div className="flex flex-col gap-2.5 rounded-xl border border-emerald-700/25 bg-emerald-50/60 px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-start gap-2.5">
            <span className="mt-0.5 inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-emerald-700 text-white">
              <Check className="h-3.5 w-3.5" strokeWidth={2} />
            </span>
            <div className="text-xs leading-relaxed text-[#141413]">
              <span className="font-semibold">
                Plan approved for stakeholder sign-off.
              </span>{" "}
              <span className="text-[#575652]">
                {formatInr(summary.total_spend_inr)} allocated across{" "}
                {summary.num_creators} creators ({summary.total_posts} posts).
                Export the Markdown brief or reopen to continue adjusting.
              </span>
            </div>
          </div>
          <div className="flex shrink-0 items-center gap-2 self-end sm:self-center">
            <button
              type="button"
              onClick={onOpenApprovalBrief}
              className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-[#141413] px-3 text-xs font-medium text-white transition hover:bg-[#2A2A28]"
            >
              <FileText className="h-3.5 w-3.5" strokeWidth={1.75} />
              Open Brief
            </button>
            <button
              type="button"
              onClick={handleToggleApprove}
              className="inline-flex h-8 items-center gap-1 rounded-lg border border-[#E5E5E0] bg-white px-2.5 text-xs font-medium text-[#575652] transition hover:text-[#141413]"
            >
              <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.75} />
              Reopen
            </button>
          </div>
        </div>
      )}

      {/* Main Executive Memo Sheet */}
      <div className="overflow-hidden rounded-xl border border-[#E5E5E0] bg-white">
        {/* Top Action & Meta Bar */}
        <div className="flex flex-col gap-3 border-b border-[#E5E5E0] px-4 py-3.5 sm:flex-row sm:items-center sm:justify-between sm:px-5">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
              <h2 className="text-[15px] font-semibold tracking-tight text-[#141413]">
                Recommended Spending Plan
              </h2>
              <span className="num-tabular font-mono text-[11px] text-[#8A8882]">
                {plan.plan_id}
              </span>
              {isApproved && (
                <span className="inline-flex items-center gap-1 text-[11px] font-medium text-emerald-700">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-600" />
                  Approved
                </span>
              )}
            </div>
            <p className="mt-0.5 text-[11px] text-[#8A8882]">
              Pre-T0 forecast anchor ({plan.as_of_cutoff_t0}) &middot;{" "}
              <span className="capitalize">
                {plan.constraints_used.risk_profile}
              </span>{" "}
              risk &middot; Max{" "}
              {Math.round(plan.constraints_used.max_creator_budget_share * 100)}
              % per creator
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={onOpenApprovalBrief}
              className="inline-flex h-8 flex-1 items-center justify-center gap-1.5 rounded-lg border border-[#E5E5E0] bg-white px-3 text-xs font-medium text-[#141413] transition hover:border-[#D4D4CD] hover:bg-[#F7F7F5] sm:flex-none"
            >
              <FileText
                className="h-3.5 w-3.5 text-[#575652]"
                strokeWidth={1.75}
              />
              Export Brief
            </button>

            <button
              type="button"
              onClick={handleToggleApprove}
              className={`inline-flex h-9 flex-1 items-center justify-center gap-1.5 rounded-lg px-3.5 text-[13px] font-medium transition sm:flex-none ${
                isApproved
                  ? "border border-emerald-700/30 bg-emerald-50 text-emerald-800 hover:bg-emerald-100/70"
                  : "bg-[#141413] text-white hover:bg-[#2A2A28]"
              }`}
            >
              <Check className="h-4 w-4" strokeWidth={1.75} />
              {isApproved ? "Approved" : "Approve Plan"}
            </button>
          </div>
        </div>

        {/* 4-Column Hairline KPI Band */}
        <div className="grid grid-cols-2 divide-x divide-y divide-[#E5E5E0] lg:grid-cols-4 lg:divide-y-0">
          {/* KPI 1: Allocated Spend */}
          <div className="p-4 sm:px-5">
            <div className="text-[11px] font-medium uppercase tracking-wider text-[#8A8882]">
              Allocated Spend
            </div>
            <div className="num-tabular mt-1.5 font-mono text-lg font-semibold tracking-tight text-[#141413] sm:text-xl">
              {formatInr(summary.total_spend_inr)}
            </div>
            <div className="num-tabular mt-1 text-[11px] text-[#575652]">
              {summary.budget_utilization_pct.toFixed(1)}% of{" "}
              {formatInrCompact(summary.budget_inr)}
              {summary.unspent_budget_inr > 0 && (
                <span className="text-[#8A8882]">
                  {" "}
                  &middot; {formatInrCompact(summary.unspent_budget_inr)} left
                </span>
              )}
            </div>
          </div>

          {/* KPI 2: 80% Calibrated Reach */}
          <div className="p-4 sm:px-5">
            <div className="text-[11px] font-medium uppercase tracking-wider text-[#8A8882]">
              80% Expected Reach
            </div>
            <div className="num-tabular mt-1.5 font-mono text-lg font-semibold tracking-tight text-teal-700 sm:text-xl">
              {formatViewsCompact(summary.total_views_med)}
              <span className="ml-1 font-sans text-[11px] font-normal text-[#8A8882]">
                med
              </span>
            </div>
            <div className="num-tabular mt-1 font-mono text-[11px] text-[#575652]">
              {formatViewsCompact(summary.total_views_low)} &ndash;{" "}
              {formatViewsCompact(summary.total_views_high)}
            </div>
          </div>

          {/* KPI 3: Blended CPV */}
          <div className="p-4 sm:px-5">
            <div className="text-[11px] font-medium uppercase tracking-wider text-[#8A8882]">
              Blended CPV / 1K
            </div>
            <div className="num-tabular mt-1.5 font-mono text-lg font-semibold tracking-tight text-[#141413] sm:text-xl">
              ₹{summary.blended_cpv_1k_inr.toFixed(0)}
            </div>
            <div className="num-tabular mt-1 text-[11px] text-[#575652]">
              {summary.num_creators} creators &middot; {summary.total_posts}{" "}
              posts
            </div>
          </div>

          {/* KPI 4: Safeguards & Disagreements */}
          <div className="p-4 sm:px-5">
            <div className="text-[11px] font-medium uppercase tracking-wider text-[#8A8882]">
              Agent Safeguards
            </div>
            <div className="num-tabular mt-1.5 font-mono text-lg font-semibold tracking-tight text-[#141413] sm:text-xl">
              {summary.conflicts_resolved_count > 0
                ? `${summary.conflicts_resolved_count} capped`
                : "All aligned"}
            </div>
            <div className="mt-1 flex items-center gap-1.5 text-[11px] text-[#575652]">
              <span
                className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                  summary.flagged_creators_count > 0
                    ? "bg-amber-600"
                    : "bg-emerald-600"
                }`}
              />
              <span>
                {summary.flagged_creators_count > 0
                  ? `${summary.flagged_creators_count} flagged for check`
                  : "All creators verified"}
              </span>
            </div>
          </div>
        </div>

        {/* Live Before-vs-After Diff Strip (shown after pushback re-optimization) */}
        {diff && (
          <div className="border-t border-[#E5E5E0] border-l-2 border-l-teal-700 bg-teal-50/40 px-4 py-3 sm:px-5">
            <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
              <div className="flex items-start gap-2 text-xs text-[#141413]">
                <GitCompareArrows
                  className="mt-0.5 h-3.5 w-3.5 shrink-0 text-teal-700"
                  strokeWidth={1.75}
                />
                <span className="font-medium leading-snug">
                  {diff.summary_line}
                </span>
              </div>

              <div className="num-tabular flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[11px]">
                <span className="text-[#575652]">
                  Spend:{" "}
                  <strong className="text-[#141413]">
                    {formatSignedInr(diff.spend_delta_inr)}
                  </strong>
                </span>
                <span className="text-[#575652]">
                  Reach:{" "}
                  <strong
                    className={
                      diff.expected_views_med_delta >= 0
                        ? "text-emerald-700"
                        : "text-rose-700"
                    }
                  >
                    {formatSignedViews(diff.expected_views_med_delta)}
                  </strong>
                </span>
                <span className="text-[#575652]">
                  CPV:{" "}
                  <strong
                    className={
                      diff.blended_cpv_delta_inr <= 0
                        ? "text-emerald-700"
                        : "text-amber-700"
                    }
                  >
                    {diff.blended_cpv_delta_inr > 0 ? "+" : ""}₹
                    {diff.blended_cpv_delta_inr.toFixed(0)}/1K
                  </strong>
                </span>
              </div>
            </div>

            {diff.changes.length > 0 && (
              <div className="mt-2 flex flex-wrap gap-1.5">
                {diff.changes.map((chg) => {
                  const toneClass =
                    chg.change_type === "added" ||
                    chg.change_type === "posts_increased"
                      ? "border-emerald-700/20 bg-white text-emerald-800"
                      : "border-rose-700/20 bg-white text-rose-800";
                  return (
                    <span
                      key={`${chg.creator_id}-${chg.change_type}`}
                      className={`num-tabular inline-flex items-center rounded-md border px-2 py-0.5 font-mono text-[11px] ${toneClass}`}
                    >
                      {formatChangeLabel(chg)}
                    </span>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {/* 3-Pillar Decision Brief: Why / Given Up / What Could Prove It Wrong */}
        <div className="grid grid-cols-1 divide-y divide-[#E5E5E0] border-t border-[#E5E5E0] md:grid-cols-3 md:divide-x md:divide-y-0">
          {/* Pillar 1: Why This Plan */}
          <div className="p-4 sm:px-5">
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#575652]">
              Why This Plan
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-[#141413]">
              Optimizes risk-adjusted reach across{" "}
              <span className="font-medium">
                {verifiedCount}/{allocations.length}
              </span>{" "}
              verified creators ({risingCount} on rising topics, avg brand fit{" "}
              <span className="num-tabular font-mono">
                {avgBrandFit.toFixed(0)}/100
              </span>
              )
              {topAnchor
                ? `, anchored by ${topAnchor.display_handle} (${topAnchor.posts_booked} ${topAnchor.posts_booked === 1 ? "post" : "posts"}).`
                : "."}
            </p>
          </div>

          {/* Pillar 2: What Was Given Up */}
          <div className="p-4 sm:px-5">
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#575652]">
              What Was Given Up
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-[#575652]">
              {topRunnerUp ? (
                <>
                  Held back{" "}
                  <span className="font-medium text-[#141413]">
                    {runner_ups.length} runner-up
                    {runner_ups.length === 1 ? "" : "s"}
                  </span>{" "}
                  led by{" "}
                  <span className="font-medium text-[#141413]">
                    {topRunnerUp.display_handle}
                  </span>{" "}
                  — {topRunnerUp.exclusion_reason}
                </>
              ) : (
                "All eligible creators within budget and diversification caps are already included."
              )}
            </p>
          </div>

          {/* Pillar 3: What Could Prove It Wrong */}
          <div className="p-4 sm:px-5">
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#575652]">
              What Could Prove It Wrong
            </h3>
            {portfolio_risks.length > 0 ? (
              <ul className="mt-1.5 space-y-1 text-xs leading-relaxed text-[#575652]">
                {portfolio_risks.slice(0, 2).map((risk, idx) => (
                  <li key={idx} className="flex items-start gap-1.5">
                    <span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-amber-600" />
                    <span>{risk}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="mt-1.5 text-xs leading-relaxed text-[#575652]">
                Viral distribution spikes or dips can move individual posts
                outside the 80% calibrated CQR interval (
                {formatViewsCompact(summary.total_views_low)}&ndash;
                {formatViewsCompact(summary.total_views_high)}).
              </p>
            )}
          </div>
        </div>

        {/* Inter-Agent Conflict Settlement Callout */}
        {conflicts_overview.length > 0 && (
          <div className="border-t border-[#E5E5E0] bg-amber-50/45 px-4 py-3 sm:px-5">
            <button
              type="button"
              onClick={() => setConflictsOpen((open) => !open)}
              className="flex w-full items-center justify-between gap-2 text-left"
            >
              <span className="inline-flex items-center gap-2 text-xs font-semibold text-[#141413]">
                <AlertTriangle
                  className="h-3.5 w-3.5 shrink-0 text-amber-700"
                  strokeWidth={1.75}
                />
                How Agents Settled Disagreements ({conflicts_overview.length})
              </span>
              {conflictsOpen ? (
                <ChevronDown
                  className="h-3.5 w-3.5 text-[#575652]"
                  strokeWidth={1.75}
                />
              ) : (
                <ChevronRight
                  className="h-3.5 w-3.5 text-[#575652]"
                  strokeWidth={1.75}
                />
              )}
            </button>

            {conflictsOpen && (
              <ul className="mt-2 space-y-1.5 pl-5 text-xs leading-relaxed text-[#575652]">
                {conflicts_overview.map((item, idx) => (
                  <li key={idx} className="list-disc">
                    {item}
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}

        {/* Pricing Transparency Footer */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#E5E5E0] bg-[#F7F7F5]/60 px-4 py-2 text-[11px] text-[#8A8882] sm:px-5">
          <span>{summary.pricing_disclosure}</span>
          {onOpenValidation && (
            <button
              type="button"
              onClick={onOpenValidation}
              className="shrink-0 font-medium text-[#575652] underline decoration-[#D4D4CD] underline-offset-2 transition hover:text-[#141413]"
            >
              View 4-check validation
            </button>
          )}
        </div>
      </div>
    </section>
  );
}
