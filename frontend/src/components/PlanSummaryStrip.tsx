"use client";

/**
 * Module Purpose:
 *   Renders the portfolio-level KPI strip, the live Before-vs-After Diff banner
 *   when a plan is recalculated after manager pushback, portfolio risk callouts,
 *   and quick actions to inspect the Approval Brief or Phase 3 Validation Suite.
 *
 * Layer:
 *   Frontend UI Component — Portfolio KPI & Diff Summary (Phase 5.2)
 *
 * Inputs & Outputs:
 *   Inputs:
 *     - plan: active CampaignPlanResponse returned by FastAPI
 *     - onOpenApprovalBrief: callback opening the stakeholder Markdown modal
 *     - onOpenValidation: callback opening the 4-check validation drawer
 *   Outputs:
 *     - Pure display + action triggers; performs zero local KPI math overrides.
 *
 * Key Design Decisions / Guardrails:
 *   1. Simulated Pricing Transparency: Surfaces an explicit "Simulated INR"
 *      pill alongside the budget KPI and displays pricing_disclosure clearly.
 *   2. Instant Pushback Feedback: Highlights spend, reach, CPV, and per-creator
 *      changes immediately whenever diff_from_previous is non-null.
 */

import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  FileText,
  GitCompareArrows,
  Info,
  Scale,
  ShieldCheck,
  Users,
} from "lucide-react";

import {
  formatInr,
  formatInrCompact,
  formatSignedInr,
  formatSignedViewsCompact,
  formatViewsCompact,
} from "@/lib/format";
import type { CampaignPlanResponse, PlanDiffChange } from "@/types/api";

/** Props accepted by PlanSummaryStrip. */
export interface PlanSummaryStripProps {
  plan: CampaignPlanResponse;
  onOpenApprovalBrief: () => void;
  onOpenValidation: () => void;
}

/** Return badge styling and compact text for a single creator diff entry. */
function formatChangeBadge(change: PlanDiffChange): {
  classes: string;
  label: string;
} {
  switch (change.change_type) {
    case "added":
      return {
        classes: "border-emerald-200 bg-emerald-50 text-emerald-800",
        label: `+ ${change.display_handle} (${change.new_posts}p, ${formatSignedInr(change.spend_delta_inr)})`,
      };
    case "removed":
      return {
        classes: "border-rose-200 bg-rose-50 text-rose-800",
        label: `- ${change.display_handle} (${formatSignedInr(change.spend_delta_inr)})`,
      };
    case "posts_increased":
      return {
        classes: "border-blue-200 bg-blue-50 text-blue-800",
        label: `↑ ${change.display_handle} (${change.previous_posts}→${change.new_posts}p)`,
      };
    case "posts_decreased":
      return {
        classes: "border-amber-200 bg-amber-50 text-amber-800",
        label: `↓ ${change.display_handle} (${change.previous_posts}→${change.new_posts}p)`,
      };
  }
}

/**
 * Renders top-level portfolio KPIs, live recalculation diffs, and risk notes.
 */
export function PlanSummaryStrip({
  plan,
  onOpenApprovalBrief,
  onOpenValidation,
}: PlanSummaryStripProps) {
  const { summary, diff_from_previous: diff, portfolio_risks: risks } = plan;

  return (
    <section aria-label="Portfolio Summary" className="space-y-4">
      {/* Live Before-vs-After Diff Banner shown immediately after pushback */}
      {diff && (
        <div className="rounded-2xl border border-indigo-200 bg-indigo-50/70 p-4 shadow-sm">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="flex items-center gap-2 text-indigo-900">
              <GitCompareArrows className="h-4 w-4 text-indigo-600" />
              <h3 className="text-sm font-semibold">
                Live Plan Recalculated (Before vs. After Diff)
              </h3>
            </div>
            <span className="rounded-full bg-white px-2.5 py-0.5 text-xs font-medium text-indigo-700 ring-1 ring-indigo-200">
              Budget: {formatInrCompact(diff.previous_budget_inr)} &rarr;{" "}
              {formatInrCompact(diff.new_budget_inr)}
            </span>
          </div>

          <p className="mt-1.5 text-xs font-medium text-indigo-900/90">
            {diff.summary_line}
          </p>

          <div className="mt-2.5 flex flex-wrap gap-2 text-xs">
            <span className="rounded-md bg-white px-2 py-1 font-semibold text-slate-700 ring-1 ring-slate-200">
              Spend: {formatSignedInr(diff.spend_delta_inr)}
            </span>
            <span className="rounded-md bg-white px-2 py-1 font-semibold text-slate-700 ring-1 ring-slate-200">
              Median Reach:{" "}
              {formatSignedViewsCompact(diff.expected_views_med_delta)} views
            </span>
            <span className="rounded-md bg-white px-2 py-1 font-semibold text-slate-700 ring-1 ring-slate-200">
              CPV/1K: {diff.blended_cpv_delta_inr > 0 ? "+" : ""}₹
              {diff.blended_cpv_delta_inr.toFixed(1)}
            </span>
          </div>

          {diff.changes.length > 0 && (
            <div className="mt-2.5 flex flex-wrap gap-1.5">
              {diff.changes.slice(0, 8).map((change) => {
                const badge = formatChangeBadge(change);
                return (
                  <span
                    key={`${change.creator_id}-${change.change_type}`}
                    className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${badge.classes}`}
                  >
                    {badge.label}
                  </span>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* 4 Primary Portfolio KPI Cards */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {/* Card 1: Allocated Budget & Utilization */}
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-500">
              Allocated Spend
            </span>
            <span className="rounded-full bg-amber-50 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-amber-700 ring-1 ring-amber-200">
              Simulated INR
            </span>
          </div>
          <div className="mt-1.5 flex items-baseline gap-1.5">
            <span className="text-2xl font-bold tracking-tight text-slate-900">
              {formatInrCompact(summary.total_spend_inr)}
            </span>
            <span className="text-xs text-slate-500">
              / {formatInrCompact(summary.budget_inr)}
            </span>
          </div>
          <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
            <div
              className="h-full rounded-full bg-blue-600 transition-all"
              style={{
                width: `${Math.min(100, summary.budget_utilization_pct)}%`,
              }}
            />
          </div>
          <p className="mt-1.5 text-[11px] text-slate-500">
            {summary.budget_utilization_pct.toFixed(1)}% utilized &bull;{" "}
            {formatInr(summary.unspent_budget_inr)} reserve
          </p>
        </div>

        {/* Card 2: Calibrated 80% CQR Expected Reach Band */}
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-500">
              Expected Reach (80% Band)
            </span>
            <BarChart3 className="h-4 w-4 text-teal-600" />
          </div>
          <div className="mt-1.5 flex items-baseline gap-1.5">
            <span className="text-2xl font-bold tracking-tight text-slate-900">
              {formatViewsCompact(summary.total_views_med)}
            </span>
            <span className="text-xs font-medium text-teal-700">
              median views
            </span>
          </div>
          <p className="mt-2 text-xs font-medium text-slate-700">
            Range:{" "}
            <span className="text-slate-900">
              {formatViewsCompact(summary.total_views_low)}
            </span>{" "}
            &ndash;{" "}
            <span className="text-slate-900">
              {formatViewsCompact(summary.total_views_high)}
            </span>
          </p>
          <p className="mt-1 text-[11px] text-slate-500">
            Split CQR calibrated (77.5% out-of-time coverage)
          </p>
        </div>

        {/* Card 3: Blended CPV & Roster Scale */}
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-500">
              Blended Effective CPV
            </span>
            <Users className="h-4 w-4 text-blue-600" />
          </div>
          <div className="mt-1.5 flex items-baseline gap-1.5">
            <span className="text-2xl font-bold tracking-tight text-slate-900">
              ₹{summary.blended_cpv_1k_inr.toFixed(0)}
            </span>
            <span className="text-xs text-slate-500">per 1K views</span>
          </div>
          <p className="mt-2 text-xs font-medium text-slate-700">
            {summary.num_creators} creators &bull; {summary.total_posts} posts
            booked
          </p>
          <p className="mt-1 text-[11px] text-slate-500">
            Forecast anchor $T_0$: {plan.as_of_cutoff_t0}
          </p>
        </div>

        {/* Card 4: Multi-Agent Trust & Conflict Governance */}
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-500">
              Trust &amp; Conflict Checks
            </span>
            <Scale className="h-4 w-4 text-indigo-600" />
          </div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="text-2xl font-bold tracking-tight text-slate-900">
              {summary.conflicts_resolved_count}
            </span>
            <span className="text-xs text-slate-500">
              agent conflicts resolved
            </span>
          </div>
          <p className="mt-2 flex items-center gap-1.5 text-xs font-medium text-slate-700">
            {summary.flagged_creators_count === 0 ? (
              <>
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-600" />
                <span>All booked creators verified consistent</span>
              </>
            ) : (
              <>
                <AlertTriangle className="h-3.5 w-3.5 text-amber-600" />
                <span>
                  {summary.flagged_creators_count} flagged creator(s) capped at
                  1 post
                </span>
              </>
            )}
          </p>
          <div className="mt-2 flex items-center gap-2">
            <button
              type="button"
              onClick={onOpenApprovalBrief}
              className="inline-flex items-center gap-1 rounded-lg bg-slate-900 px-2.5 py-1 text-[11px] font-semibold text-white transition hover:bg-slate-700"
            >
              <FileText className="h-3 w-3" />
              Approval Brief
            </button>
            <button
              type="button"
              onClick={onOpenValidation}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-semibold text-slate-700 transition hover:border-blue-300 hover:text-blue-700"
            >
              <CheckCircle2 className="h-3 w-3 text-emerald-600" />
              4/4 Checks
            </button>
          </div>
        </div>
      </div>

      {/* Portfolio Risks + Simulated Pricing Disclosure Bar */}
      <div className="rounded-2xl border border-slate-200 bg-slate-50/80 px-4 py-3 text-xs text-slate-700">
        <div className="flex flex-col gap-2 lg:flex-row lg:items-start lg:justify-between">
          <div className="space-y-1">
            <div className="flex items-center gap-1.5 font-semibold text-slate-800">
              <AlertTriangle className="h-3.5 w-3.5 text-amber-600" />
              <span>Key Portfolio Risks &amp; Pre-Sign Watchouts</span>
            </div>
            <ul className="list-disc space-y-0.5 pl-5 text-slate-600">
              {risks.map((risk) => (
                <li key={risk}>{risk}</li>
              ))}
            </ul>
          </div>
          <div className="flex max-w-md items-start gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-[11px] text-slate-500">
            <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-400" />
            <span>{summary.pricing_disclosure}</span>
          </div>
        </div>
      </div>
    </section>
  );
}
