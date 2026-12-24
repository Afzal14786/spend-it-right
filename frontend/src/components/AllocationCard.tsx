"use client";

/**
 * Module Purpose:
 *   Displays a single booked creator inside the campaign spending plan with
 *   unified evidence from all three specialist ML agents (Trend Scout,
 *   Influencer Intel 80% CQR interval, Campaign Auditor), explicit inter-agent
 *   conflict resolution badges, and one-click Inspect / Exclude actions.
 *
 * Layer:
 *   Frontend UI Component — Creator Allocation Decision Card (Phase 5.2)
 *
 * Inputs & Outputs:
 *   Inputs:
 *     - allocation: CreatorAllocationCard payload from the HiGHS MILP solver
 *     - maxPlanHighViews: largest high-bound reach across booked creators for
 *       log-proportional visual bar scaling
 *     - onInspectCreator / onExcludeCreator: interactive decision callbacks
 *   Outputs:
 *     - Interactive creator card emitting inspect or exclude actions.
 *
 * Key Design Decisions / Guardrails:
 *   1. Log-Scaled 80% Uncertainty Bar: Because YouTube views span orders of
 *      magnitude, scaling markers via log1p prevents viral upper tails from
 *      crushing the low and median points into an unreadable sliver.
 *   2. Explicit Conflict Visibility: Never hides inter-agent disagreements;
 *      renders severity-coded resolution banners directly on the creator card.
 *   3. Neutral Audit Framing: Displays Campaign Auditor flags as verification
 *      checks rather than accusations of inauthentic behavior.
 */

import { useState } from "react";
import {
  AlertTriangle,
  Ban,
  ChevronDown,
  ChevronUp,
  Eye,
  Minus,
  ShieldAlert,
  ShieldCheck,
  TrendingDown,
  TrendingUp,
} from "lucide-react";

import {
  formatInr,
  formatNiche,
  formatSignedPercent,
  formatViewsCompact,
} from "@/lib/format";
import type {
  AgentConflictDetail,
  CreatorAllocationCard as CreatorAllocationItem,
} from "@/types/api";

/** Props accepted by AllocationCard. */
export interface AllocationCardProps {
  allocation: CreatorAllocationItem;
  maxPlanHighViews: number;
  onInspectCreator: (displayHandle: string) => void;
  onExcludeCreator: (displayHandle: string) => void;
  isBusy?: boolean;
}

/** Return badge colors and icon for Trend Scout status. */
function getTrendBadgeStyle(status: string): {
  classes: string;
  icon: "up" | "down" | "flat";
} {
  if (status === "Rising") {
    return {
      classes: "bg-emerald-50 text-emerald-700 ring-emerald-200",
      icon: "up",
    };
  }
  if (status === "Peaking") {
    return {
      classes: "bg-amber-50 text-amber-800 ring-amber-200",
      icon: "flat",
    };
  }
  if (status === "Declining") {
    return {
      classes: "bg-rose-50 text-rose-700 ring-rose-200",
      icon: "down",
    };
  }
  return {
    classes: "bg-slate-100 text-slate-700 ring-slate-200",
    icon: "flat",
  };
}

/** Return badge colors for Campaign Auditor verification status. */
function getAuditBadgeClasses(auditStatus: string): string {
  if (auditStatus === "Verified Consistent") {
    return "bg-emerald-50 text-emerald-700 ring-emerald-200";
  }
  if (auditStatus === "Verify Closely") {
    return "bg-rose-50 text-rose-700 ring-rose-200";
  }
  return "bg-amber-50 text-amber-800 ring-amber-200";
}

/** Return styling classes for an explicit inter-agent conflict alert box. */
function getConflictSeverityClasses(
  severity: AgentConflictDetail["severity"],
): string {
  if (severity === "critical") {
    return "border-rose-200 bg-rose-50/70 text-rose-900";
  }
  if (severity === "warning") {
    return "border-amber-200 bg-amber-50/70 text-amber-900";
  }
  return "border-sky-200 bg-sky-50/70 text-sky-900";
}

/**
 * Compute log-scaled horizontal percentages (0..100) for the 80% CQR reach bar
 * so low, median, and high markers remain legible across heavy-tailed creators.
 */
function computeReachBarGeometry(
  low: number,
  med: number,
  high: number,
  maxHigh: number,
): { lowPct: number; medPct: number; highPct: number } {
  const safeMax = Math.max(Math.log1p(Math.max(maxHigh, high, 1000)), 1);
  const rawLow = (Math.log1p(Math.max(low, 1)) / safeMax) * 100;
  const rawMed = (Math.log1p(Math.max(med, 1)) / safeMax) * 100;
  const rawHigh = (Math.log1p(Math.max(high, 1)) / safeMax) * 100;

  const lowPct = Math.min(92, Math.max(2, rawLow));
  const highPct = Math.min(99, Math.max(lowPct + 4, rawHigh));
  const medPct = Math.min(highPct - 1, Math.max(lowPct + 1, rawMed));
  return { lowPct, medPct, highPct };
}

/**
 * Renders a unified 3-agent decision card for one creator in the active plan.
 */
export function AllocationCard({
  allocation,
  maxPlanHighViews,
  onInspectCreator,
  onExcludeCreator,
  isBusy = false,
}: AllocationCardProps) {
  const [showDetails, setShowDetails] = useState<boolean>(false);

  const {
    trend_signal: trend,
    intel_signal: intel,
    auditor_signal: auditor,
    conflicts,
  } = allocation;

  const trendStyle = getTrendBadgeStyle(trend.status);
  const auditClasses = getAuditBadgeClasses(auditor.audit_status);
  const { lowPct, medPct, highPct } = computeReachBarGeometry(
    allocation.expected_views_low,
    allocation.expected_views_med,
    allocation.expected_views_high,
    maxPlanHighViews,
  );

  return (
    <article className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm transition hover:border-slate-300">
      {/* Header Row: Identity, Role, Spend & Quick Actions */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-base font-bold text-slate-900">
              {allocation.display_handle}
            </h3>
            <span className="rounded-full bg-blue-50 px-2.5 py-0.5 text-[11px] font-semibold text-blue-700 ring-1 ring-blue-200">
              {allocation.role_label}
            </span>
            <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
              {formatNiche(allocation.niche)} &bull; {allocation.creator_tier}
            </span>
          </div>
          <p className="text-xs text-slate-600">{allocation.why_selected}</p>
        </div>

        {/* Simulated Spend & Post Allocation Summary */}
        <div className="flex shrink-0 items-center justify-between gap-4 rounded-xl border border-slate-100 bg-slate-50 px-3.5 py-2 sm:flex-col sm:items-end sm:gap-0.5">
          <div className="flex items-baseline gap-1.5">
            <span className="text-lg font-bold text-slate-900">
              {formatInr(allocation.total_spend_inr)}
            </span>
            <span className="text-[11px] font-medium text-slate-500">
              ({allocation.budget_share_pct.toFixed(1)}%)
            </span>
          </div>
          <div className="text-[11px] text-slate-500">
            {allocation.posts_booked} post
            {allocation.posts_booked > 1 ? "s" : ""} &times;{" "}
            {formatInr(allocation.price_per_post_inr)} sim. &bull; ₹
            {allocation.effective_cpv_1k_inr.toFixed(0)}/1K
          </div>
        </div>
      </div>

      {/* Calibrated 80% CQR Reach Interval Bar */}
      <div className="mt-3.5 rounded-xl border border-slate-100 bg-slate-50/70 p-3">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-semibold text-slate-700">
            Expected Campaign Reach (80% CQR Band)
          </span>
          <span className="font-semibold text-slate-900">
            {formatViewsCompact(allocation.expected_views_low)} &ndash;{" "}
            <span className="text-blue-700">
              {formatViewsCompact(allocation.expected_views_med)} med
            </span>{" "}
            &ndash; {formatViewsCompact(allocation.expected_views_high)}
          </span>
        </div>

        <div className="relative mt-2.5 h-2.5 w-full rounded-full bg-slate-200/80">
          {/* Shaded 10th-to-90th percentile calibrated reach band */}
          <div
            className="absolute top-0 h-full rounded-full bg-blue-500/30 ring-1 ring-blue-400/50"
            style={{
              left: `${lowPct}%`,
              width: `${Math.max(4, highPct - lowPct)}%`,
            }}
          />
          {/* Median point marker */}
          <div
            className="absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white bg-blue-600 shadow"
            style={{ left: `${medPct}%` }}
            title={`Median expected reach: ${formatViewsCompact(allocation.expected_views_med)}`}
          />
        </div>

        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500">
          <span>
            Confidence:{" "}
            <strong className="text-slate-700">{intel.confidence_label}</strong>{" "}
            &mdash; {intel.uncertainty_note}
          </span>
          <span>
            Lift vs. usual:{" "}
            <strong
              className={
                intel.expected_lift_vs_usual_pct >= 0
                  ? "text-emerald-700"
                  : "text-rose-700"
              }
            >
              {formatSignedPercent(intel.expected_lift_vs_usual_pct)}
            </strong>
          </span>
        </div>
      </div>

      {/* 3-Agent Evidence Grid */}
      <div className="mt-3 grid grid-cols-1 gap-2.5 md:grid-cols-3">
        {/* Agent 1: Trend Scout */}
        <div className="rounded-xl border border-slate-100 p-2.5">
          <div className="flex items-center justify-between gap-1">
            <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">
              Trend Scout
            </span>
            <span
              className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-semibold ring-1 ${trendStyle.classes}`}
            >
              {trendStyle.icon === "up" && <TrendingUp className="h-3 w-3" />}
              {trendStyle.icon === "down" && (
                <TrendingDown className="h-3 w-3" />
              )}
              {trendStyle.icon === "flat" && <Minus className="h-3 w-3" />}
              {trend.status}
            </span>
          </div>
          <p
            className="mt-1 truncate text-xs font-semibold text-slate-800"
            title={trend.topic_label}
          >
            {trend.topic_label}
          </p>
          <p className="mt-0.5 text-[11px] text-slate-500">
            4-wk forecast {formatSignedPercent(trend.forecast_growth_pct)} (
            {trend.trend_multiplier.toFixed(2)}x)
          </p>
        </div>

        {/* Agent 2: Influencer Intel */}
        <div className="rounded-xl border border-slate-100 p-2.5">
          <div className="flex items-center justify-between gap-1">
            <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">
              Influencer Intel
            </span>
            <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-semibold text-slate-700">
              {allocation.dominant_format}
            </span>
          </div>
          <p className="mt-1 text-xs font-semibold text-slate-800">
            {formatViewsCompact(intel.pred_views_med)} / post predicted
          </p>
          <p className="mt-0.5 text-[11px] text-slate-500">
            Usual med: {formatViewsCompact(intel.baseline_median_views)} &bull;{" "}
            {intel.topic_sample_count} topic posts
          </p>
        </div>

        {/* Agent 3: Campaign Auditor */}
        <div className="rounded-xl border border-slate-100 p-2.5">
          <div className="flex items-center justify-between gap-1">
            <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">
              Campaign Auditor
            </span>
            <span
              className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-semibold ring-1 ${auditClasses}`}
            >
              {auditor.audit_status === "Verified Consistent" ? (
                <ShieldCheck className="h-3 w-3" />
              ) : (
                <ShieldAlert className="h-3 w-3" />
              )}
              {auditor.audit_status}
            </span>
          </div>
          <p className="mt-1 text-xs font-semibold text-slate-800">
            Brand Fit {auditor.brand_fit_score.toFixed(0)}/100 &bull; Trust{" "}
            {auditor.trust_score.toFixed(0)}/100
          </p>
          <p
            className="mt-0.5 truncate text-[11px] text-slate-500"
            title={auditor.verification_notes[0]}
          >
            {auditor.verification_notes[0]}
          </p>
        </div>
      </div>

      {/* Explicit Inter-Agent Conflict Resolution Badges */}
      {conflicts.length > 0 && (
        <div className="mt-3 space-y-2">
          {conflicts.map((conflict) => (
            <div
              key={`${allocation.creator_id}-${conflict.conflict_type}`}
              className={`rounded-xl border px-3 py-2 text-xs ${getConflictSeverityClasses(conflict.severity)}`}
            >
              <div className="flex flex-wrap items-center gap-1.5 font-semibold">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                <span>
                  Agent Conflict ({conflict.agents_involved.join(" vs. ")})
                </span>
              </div>
              <p className="mt-0.5 text-[11px] opacity-90">
                {conflict.summary}
              </p>
              <p className="mt-1 text-[11px] font-semibold">
                Resolution: {conflict.resolution_policy}
              </p>
            </div>
          ))}
        </div>
      )}

      {/* Expandable Evidence Details & Action Bar */}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2.5">
        <button
          type="button"
          onClick={() => setShowDetails((prev) => !prev)}
          className="inline-flex items-center gap-1 text-xs font-medium text-slate-500 transition hover:text-slate-800"
        >
          {showDetails ? (
            <>
              <ChevronUp className="h-3.5 w-3.5" />
              Hide agent notes
            </>
          ) : (
            <>
              <ChevronDown className="h-3.5 w-3.5" />
              Show full agent notes
            </>
          )}
        </button>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={isBusy}
            onClick={() => onInspectCreator(allocation.display_handle)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 transition hover:border-blue-300 hover:text-blue-700 disabled:opacity-50"
          >
            <Eye className="h-3.5 w-3.5" />
            Inspect
          </button>
          <button
            type="button"
            disabled={isBusy}
            onClick={() => onExcludeCreator(allocation.display_handle)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50/50 px-2.5 py-1.5 text-xs font-semibold text-rose-700 transition hover:bg-rose-100 disabled:opacity-50"
          >
            <Ban className="h-3.5 w-3.5" />
            Exclude
          </button>
        </div>
      </div>

      {showDetails && (
        <div className="mt-2.5 space-y-2 rounded-xl bg-slate-50 p-3 text-xs text-slate-600">
          <p>
            <strong className="text-slate-800">Trend Rationale:</strong>{" "}
            {trend.rationale}
          </p>
          <div>
            <strong className="text-slate-800">Verification Checks:</strong>
            <ul className="mt-0.5 list-disc pl-5">
              {auditor.verification_notes.map((note) => (
                <li key={note}>{note}</li>
              ))}
            </ul>
          </div>
          {auditor.style_tags.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
              <strong className="text-slate-800">Style Tags:</strong>
              {auditor.style_tags.map((tag) => (
                <span
                  key={tag}
                  className="rounded-md bg-white px-2 py-0.5 text-[11px] font-medium text-slate-600 ring-1 ring-slate-200"
                >
                  {tag.replaceAll("_", " ")}
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </article>
  );
}
