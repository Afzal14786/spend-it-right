"use client";

/**
 * Module Purpose:
 *   Colleague-first creator recommendation card for an allocated creator.
 *   Leads with a plain-English verdict ("why_selected" + uncertainty note),
 *   a log-scaled 80% CQR reach range bar, quiet 6px status dots, and any
 *   settled inter-agent conflict cap. Full 3-agent telemetry stays neatly
 *   tucked inside an expandable drawer so managers see one clear answer first.
 *
 * Layer:
 *   Frontend UI Component — Creator Recommendation Card
 */

import { useState } from "react";
import {
  AlertTriangle,
  ArrowUpRight,
  ChevronDown,
  ChevronRight,
  Pin,
  X,
} from "lucide-react";

import { formatInr, formatNiche, formatViewsCompact } from "@/lib/format";
import type { CreatorAllocationCard } from "@/types/api";

/** Props accepted by AllocationCard. */
export interface AllocationCardProps {
  allocation: CreatorAllocationCard;
  maxPlanHighViews?: number;
  isLocked?: boolean;
  onInspectCreator: (displayHandle: string) => void;
  onExcludeCreator: (displayHandle: string) => void;
  isBusy?: boolean;
}

/** Map a positive view count onto a [0, 100] log-scaled horizontal axis. */
function toLogPercent(value: number, maxScale: number): number {
  const safeMax = Math.max(maxScale, 10);
  const safeVal = Math.max(value, 1);
  const ratio = Math.log10(safeVal + 1) / Math.log10(safeMax + 1);
  return Math.max(0, Math.min(100, ratio * 100));
}

/** Quiet 6px status dot color for Trend Scout status. */
function getTrendDotClass(status: string): string {
  if (status === "Rising") return "bg-emerald-600";
  if (status === "Declining") return "bg-rose-600";
  if (status === "Peaking") return "bg-amber-600";
  return "bg-[#8A8882]";
}

/** Quiet 6px status dot color for Influencer Intel confidence. */
function getConfidenceDotClass(label: string): string {
  if (label === "High") return "bg-teal-700";
  if (label === "Moderate") return "bg-[#575652]";
  return "bg-amber-600";
}

/** Format content format cleanly for inline metadata. */
function formatContentType(raw: string): string {
  if (raw === "short") return "Shorts";
  if (raw === "long_form") return "Long-form";
  return raw;
}

/**
 * Renders a single creator recommendation card with collapsible 3-agent telemetry.
 */
export function AllocationCard({
  allocation,
  maxPlanHighViews,
  isLocked = false,
  onInspectCreator,
  onExcludeCreator,
  isBusy = false,
}: AllocationCardProps) {
  const [showEvidence, setShowEvidence] = useState<boolean>(false);

  const { trend_signal, intel_signal, auditor_signal, conflicts } = allocation;
  const isVerified = auditor_signal.audit_status === "Verified Consistent";

  // Compute log-scaled 80% CQR interval geometry
  const scaleCeiling = Math.max(
    maxPlanHighViews ?? allocation.expected_views_high * 1.15,
    allocation.expected_views_high,
    1_000,
  );
  const lowPct = toLogPercent(allocation.expected_views_low, scaleCeiling);
  const medPct = toLogPercent(allocation.expected_views_med, scaleCeiling);
  const highPct = toLogPercent(allocation.expected_views_high, scaleCeiling);
  const bandWidthPct = Math.max(highPct - lowPct, 4);

  const liftPrefix = intel_signal.expected_lift_vs_usual_pct > 0 ? "+" : "";
  const growthPrefix = trend_signal.forecast_growth_pct > 0 ? "+" : "";

  return (
    <article className="rounded-xl border border-[#E5E5E0] bg-white transition hover:border-[#D4D4CD]">
      <div className="space-y-3.5 p-4 sm:p-5">
        {/* Header Row: Creator Identity + Spend Summary */}
        <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => onInspectCreator(allocation.display_handle)}
                className="truncate text-[15px] font-semibold tracking-tight text-[#141413] transition hover:text-teal-700"
              >
                {allocation.display_handle}
              </button>
              <span className="rounded-md bg-[#F1F1EE] px-2 py-0.5 text-[11px] font-medium text-[#575652]">
                {allocation.role_label}
              </span>
              {isLocked && (
                <span className="inline-flex items-center gap-1 rounded-md border border-teal-700/25 bg-teal-50/70 px-1.5 py-0.5 text-[11px] font-medium text-teal-800">
                  <Pin className="h-3 w-3" strokeWidth={1.75} />
                  Locked
                </span>
              )}
            </div>
            <p className="mt-0.5 text-xs text-[#8A8882]">
              {formatNiche(allocation.niche)} &middot; {allocation.creator_tier}{" "}
              &middot; {formatContentType(allocation.dominant_format)}
            </p>
          </div>

          <div className="flex items-baseline justify-between border-t border-[#E5E5E0] pt-2 sm:block sm:shrink-0 sm:border-t-0 sm:pt-0 sm:text-right">
            <div className="num-tabular font-mono text-sm font-semibold text-[#141413]">
              {allocation.posts_booked}{" "}
              {allocation.posts_booked === 1 ? "post" : "posts"} &middot;{" "}
              {formatInr(allocation.total_spend_inr)}
            </div>
            <div className="num-tabular mt-0.5 font-mono text-[11px] text-[#8A8882]">
              {allocation.budget_share_pct.toFixed(1)}% share &middot; ₹
              {allocation.effective_cpv_1k_inr.toFixed(0)}/1K
              {allocation.is_price_simulated ? " (sim)" : ""}
            </div>
          </div>
        </div>

        {/* Colleague-Style Plain-English Recommendation */}
        <div className="border-l-2 border-[#E5E5E0] pl-3">
          <p className="text-[13px] leading-relaxed text-[#141413]">
            {allocation.why_selected}
          </p>
          <p className="mt-1 text-xs leading-relaxed text-[#575652]">
            {intel_signal.uncertainty_note}
          </p>
        </div>

        {/* Minimalist 80% Calibrated Reach Range Bar */}
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs">
            <span className="text-[11px] font-medium uppercase tracking-wider text-[#8A8882]">
              80% Calibrated Reach ({allocation.posts_booked}{" "}
              {allocation.posts_booked === 1 ? "post" : "posts"})
            </span>
            <span className="num-tabular font-mono text-xs text-[#141413]">
              <strong className="font-semibold text-teal-700">
                {formatViewsCompact(allocation.expected_views_med)}
              </strong>{" "}
              <span className="text-[#8A8882]">
                ({formatViewsCompact(allocation.expected_views_low)}&ndash;
                {formatViewsCompact(allocation.expected_views_high)})
              </span>
            </span>
          </div>

          <div
            className="relative h-2 w-full overflow-hidden rounded-full bg-[#F1F1EE]"
            aria-label={`80% calibrated reach from ${formatViewsCompact(allocation.expected_views_low)} to ${formatViewsCompact(allocation.expected_views_high)} with median ${formatViewsCompact(allocation.expected_views_med)}`}
          >
            {/* 80% Interval Band */}
            <div
              className="absolute top-0 h-full rounded-full bg-teal-700/25 ring-1 ring-inset ring-teal-700/35"
              style={{
                left: `${lowPct}%`,
                width: `${Math.min(bandWidthPct, 100 - lowPct)}%`,
              }}
            />
            {/* Median Marker Pip */}
            <div
              className="absolute top-0 h-full w-1 -translate-x-1/2 rounded-full bg-[#141413]"
              style={{ left: `${medPct}%` }}
            />
          </div>
        </div>

        {/* Quiet Status Dot Row (No Pastel Pill Clutter) */}
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs text-[#575652]">
          <span className="inline-flex items-center gap-1.5">
            <span
              className={`h-1.5 w-1.5 rounded-full ${getTrendDotClass(trend_signal.status)}`}
            />
            <span>
              {trend_signal.status}{" "}
              <span className="num-tabular font-mono text-[11px] text-[#8A8882]">
                ({growthPrefix}
                {trend_signal.forecast_growth_pct.toFixed(0)}%)
              </span>
            </span>
          </span>

          <span className="inline-flex items-center gap-1.5">
            <span
              className={`h-1.5 w-1.5 rounded-full ${getConfidenceDotClass(intel_signal.confidence_label)}`}
            />
            <span>
              {intel_signal.confidence_label} conf{" "}
              <span className="num-tabular font-mono text-[11px] text-[#8A8882]">
                ({liftPrefix}
                {intel_signal.expected_lift_vs_usual_pct.toFixed(0)}% vs usual)
              </span>
            </span>
          </span>

          <span className="inline-flex items-center gap-1.5">
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                isVerified ? "bg-emerald-600" : "bg-amber-600"
              }`}
            />
            <span>
              {auditor_signal.audit_status} &middot;{" "}
              <span className="num-tabular font-mono text-[11px] text-[#8A8882]">
                Fit {auditor_signal.brand_fit_score.toFixed(0)}/100
              </span>
            </span>
          </span>
        </div>

        {/* Compact Settled Conflict Strip (Visible whenever agents disagreed) */}
        {conflicts.length > 0 && (
          <div className="rounded-lg border border-amber-700/20 bg-amber-50/50 px-3 py-2 text-xs text-[#575652]">
            <div className="flex items-start gap-2">
              <AlertTriangle
                className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-700"
                strokeWidth={1.75}
              />
              <div className="space-y-0.5 leading-snug">
                <span className="font-medium text-[#141413]">
                  Disagreement settled ({conflicts.length}):
                </span>{" "}
                {conflicts[0].resolution_policy}
              </div>
            </div>
          </div>
        )}

        {/* Footer Actions: Expand 3-Agent Evidence + Quiet Ghost Controls */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#E5E5E0] pt-3">
          <button
            type="button"
            onClick={() => setShowEvidence((prev) => !prev)}
            className="inline-flex h-7 items-center gap-1 rounded-md px-1.5 text-xs font-medium text-[#575652] transition hover:bg-[#F1F1EE] hover:text-[#141413]"
          >
            {showEvidence ? (
              <ChevronDown className="h-3.5 w-3.5" strokeWidth={1.75} />
            ) : (
              <ChevronRight className="h-3.5 w-3.5" strokeWidth={1.75} />
            )}
            3-Agent Evidence
            {conflicts.length > 0 && (
              <span className="num-tabular ml-0.5 font-mono text-[11px] text-amber-700">
                ({conflicts.length} cap{conflicts.length === 1 ? "" : "s"})
              </span>
            )}
          </button>

          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={isBusy}
              onClick={() => onInspectCreator(allocation.display_handle)}
              className="inline-flex h-7 items-center gap-1 rounded-md px-2 text-xs font-medium text-[#575652] transition hover:bg-[#F1F1EE] hover:text-[#141413] disabled:opacity-50"
            >
              Inspect
              <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={1.75} />
            </button>
            <button
              type="button"
              disabled={isBusy}
              onClick={() => onExcludeCreator(allocation.display_handle)}
              className="inline-flex h-7 items-center gap-1 rounded-md px-2 text-xs font-medium text-[#575652] transition hover:bg-rose-50 hover:text-rose-700 disabled:opacity-50"
            >
              <X className="h-3.5 w-3.5" strokeWidth={1.75} />
              Remove
            </button>
          </div>
        </div>
      </div>

      {/* Collapsible 3-Agent Telemetry & Conflict Policy Breakdown */}
      {showEvidence && (
        <div className="border-t border-[#E5E5E0] bg-[#F7F7F5]/70">
          <div className="grid grid-cols-1 divide-y divide-[#E5E5E0] md:grid-cols-3 md:divide-x md:divide-y-0">
            {/* Agent 1: Trend Scout */}
            <div className="p-4">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[#575652]">
                Trend Scout
              </div>
              <div className="mt-1 text-xs font-medium text-[#141413]">
                {trend_signal.topic_label}
              </div>
              <p className="mt-1 text-xs leading-relaxed text-[#575652]">
                {trend_signal.rationale}
              </p>
              <div className="num-tabular mt-2 font-mono text-[11px] text-[#8A8882]">
                Multiplier: {trend_signal.trend_multiplier.toFixed(2)}x
              </div>
            </div>

            {/* Agent 2: Influencer Intel */}
            <div className="p-4">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[#575652]">
                Influencer Intel (CQR)
              </div>
              <div className="num-tabular mt-1 font-mono text-xs font-medium text-[#141413]">
                1-post med: {formatViewsCompact(intel_signal.pred_views_med)}
              </div>
              <p className="mt-1 text-xs leading-relaxed text-[#575652]">
                Usual pre-T0 median:{" "}
                <span className="num-tabular font-mono text-[#141413]">
                  {formatViewsCompact(intel_signal.baseline_median_views)}
                </span>{" "}
                &middot; Width ratio:{" "}
                <span className="num-tabular font-mono text-[#141413]">
                  {intel_signal.interval_width_ratio.toFixed(1)}x
                </span>
              </p>
              <div className="num-tabular mt-2 font-mono text-[11px] text-[#8A8882]">
                Samples: {intel_signal.topic_sample_count} topic /{" "}
                {intel_signal.format_sample_count} format
              </div>
            </div>

            {/* Agent 3: Campaign Auditor */}
            <div className="p-4">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[#575652]">
                Campaign Auditor
              </div>
              <div className="mt-1 text-xs font-medium text-[#141413]">
                {auditor_signal.audit_status} &middot;{" "}
                {auditor_signal.brand_safety_status}
              </div>
              <p className="mt-1 text-xs leading-relaxed text-[#575652]">
                {auditor_signal.verification_notes[0] ??
                  "Engagement consistency aligns with niche peer distribution."}
              </p>
              <div className="num-tabular mt-2 font-mono text-[11px] text-[#8A8882]">
                Trust {auditor_signal.trust_score.toFixed(0)}/100 &middot;
                Haircut {auditor_signal.audit_haircut.toFixed(2)}x
              </div>
            </div>
          </div>

          {conflicts.length > 0 && (
            <div className="space-y-2 border-t border-[#E5E5E0] px-4 py-3">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-amber-800">
                Conflict Resolution Details
              </div>
              {conflicts.map((conflict, idx) => (
                <div
                  key={`${conflict.conflict_type}-${idx}`}
                  className="text-xs leading-relaxed text-[#575652]"
                >
                  <span className="font-medium text-[#141413]">
                    {conflict.agents_involved.join(" vs. ")}:
                  </span>{" "}
                  {conflict.summary}{" "}
                  <span className="text-[#141413]">
                    Policy: {conflict.resolution_policy}
                  </span>{" "}
                  ({conflict.impact_note})
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </article>
  );
}
