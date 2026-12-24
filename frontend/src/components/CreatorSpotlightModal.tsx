"use client";

/**
 * Module Purpose:
 *   Accessible modal dialog surfacing the full 3-agent evaluation, explicit
 *   conflict policies, and comparison verdict for a single anonymized creator
 *   — whether already booked or outside the active plan.
 *
 * Layer:
 *   Frontend UI Component — Creator Deep-Dive Modal
 *
 * Inputs & Outputs:
 *   Inputs:
 *     - spotlight: CreatorSpotlight payload from GET /creators/{query} or pushback
 *     - onClose: dismisses the modal (Escape key, backdrop click, or X button)
 *     - onLockIntoPlan / onExcludeFromPlan: direct MILP re-optimization actions
 *   Outputs:
 *     - Emits lock/exclude commands or dismisses cleanly.
 *
 * Key Design Decisions / Guardrails:
 *   1. Neutral Ethical Framing: Explicitly reminds reviewers that Campaign
 *      Auditor notes are statistical checks for human verification.
 *   2. Keyboard Accessible: Closes on Escape without leaking global listeners.
 */

import { useEffect } from "react";
import {
  AlertTriangle,
  Ban,
  CheckCircle2,
  Lock,
  Minus,
  ShieldAlert,
  ShieldCheck,
  TrendingDown,
  TrendingUp,
  X,
} from "lucide-react";

import {
  formatInr,
  formatNiche,
  formatSignedPercent,
  formatViewsCompact,
} from "@/lib/format";
import type { CreatorSpotlight } from "@/types/api";

/** Props accepted by CreatorSpotlightModal. */
export interface CreatorSpotlightModalProps {
  spotlight: CreatorSpotlight | null;
  onClose: () => void;
  onLockIntoPlan: (displayHandle: string) => void;
  onExcludeFromPlan: (displayHandle: string) => void;
  isBusy?: boolean;
}

/**
 * Renders a 3-agent spotlight overlay for one creator.
 */
export function CreatorSpotlightModal({
  spotlight,
  onClose,
  onLockIntoPlan,
  onExcludeFromPlan,
  isBusy = false,
}: CreatorSpotlightModalProps) {
  // Support Escape key dismissal whenever the spotlight modal is open
  useEffect(() => {
    if (!spotlight) {
      return;
    }
    const handleKeyDown = (event: globalThis.KeyboardEvent): void => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [spotlight, onClose]);

  if (!spotlight) {
    return null;
  }

  const {
    trend_signal: trend,
    intel_signal: intel,
    auditor_signal: auditor,
    conflicts,
  } = spotlight;

  const isVerified = auditor.audit_status === "Verified Consistent";

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Creator Spotlight: ${spotlight.display_handle}`}
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        className="max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-2xl border border-slate-200 bg-white shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Modal Header */}
        <div className="flex items-start justify-between gap-3 border-b border-slate-100 px-5 py-4">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-lg font-bold text-slate-900">
                {spotlight.display_handle}
              </h2>
              <span className="rounded-md bg-slate-100 px-2 py-0.5 text-xs font-medium text-slate-600">
                {spotlight.creator_id}
              </span>
              {spotlight.is_in_current_plan ? (
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-semibold text-emerald-700 ring-1 ring-emerald-200">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  In Plan ({spotlight.posts_in_current_plan} post
                  {spotlight.posts_in_current_plan > 1 ? "s" : ""})
                </span>
              ) : (
                <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-semibold text-slate-600">
                  Not in Current Plan
                </span>
              )}
            </div>
            <p className="mt-1 text-xs text-slate-500">
              {formatNiche(spotlight.niche)} &bull; {spotlight.creator_tier}{" "}
              &bull; {spotlight.dominant_format} &bull; Simulated Rate:{" "}
              <strong className="text-slate-800">
                {formatInr(spotlight.price_per_post_inr)} / post
              </strong>
            </p>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close creator spotlight"
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-100 hover:text-slate-700"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Body */}
        <div className="space-y-4 px-5 py-4 text-xs">
          {/* Comparison Verdict */}
          <div className="rounded-xl border border-blue-200 bg-blue-50/70 p-3.5 text-blue-950">
            <div className="text-[11px] font-semibold uppercase tracking-wide text-blue-700">
              Optimizer Standing &amp; Trade-Off Verdict
            </div>
            <p className="mt-1 leading-relaxed">
              {spotlight.comparison_verdict}
            </p>
          </div>

          {/* 3-Agent Breakdown Cards */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            {/* Trend Scout */}
            <div className="rounded-xl border border-slate-200 p-3">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                  Trend Scout
                </span>
                <span className="inline-flex items-center gap-1 font-semibold text-slate-800">
                  {trend.status === "Rising" && (
                    <TrendingUp className="h-3.5 w-3.5 text-emerald-600" />
                  )}
                  {trend.status === "Declining" && (
                    <TrendingDown className="h-3.5 w-3.5 text-rose-600" />
                  )}
                  {(trend.status === "Peaking" ||
                    trend.status === "Stable") && (
                    <Minus className="h-3.5 w-3.5 text-amber-600" />
                  )}
                  {trend.status}
                </span>
              </div>
              <p className="mt-1.5 font-semibold text-slate-900">
                {trend.topic_label}
              </p>
              <p className="mt-1 text-[11px] text-slate-600">
                4-wk forecast: {formatSignedPercent(trend.forecast_growth_pct)}{" "}
                ({trend.trend_multiplier.toFixed(2)}x)
              </p>
              <p className="mt-1.5 text-[11px] text-slate-500">
                {trend.rationale}
              </p>
            </div>

            {/* Influencer Intel */}
            <div className="rounded-xl border border-slate-200 p-3">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                  Influencer Intel
                </span>
                <span className="font-semibold text-blue-700">
                  {intel.confidence_label}
                </span>
              </div>
              <p className="mt-1.5 font-semibold text-slate-900">
                {formatViewsCompact(intel.pred_views_med)} median / post
              </p>
              <p className="mt-1 text-[11px] text-slate-600">
                80% CQR: {formatViewsCompact(intel.pred_views_low)} &ndash;{" "}
                {formatViewsCompact(intel.pred_views_high)}
              </p>
              <p className="mt-1 text-[11px] text-slate-600">
                Lift vs. usual:{" "}
                <strong>
                  {formatSignedPercent(intel.expected_lift_vs_usual_pct)}
                </strong>
              </p>
              <p className="mt-1.5 text-[11px] text-slate-500">
                {intel.uncertainty_note}
              </p>
            </div>

            {/* Campaign Auditor */}
            <div className="rounded-xl border border-slate-200 p-3">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                  Campaign Auditor
                </span>
                <span
                  className={`inline-flex items-center gap-1 font-semibold ${
                    isVerified ? "text-emerald-700" : "text-amber-700"
                  }`}
                >
                  {isVerified ? (
                    <ShieldCheck className="h-3.5 w-3.5" />
                  ) : (
                    <ShieldAlert className="h-3.5 w-3.5" />
                  )}
                  {auditor.audit_status}
                </span>
              </div>
              <p className="mt-1.5 font-semibold text-slate-900">
                Brand Fit {auditor.brand_fit_score.toFixed(0)}/100
              </p>
              <p className="mt-1 text-[11px] text-slate-600">
                Trust {auditor.trust_score.toFixed(0)}/100 &bull; Haircut{" "}
                {auditor.audit_haircut.toFixed(2)}x
              </p>
              <p className="mt-1 text-[11px] text-slate-600">
                Safety: {auditor.brand_safety_status}
              </p>
              <p className="mt-1.5 text-[11px] text-slate-500">
                {auditor.verification_notes[0]}
              </p>
            </div>
          </div>

          {/* Explicit Agent Conflicts */}
          {conflicts.length > 0 && (
            <div className="space-y-2">
              <h3 className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                Inter-Agent Conflicts &amp; Policy Caps
              </h3>
              {conflicts.map((conflict) => (
                <div
                  key={`${spotlight.creator_id}-${conflict.conflict_type}`}
                  className="rounded-xl border border-amber-200 bg-amber-50/70 p-3 text-amber-950"
                >
                  <div className="flex items-center gap-1.5 font-semibold">
                    <AlertTriangle className="h-3.5 w-3.5" />
                    <span>{conflict.agents_involved.join(" vs. ")}</span>
                  </div>
                  <p className="mt-1">{conflict.summary}</p>
                  <p className="mt-1 font-semibold">
                    Policy: {conflict.resolution_policy}
                  </p>
                </div>
              ))}
            </div>
          )}

          {/* Ethical Verification Reminder */}
          <p className="rounded-xl bg-slate-50 px-3 py-2 text-[11px] text-slate-500">
            Note: Creator identities are anonymized, INR rates are
            deterministically simulated from pre-cutoff views, and Campaign
            Auditor notes indicate statistical patterns to verify rather than
            accusations.
          </p>
        </div>

        {/* Footer Actions */}
        <div className="flex flex-wrap items-center justify-end gap-2 border-t border-slate-100 px-5 py-3.5">
          <button
            type="button"
            onClick={onClose}
            className="rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
          >
            Close
          </button>

          {spotlight.is_in_current_plan ? (
            <button
              type="button"
              disabled={isBusy}
              onClick={() => {
                onExcludeFromPlan(spotlight.display_handle);
                onClose();
              }}
              className="inline-flex items-center gap-1.5 rounded-xl bg-rose-600 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-rose-700 disabled:opacity-50"
            >
              <Ban className="h-3.5 w-3.5" />
              Exclude from Plan
            </button>
          ) : (
            <button
              type="button"
              disabled={isBusy}
              onClick={() => {
                onLockIntoPlan(spotlight.display_handle);
                onClose();
              }}
              className="inline-flex items-center gap-1.5 rounded-xl bg-blue-600 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-blue-700 disabled:opacity-50"
            >
              <Lock className="h-3.5 w-3.5" />
              Lock into Plan &amp; Re-Optimize
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
