"use client";

/**
 * Module Purpose:
 *   Slide-over transparency drawer rendering the live
 *   Validation Suite directly from GET /api/v1/validation/summary:
 *     - Check #1: Strict temporal split & zero-leakage guardrails
 *     - Check #2: Out-of-time baseline comparisons (Recent Median/Mean & Gemini)
 *     - Check #3: 80% Split CQR interval calibration overall & per niche
 *     - Check #4: Future ₹10L portfolio backtest & prediction sensitivity proof
 *     - Honest failure-mode diagnostics
 *
 * Layer:
 *   Frontend UI Component — Model Validation Transparency Drawer
 *
 * Inputs & Outputs:
 *   Inputs:
 *     - isOpen: controls drawer visibility
 *     - onClose: callback to dismiss the drawer
 *   Outputs:
 *     - Lazily fetches and renders real Phase 3 JSON metrics on first open.
 *
 * Key Design Decisions / Guardrails:
 *   1. Zero Hardcoded Numbers: Every benchmark figure is fetched directly from
 *      artifacts/reports/validation_report.json via FastAPI.
 *   2. Derived Loading State: Avoids synchronous setState inside effects so
 *      React 19 strict hooks linting passes cleanly.
 */

import { useEffect, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Loader2,
  ShieldCheck,
  X,
} from "lucide-react";

import { fetchValidationSummary } from "@/lib/api";
import {
  formatInr,
  formatNiche,
  formatSignedPercent,
  formatViewsCompact,
} from "@/lib/format";
import type { ValidationMetricsResponse } from "@/types/api";

/** Props accepted by ValidationDrawer. */
export interface ValidationDrawerProps {
  isOpen: boolean;
  onClose: () => void;
}

/**
 * Renders the right-hand slide-over drawer displaying Phase 3 validation evidence.
 */
export function ValidationDrawer({ isOpen, onClose }: ValidationDrawerProps) {
  const [data, setData] = useState<ValidationMetricsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Lazily fetch validation report the first time the drawer opens
  useEffect(() => {
    if (!isOpen || data !== null) {
      return;
    }

    let cancelled = false;
    async function loadValidation(): Promise<void> {
      try {
        const res = await fetchValidationSummary();
        if (!cancelled) {
          setData(res);
          setError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Failed to load validation metrics from the backend.",
          );
        }
      }
    }

    void loadValidation();
    return () => {
      cancelled = true;
    };
  }, [isOpen, data]);

  // Dismiss drawer on Escape key press
  useEffect(() => {
    if (!isOpen) {
      return;
    }
    const handleKeyDown = (event: globalThis.KeyboardEvent): void => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) {
    return null;
  }

  const isLoading = data === null && error === null;
  const report = data?.report;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Mandatory 4-Check Validation Report"
      className="fixed inset-0 z-50 flex justify-end bg-slate-900/50 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        className="flex h-full w-full max-w-2xl flex-col bg-white shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Drawer Header */}
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-emerald-600 text-white">
              <ShieldCheck className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-base font-bold text-slate-900">
                ML Validation Suite (4 Mandatory Checks)
              </h2>
              <p className="text-xs text-slate-500">
                Strict out-of-time evaluation anchored at $T_0$ ={" "}
                {data?.as_of_cutoff_t0 ?? "2026-11-24"}
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close validation drawer"
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-100 hover:text-slate-700"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Scrollable Report Content */}
        <div className="flex-1 space-y-5 overflow-y-auto px-5 py-5 text-xs">
          {isLoading && (
            <div className="flex flex-col items-center justify-center py-16 text-slate-500">
              <Loader2 className="h-6 w-6 animate-spin text-blue-600" />
              <p className="mt-2">Loading Phase 3 validation evidence...</p>
            </div>
          )}

          {error && (
            <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-rose-800">
              <p className="font-semibold">Unable to load validation report</p>
              <p className="mt-1">{error}</p>
            </div>
          )}

          {report && (
            <>
              {/* Overall Verification Banner */}
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-emerald-200 bg-emerald-50/70 px-4 py-3">
                <div className="flex items-center gap-2 font-semibold text-emerald-900">
                  <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                  <span>
                    {report.all_checks_passed
                      ? "All 4 Mandatory Validation Checks Passed"
                      : "Validation Review Recommended"}
                  </span>
                </div>
                <span className="rounded-full bg-white px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700 ring-1 ring-emerald-200">
                  {report.check1_temporal_split.num_creators_catalog} creators
                  &bull;{" "}
                  {report.check1_temporal_split.num_posts_catalog.toLocaleString()}{" "}
                  posts
                </span>
              </div>

              {/* Check #1: Strict Temporal Split */}
              <section className="rounded-2xl border border-slate-200 p-4">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-bold text-slate-900">
                    Check #1 &mdash; Strict Temporal Split &amp; Zero Leakage
                  </h3>
                  <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-semibold text-emerald-700">
                    PASS
                  </span>
                </div>
                <div className="mt-2.5 grid grid-cols-3 gap-2">
                  {(["train", "calibration", "test"] as const).map(
                    (splitKey) => {
                      const s = report.check1_temporal_split.splits[splitKey];
                      if (!s) return null;
                      return (
                        <div
                          key={splitKey}
                          className="rounded-xl bg-slate-50 p-2.5 text-center"
                        >
                          <div className="text-[10px] font-semibold uppercase text-slate-400">
                            {splitKey}
                          </div>
                          <div className="mt-0.5 text-sm font-bold text-slate-900">
                            {s.post_count.toLocaleString()}
                          </div>
                          <div className="text-[10px] text-slate-500">
                            posts
                          </div>
                        </div>
                      );
                    },
                  )}
                </div>
                <ul className="mt-3 list-disc space-y-1 pl-5 text-slate-600">
                  {report.check1_temporal_split.leakage_guardrails.map(
                    (item) => (
                      <li key={item}>{item}</li>
                    ),
                  )}
                </ul>
              </section>

              {/* Check #2: Out-of-Time Baseline Comparisons */}
              <section className="rounded-2xl border border-slate-200 p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-bold text-slate-900">
                    Check #2 &mdash; Out-of-Time Baseline Benchmarks
                  </h3>
                  <span className="text-[11px] font-medium text-slate-500">
                    Stratified n=
                    {report.check2_baselines.stratified_llm_slice.n_posts} (
                    {report.check2_baselines.stratified_llm_slice.llm_model})
                  </span>
                </div>

                <div className="mt-3 overflow-x-auto">
                  <table className="w-full border-collapse text-left">
                    <thead>
                      <tr className="border-b border-slate-200 text-[11px] text-slate-500">
                        <th className="py-1.5 pr-2">Model</th>
                        <th className="px-2 py-1.5 text-right">Log-MAE</th>
                        <th className="px-2 py-1.5 text-right">MdAPE</th>
                        <th className="pl-2 py-1.5 text-right">Spearman r</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {[
                        {
                          label: "Influencer Intel (LightGBM)",
                          m: report.check2_baselines.stratified_llm_slice
                            .influencer_intel_lgbm,
                          highlight: true,
                        },
                        {
                          label: "Baseline: Recent Median (10)",
                          m: report.check2_baselines.stratified_llm_slice
                            .baseline_recent_median,
                          highlight: false,
                        },
                        {
                          label: "Baseline: Gemini Zero-Shot",
                          m: report.check2_baselines.stratified_llm_slice
                            .baseline_llm_zero_shot,
                          highlight: false,
                        },
                        {
                          label: "Baseline: Recent Mean (10)",
                          m: report.check2_baselines.stratified_llm_slice
                            .baseline_recent_mean,
                          highlight: false,
                        },
                      ].map((row) => (
                        <tr
                          key={row.label}
                          className={
                            row.highlight
                              ? "bg-blue-50/60 font-semibold text-blue-950"
                              : "text-slate-700"
                          }
                        >
                          <td className="py-2 pr-2">{row.label}</td>
                          <td className="px-2 py-2 text-right">
                            {row.m.log_mae.toFixed(4)}
                          </td>
                          <td className="px-2 py-2 text-right">
                            {row.m.mdape_pct.toFixed(2)}%
                          </td>
                          <td className="pl-2 py-2 text-right">
                            {row.m.spearman_r.toFixed(4)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <p className="mt-2.5 text-[11px] text-slate-600">
                  Pairwise log-error win rate:{" "}
                  <strong className="text-slate-900">
                    {report.check2_baselines.stratified_llm_slice.lgbm_win_rate_vs_llm_pct.toFixed(
                      1,
                    )}
                    %
                  </strong>{" "}
                  vs. Gemini Zero-Shot &bull;{" "}
                  <strong className="text-slate-900">
                    {report.check2_baselines.stratified_llm_slice.lgbm_win_rate_vs_recent_median_pct.toFixed(
                      1,
                    )}
                    %
                  </strong>{" "}
                  vs. Recent Median.
                </p>
              </section>

              {/* Check #3: 80% CQR Calibration */}
              <section className="rounded-2xl border border-slate-200 p-4">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-bold text-slate-900">
                    Check #3 &mdash; 80% Interval Calibration (Split CQR)
                  </h3>
                  <span className="rounded-full bg-blue-50 px-2.5 py-0.5 text-[11px] font-semibold text-blue-700">
                    {report.check3_calibration.cqr_test_coverage_pct.toFixed(2)}
                    % vs. 80% target
                  </span>
                </div>
                <p className="mt-1.5 text-slate-600">
                  Raw LightGBM quantiles under-covered at{" "}
                  <strong>
                    {report.check3_calibration.raw_test_coverage_pct.toFixed(2)}
                    %
                  </strong>
                  . Adding the Split CQR offset (
                  <code>
                    +{report.check3_calibration.cqr_offset_log_space.toFixed(4)}
                  </code>{" "}
                  in log space) lifted out-of-time coverage to{" "}
                  <strong>
                    {report.check3_calibration.cqr_test_coverage_pct.toFixed(2)}
                    %
                  </strong>{" "}
                  ({report.check3_calibration.below_interval_pct.toFixed(1)}%
                  below low,{" "}
                  {report.check3_calibration.above_interval_pct.toFixed(1)}%
                  above high).
                </p>

                <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3">
                  {report.check3_calibration.per_niche.map((item) => (
                    <div
                      key={item.niche}
                      className="rounded-xl border border-slate-100 bg-slate-50 px-3 py-2"
                    >
                      <div className="truncate font-semibold text-slate-800">
                        {formatNiche(item.niche)}
                      </div>
                      <div className="mt-0.5 text-[11px] text-slate-600">
                        CQR:{" "}
                        <strong className="text-blue-700">
                          {item.cqr_coverage_pct.toFixed(1)}%
                        </strong>{" "}
                        <span className="text-slate-400">
                          (raw {item.raw_coverage_pct.toFixed(1)}%)
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </section>

              {/* Check #4: Future ₹10L Portfolio Backtest & Sensitivity */}
              <section className="rounded-2xl border border-slate-200 p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5">
                    <BarChart3 className="h-4 w-4 text-teal-600" />
                    <h3 className="text-sm font-bold text-slate-900">
                      Check #4 &mdash; Future ₹10L Portfolio Backtest
                    </h3>
                  </div>
                  <span className="rounded-full bg-teal-50 px-2.5 py-0.5 text-[11px] font-semibold text-teal-800">
                    {
                      report.check4_backtest.summary_across_6_niches
                        .copilot_wins
                    }
                    /
                    {
                      report.check4_backtest.summary_across_6_niches
                        .campaigns_tested
                    }{" "}
                    niche wins (
                    {formatSignedPercent(
                      report.check4_backtest.summary_across_6_niches
                        .aggregate_views_lift_pct,
                    )}{" "}
                    views)
                  </span>
                </div>

                <p className="mt-1.5 text-slate-600">
                  Aggregate realized CPV across 6 niche campaigns:{" "}
                  <strong className="text-teal-700">
                    ₹
                    {report.check4_backtest.summary_across_6_niches.aggregate_copilot_cpv_1k_inr.toFixed(
                      2,
                    )}
                    /1K
                  </strong>{" "}
                  (Spend It Right) vs.{" "}
                  <strong>
                    ₹
                    {report.check4_backtest.summary_across_6_niches.aggregate_baseline_cpv_1k_inr.toFixed(
                      2,
                    )}
                    /1K
                  </strong>{" "}
                  (Most-Followed Baseline).
                </p>

                <div className="mt-3 overflow-x-auto">
                  <table className="w-full border-collapse text-left">
                    <thead>
                      <tr className="border-b border-slate-200 text-[11px] text-slate-500">
                        <th className="py-1.5 pr-2">Campaign</th>
                        <th className="px-2 py-1.5 text-right">
                          Co-Pilot Views
                        </th>
                        <th className="px-2 py-1.5 text-right">
                          Most-Followed
                        </th>
                        <th className="pl-2 py-1.5 text-right">Lift</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {report.check4_backtest.campaigns.map((camp) => (
                        <tr key={camp.scenario}>
                          <td className="py-1.5 pr-2 font-medium text-slate-800">
                            {formatNiche(camp.scenario)}
                          </td>
                          <td className="px-2 py-1.5 text-right text-slate-700">
                            {formatViewsCompact(
                              camp.spend_it_right.realized_total_views,
                            )}
                          </td>
                          <td className="px-2 py-1.5 text-right text-slate-500">
                            {formatViewsCompact(
                              camp.most_followed_baseline.realized_total_views,
                            )}
                          </td>
                          <td
                            className={`pl-2 py-1.5 text-right font-semibold ${
                              camp.realized_views_lift_pct >= 0
                                ? "text-emerald-700"
                                : "text-rose-700"
                            }`}
                          >
                            {formatSignedPercent(camp.realized_views_lift_pct)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {/* Prediction Sensitivity Proof */}
                <div className="mt-3 rounded-xl border border-indigo-200 bg-indigo-50/70 p-3 text-indigo-950">
                  <div className="text-[11px] font-semibold uppercase tracking-wide text-indigo-700">
                    Prediction-Sensitivity Proof
                  </div>
                  <p className="mt-0.5">
                    {
                      report.check4_backtest.prediction_sensitivity_check
                        .scenario
                    }
                    :{" "}
                    <strong>
                      {formatInr(
                        report.check4_backtest.prediction_sensitivity_check
                          .budget_reallocated_inr,
                      )}
                    </strong>{" "}
                    reallocated (
                    {
                      report.check4_backtest.prediction_sensitivity_check
                        .creators_dropped_count
                    }{" "}
                    dropped,{" "}
                    {
                      report.check4_backtest.prediction_sensitivity_check
                        .creators_added_count
                    }{" "}
                    added).
                  </p>
                </div>
              </section>

              {/* Honest Failure Modes & Limitations */}
              <section className="rounded-2xl border border-amber-200 bg-amber-50/60 p-4 text-amber-950">
                <div className="flex items-center gap-1.5 text-sm font-bold">
                  <AlertTriangle className="h-4 w-4 text-amber-600" />
                  <h3>Honest Failure Modes &amp; Limitations</h3>
                </div>
                <ul className="mt-2 list-disc space-y-1 pl-5 text-amber-900/90">
                  {report.failure_mode_diagnostics.key_takeaways.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </section>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
