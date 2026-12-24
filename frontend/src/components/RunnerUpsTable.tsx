"use client";

/**
 * Module Purpose:
 *   Displays the top near-miss creators (Runner-Ups) surfaced by the HiGHS
 *   MILP solver alongside each creator's concrete exclusion reason, expected
 *   80% reach band, and direct actions to inspect, ask "Why not?", or swap in.
 *
 * Layer:
 *   Frontend UI Component — Trade-Off & Runner-Up Inspector
 *
 * Inputs & Outputs:
 *   Inputs:
 *     - runnerUps: list of RunnerUpCreator records from CampaignPlanResponse
 *     - isBusy: disables swap/ask controls during active API requests
 *   Outputs:
 *     - Emits onInspectCreator(handle), onAskWhyNot(handle), or onSwapIn(handle).
 *
 * Key Design Decisions / Guardrails:
 *   1. Transparent Trade-Offs: Every row pairs simulated 1-post INR cost with
 *      the exact reason the solver ranked them just outside the booked roster.
 *   2. Actionable Swaps: Managers can force-lock any runner-up directly from
 *      the table and immediately watch the HiGHS solver rebalance the budget.
 */

import {
  ArrowRightLeft,
  Eye,
  HelpCircle,
  ShieldAlert,
  ShieldCheck,
  Users,
} from "lucide-react";

import { formatInr, formatNiche, formatViewsCompact } from "@/lib/format";
import type { RunnerUpCreator } from "@/types/api";

/** Props accepted by RunnerUpsTable. */
export interface RunnerUpsTableProps {
  runnerUps: RunnerUpCreator[];
  onInspectCreator: (displayHandle: string) => void;
  onAskWhyNot: (displayHandle: string) => void;
  onSwapInCreator: (displayHandle: string) => void;
  isBusy?: boolean;
}

/**
 * Renders the interactive Runner-Up alternatives table below booked creators.
 */
export function RunnerUpsTable({
  runnerUps,
  onInspectCreator,
  onAskWhyNot,
  onSwapInCreator,
  isBusy = false,
}: RunnerUpsTableProps) {
  if (runnerUps.length === 0) {
    return null;
  }

  return (
    <section
      aria-label="Runner-Up Creator Alternatives"
      className="rounded-2xl border border-slate-200 bg-white shadow-sm"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-5 py-3.5">
        <div className="flex items-center gap-2">
          <Users className="h-4 w-4 text-slate-600" />
          <h3 className="text-sm font-bold text-slate-900">
            Top Runner-Ups &amp; Trade-Off Alternatives ({runnerUps.length})
          </h3>
        </div>
        <span className="text-xs text-slate-500">
          Strong candidates ranked just outside the optimal budget mix
        </span>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full min-w-[720px] border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-slate-100 bg-slate-50/80 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
              <th className="px-4 py-2.5">Creator</th>
              <th className="px-3 py-2.5">Sim. Rate (1 Post)</th>
              <th className="px-3 py-2.5">80% Reach / Post</th>
              <th className="px-3 py-2.5">Signals</th>
              <th className="px-3 py-2.5">Why Not Selected</th>
              <th className="px-4 py-2.5 text-right">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {runnerUps.map((item) => {
              const isVerified = item.audit_status === "Verified Consistent";
              return (
                <tr
                  key={item.creator_id}
                  className="transition hover:bg-slate-50/60"
                >
                  <td className="px-4 py-3 align-top">
                    <div className="font-semibold text-slate-900">
                      {item.display_handle}
                    </div>
                    <div className="mt-0.5 text-[11px] text-slate-500">
                      {formatNiche(item.niche)} &bull; {item.creator_tier}
                    </div>
                  </td>

                  <td className="px-3 py-3 align-top">
                    <div className="font-semibold text-slate-900">
                      {formatInr(item.price_per_post_inr)}
                    </div>
                    <div className="mt-0.5 text-[11px] text-slate-500">
                      ₹{item.effective_cpv_1k_inr.toFixed(0)}/1K CPV
                    </div>
                  </td>

                  <td className="px-3 py-3 align-top">
                    <div className="font-semibold text-slate-900">
                      {formatViewsCompact(item.expected_views_med)} med
                    </div>
                    <div className="mt-0.5 text-[11px] text-slate-500">
                      {formatViewsCompact(item.expected_views_low)} &ndash;{" "}
                      {formatViewsCompact(item.expected_views_high)}
                    </div>
                  </td>

                  <td className="px-3 py-3 align-top">
                    <div className="flex flex-col gap-1">
                      <span className="inline-flex w-fit items-center gap-1 rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold text-slate-700">
                        Trend: {item.trend_status}
                      </span>
                      <span
                        className={`inline-flex w-fit items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                          isVerified
                            ? "bg-emerald-50 text-emerald-700"
                            : "bg-amber-50 text-amber-800"
                        }`}
                      >
                        {isVerified ? (
                          <ShieldCheck className="h-3 w-3" />
                        ) : (
                          <ShieldAlert className="h-3 w-3" />
                        )}
                        {item.audit_status}
                      </span>
                      <span className="text-[10px] text-slate-500">
                        Fit {item.brand_fit_score.toFixed(0)}/100
                      </span>
                    </div>
                  </td>

                  <td className="max-w-xs px-3 py-3 align-top text-slate-600">
                    <p>{item.exclusion_reason}</p>
                    <p className="mt-1 text-[11px] text-slate-400">
                      {item.trade_off_note}
                    </p>
                  </td>

                  <td className="px-4 py-3 align-top text-right">
                    <div className="flex flex-col items-end gap-1.5">
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => onSwapInCreator(item.display_handle)}
                        className="inline-flex items-center gap-1 rounded-lg bg-blue-600 px-2.5 py-1 text-[11px] font-semibold text-white transition hover:bg-blue-700 disabled:opacity-50"
                      >
                        <ArrowRightLeft className="h-3 w-3" />
                        Swap In
                      </button>
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => onAskWhyNot(item.display_handle)}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 transition hover:border-blue-300 hover:text-blue-700 disabled:opacity-50"
                        >
                          <HelpCircle className="h-3 w-3" />
                          Why Not?
                        </button>
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => onInspectCreator(item.display_handle)}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 transition hover:border-slate-300 disabled:opacity-50"
                        >
                          <Eye className="h-3 w-3" />
                          Inspect
                        </button>
                      </div>
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
