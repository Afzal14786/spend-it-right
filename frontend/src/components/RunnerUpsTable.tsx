"use client";

/**
 * Module Purpose:
 *   Displays the top near-miss creators (Runner-Ups) surfaced by the HiGHS
 *   MILP solver alongside each creator's concrete exclusion reason, simulated
 *   rate, 80% reach band, and direct actions to swap in, ask "Why not?", or
 *   inspect full 3-agent evidence.
 *
 * Layer:
 *   Frontend UI Component — Trade-Off & Runner-Up Inspector
 *
 * Inputs & Outputs:
 *   Inputs:
 *     - runnerUps: list of RunnerUpCreator records from CampaignPlanResponse
 *     - isBusy: disables swap/ask controls during active API requests
 *   Outputs:
 *     - Emits onInspectCreator(handle), onAskWhyNot(handle), or onSwapInCreator(handle).
 */

import { ArrowUpRight, MessageSquare, Plus } from "lucide-react";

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

/** Return quiet 6px status dot color for Trend Scout status. */
function getTrendDotClass(status: string): string {
  if (status === "Rising") return "bg-emerald-600";
  if (status === "Declining") return "bg-rose-600";
  if (status === "Peaking") return "bg-amber-600";
  return "bg-[#8A8882]";
}

/**
 * Renders the responsive Runner-Up alternatives list (cards on mobile, hairline table on md+).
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
      className="rounded-xl border border-[#E5E5E0] bg-white"
    >
      {/* Section Header */}
      <div className="flex flex-col gap-1 border-b border-[#E5E5E0] px-4 py-3.5 sm:flex-row sm:items-center sm:justify-between sm:px-5">
        <div>
          <h3 className="text-sm font-semibold text-[#141413]">
            Runner-Ups &amp; Trade-Offs ({runnerUps.length})
          </h3>
          <p className="text-xs text-[#8A8882]">
            Strong candidates ranked just outside the optimal INR allocation
          </p>
        </div>
        <span className="text-[11px] text-[#8A8882]">
          Simulated 1-post rates
        </span>
      </div>

      {/* Mobile Stacked Cards (< md) */}
      <div className="divide-y divide-[#E5E5E0] md:hidden">
        {runnerUps.map((item) => {
          const isVerified = item.audit_status === "Verified Consistent";
          return (
            <div key={item.creator_id} className="space-y-3 p-4">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <div className="truncate text-[13px] font-semibold text-[#141413]">
                    {item.display_handle}
                  </div>
                  <div className="mt-0.5 text-[11px] text-[#8A8882]">
                    {formatNiche(item.niche)} &middot; {item.creator_tier}
                  </div>
                </div>
                <div className="shrink-0 text-right">
                  <div className="num-tabular font-mono text-xs font-semibold text-[#141413]">
                    {formatInr(item.price_per_post_inr)}
                  </div>
                  <div className="num-tabular font-mono text-[11px] text-[#8A8882]">
                    ₹{item.effective_cpv_1k_inr.toFixed(0)}/1K
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-[#575652]">
                <span className="num-tabular font-mono font-medium text-[#141413]">
                  {formatViewsCompact(item.expected_views_med)} med
                  <span className="font-normal text-[#8A8882]">
                    {" "}
                    ({formatViewsCompact(item.expected_views_low)}&ndash;
                    {formatViewsCompact(item.expected_views_high)})
                  </span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${getTrendDotClass(item.trend_status)}`}
                  />
                  {item.trend_status}
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      isVerified ? "bg-emerald-600" : "bg-amber-600"
                    }`}
                  />
                  {item.audit_status}
                </span>
                <span className="num-tabular text-[#8A8882]">
                  Fit {item.brand_fit_score.toFixed(0)}/100
                </span>
              </div>

              <div className="space-y-1 text-xs leading-relaxed text-[#575652]">
                <p>{item.exclusion_reason}</p>
                <p className="text-[11px] text-[#8A8882]">
                  {item.trade_off_note}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2 pt-0.5">
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => onSwapInCreator(item.display_handle)}
                  className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[#E5E5E0] bg-white px-2.5 text-xs font-medium text-[#141413] transition hover:border-[#D4D4CD] hover:bg-[#F7F7F5] disabled:opacity-50"
                >
                  <Plus
                    className="h-3.5 w-3.5 text-teal-700"
                    strokeWidth={1.75}
                  />
                  Swap in
                </button>
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => onAskWhyNot(item.display_handle)}
                  className="inline-flex h-8 items-center gap-1.5 rounded-md px-2 text-xs font-medium text-[#575652] transition hover:bg-[#F1F1EE] hover:text-[#141413] disabled:opacity-50"
                >
                  <MessageSquare className="h-3.5 w-3.5" strokeWidth={1.75} />
                  Why not?
                </button>
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => onInspectCreator(item.display_handle)}
                  className="inline-flex h-8 items-center gap-1 rounded-md px-2 text-xs font-medium text-[#575652] transition hover:bg-[#F1F1EE] hover:text-[#141413] disabled:opacity-50"
                >
                  Inspect
                  <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={1.75} />
                </button>
              </div>
            </div>
          );
        })}
      </div>

      {/* Desktop Hairline Table (md+) */}
      <div className="hidden overflow-x-auto md:block">
        <table className="w-full border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-[#E5E5E0] bg-[#F7F7F5]/70 text-[11px] font-medium uppercase tracking-wider text-[#8A8882]">
              <th className="py-2.5 pl-5 pr-3 font-medium">Creator</th>
              <th className="px-3 py-2.5 text-right font-medium">
                1-Post Rate
              </th>
              <th className="px-3 py-2.5 text-right font-medium">80% Reach</th>
              <th className="px-3 py-2.5 font-medium">Signals</th>
              <th className="px-3 py-2.5 font-medium">Why Not Selected</th>
              <th className="py-2.5 pl-3 pr-5 text-right font-medium">
                Actions
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#E5E5E0]">
            {runnerUps.map((item) => {
              const isVerified = item.audit_status === "Verified Consistent";
              return (
                <tr
                  key={item.creator_id}
                  className="transition hover:bg-[#F7F7F5]/60"
                >
                  <td className="py-3.5 pl-5 pr-3 align-top">
                    <div className="font-semibold text-[#141413]">
                      {item.display_handle}
                    </div>
                    <div className="mt-0.5 text-[11px] text-[#8A8882]">
                      {formatNiche(item.niche)} &middot; {item.creator_tier}
                    </div>
                  </td>

                  <td className="px-3 py-3.5 text-right align-top">
                    <div className="num-tabular font-mono font-medium text-[#141413]">
                      {formatInr(item.price_per_post_inr)}
                    </div>
                    <div className="num-tabular mt-0.5 font-mono text-[11px] text-[#8A8882]">
                      ₹{item.effective_cpv_1k_inr.toFixed(0)}/1K
                    </div>
                  </td>

                  <td className="px-3 py-3.5 text-right align-top">
                    <div className="num-tabular font-mono font-medium text-[#141413]">
                      {formatViewsCompact(item.expected_views_med)}
                    </div>
                    <div className="num-tabular mt-0.5 font-mono text-[11px] text-[#8A8882]">
                      {formatViewsCompact(item.expected_views_low)}&ndash;
                      {formatViewsCompact(item.expected_views_high)}
                    </div>
                  </td>

                  <td className="px-3 py-3.5 align-top">
                    <div className="space-y-1 text-[11px] text-[#575652]">
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`h-1.5 w-1.5 shrink-0 rounded-full ${getTrendDotClass(item.trend_status)}`}
                        />
                        <span>{item.trend_status}</span>
                      </div>
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                            isVerified ? "bg-emerald-600" : "bg-amber-600"
                          }`}
                        />
                        <span>{item.audit_status}</span>
                      </div>
                      <div className="num-tabular text-[#8A8882]">
                        Fit {item.brand_fit_score.toFixed(0)}/100
                      </div>
                    </div>
                  </td>

                  <td className="max-w-xs px-3 py-3.5 align-top text-[#575652]">
                    <p className="leading-relaxed">{item.exclusion_reason}</p>
                    <p className="mt-1 text-[11px] text-[#8A8882]">
                      {item.trade_off_note}
                    </p>
                  </td>

                  <td className="py-3.5 pl-3 pr-5 text-right align-top">
                    <div className="flex flex-col items-end gap-1">
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => onSwapInCreator(item.display_handle)}
                        className="inline-flex h-7 items-center gap-1 rounded-md border border-[#E5E5E0] bg-white px-2.5 text-[11px] font-medium text-[#141413] transition hover:border-[#D4D4CD] hover:bg-[#F7F7F5] disabled:opacity-50"
                      >
                        <Plus
                          className="h-3.5 w-3.5 text-teal-700"
                          strokeWidth={1.75}
                        />
                        Swap in
                      </button>
                      <div className="flex items-center gap-0.5">
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => onAskWhyNot(item.display_handle)}
                          className="inline-flex h-7 items-center gap-1 rounded-md px-2 text-[11px] font-medium text-[#575652] transition hover:bg-[#F1F1EE] hover:text-[#141413] disabled:opacity-50"
                        >
                          <MessageSquare
                            className="h-3.5 w-3.5"
                            strokeWidth={1.75}
                          />
                          Why not?
                        </button>
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => onInspectCreator(item.display_handle)}
                          className="inline-flex h-7 items-center gap-0.5 rounded-md px-2 text-[11px] font-medium text-[#575652] transition hover:bg-[#F1F1EE] hover:text-[#141413] disabled:opacity-50"
                        >
                          Inspect
                          <ArrowUpRight
                            className="h-3.5 w-3.5"
                            strokeWidth={1.75}
                          />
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
