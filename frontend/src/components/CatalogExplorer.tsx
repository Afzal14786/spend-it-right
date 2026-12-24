"use client";

/**
 * Module Purpose:
 *   Secondary workspace tab enabling brand managers to browse the anonymized
 *   197-creator catalog and inspect Trend Scout's 24 discovered 4-week topic
 *   forecasts as of T0, with search, niche/audit filters, and one-click
 *   Inspect or Lock-into-Plan actions.
 *
 * Layer:
 *   Frontend UI Component — Creator Catalog & Trend Scout Explorer (Phase 5.4)
 *
 * Inputs & Outputs:
 *   Inputs:
 *     - hasActivePlan: enables direct "Lock into Plan" buttons when a plan exists
 *     - onInspectCreator / onLockIntoPlan: callbacks wired to the main workspace
 *   Outputs:
 *     - Live filtered views of GET /api/v1/creators and GET /api/v1/trends.
 *
 * Key Design Decisions / Guardrails:
 *   1. Clean Async Synchronization: Uses a composite request key to derive
 *      loading state rather than calling synchronous setState in useEffect.
 *   2. Full Simulated-Pricing Clarity: Labels every creator rate clearly as
 *      simulated from pre-T0 median views.
 */

import { useEffect, useState } from "react";
import {
  Eye,
  Loader2,
  Lock,
  Search,
  ShieldAlert,
  ShieldCheck,
  TrendingDown,
  TrendingUp,
} from "lucide-react";

import { fetchCreatorsCatalog, fetchTrendForecasts } from "@/lib/api";
import {
  formatInr,
  formatNiche,
  formatSignedPercent,
  formatViewsCompact,
  NICHE_LABELS,
} from "@/lib/format";
import type { CatalogCreatorItem, TrendTopicForecast } from "@/types/api";

/** Props accepted by CatalogExplorer. */
export interface CatalogExplorerProps {
  hasActivePlan: boolean;
  onInspectCreator: (displayHandle: string) => void;
  onLockIntoPlan: (displayHandle: string) => void;
  isBusy?: boolean;
}

const FILTER_NICHES: readonly string[] = [
  "skincare_beauty",
  "tech_gadgets",
  "fitness_nutrition",
  "personal_finance",
  "food_lifestyle",
  "college_productivity",
];

const AUDIT_STATUS_OPTIONS: readonly string[] = [
  "Verified Consistent",
  "Needs Check",
  "Verify Closely",
];

/**
 * Renders the interactive Trend Scout forecast grid and anonymized creator table.
 */
export function CatalogExplorer({
  hasActivePlan,
  onInspectCreator,
  onLockIntoPlan,
  isBusy = false,
}: CatalogExplorerProps) {
  const [selectedNiche, setSelectedNiche] = useState<string>("");
  const [selectedAudit, setSelectedAudit] = useState<string>("");
  const [searchText, setSearchText] = useState<string>("");

  const [creators, setCreators] = useState<CatalogCreatorItem[]>([]);
  const [totalMatched, setTotalMatched] = useState<number>(0);
  const [trends, setTrends] = useState<TrendTopicForecast[]>([]);
  const [loadedKey, setLoadedKey] = useState<string>("");
  const [error, setError] = useState<string | null>(null);

  const requestKey = `${selectedNiche}|${selectedAudit}|${searchText.trim()}`;
  const isLoading = loadedKey !== requestKey && error === null;

  // Fetch filtered creators and Trend Scout forecasts whenever filters change
  useEffect(() => {
    let cancelled = false;
    const timer = window.setTimeout(async () => {
      try {
        const [creatorsRes, trendsRes] = await Promise.all([
          fetchCreatorsCatalog({
            niche: selectedNiche || undefined,
            audit_status: selectedAudit || undefined,
            search: searchText.trim() || undefined,
            limit: 60,
          }),
          fetchTrendForecasts(selectedNiche || undefined),
        ]);
        if (!cancelled) {
          setCreators(creatorsRes.creators);
          setTotalMatched(creatorsRes.total_matched);
          setTrends(trendsRes.topics);
          setLoadedKey(requestKey);
          setError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Unable to load catalog or trend forecasts.",
          );
          setLoadedKey(requestKey);
        }
      }
    }, 180);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [selectedNiche, selectedAudit, searchText, requestKey]);

  return (
    <div className="space-y-6">
      {/* Filter Toolbar */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={searchText}
              onChange={(e) => {
                setError(null);
                setSearchText(e.target.value);
              }}
              placeholder="Search anonymized handle or ID (e.g., GlowLab_05)..."
              className="w-full rounded-xl border border-slate-300 bg-slate-50/60 py-2 pl-9 pr-3 text-xs text-slate-900 placeholder:text-slate-400 focus:border-blue-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blue-500/20"
            />
          </div>

          <select
            value={selectedNiche}
            onChange={(e) => {
              setError(null);
              setSelectedNiche(e.target.value);
            }}
            aria-label="Filter by niche"
            className="rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs text-slate-800 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/20"
          >
            <option value="">All 6 Creator Niches</option>
            {FILTER_NICHES.map((niche) => (
              <option key={niche} value={niche}>
                {NICHE_LABELS[niche] ?? niche}
              </option>
            ))}
          </select>

          <select
            value={selectedAudit}
            onChange={(e) => {
              setError(null);
              setSelectedAudit(e.target.value);
            }}
            aria-label="Filter by audit status"
            className="rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs text-slate-800 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/20"
          >
            <option value="">All Audit Statuses</option>
            {AUDIT_STATUS_OPTIONS.map((status) => (
              <option key={status} value={status}>
                {status}
              </option>
            ))}
          </select>
        </div>
      </section>

      {error && (
        <div className="rounded-2xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800">
          {error}
        </div>
      )}

      {/* Trend Scout 4-Week Topic Forecasts Strip */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-bold text-slate-900">
              Trend Scout &mdash; 4-Week Topic Forecasts ({trends.length})
            </h2>
            <p className="text-xs text-slate-500">
              Holt-Winters forecasts anchored at $T_0$ = 2026-11-24
            </p>
          </div>
          {isLoading && (
            <Loader2 className="h-4 w-4 animate-spin text-blue-600" />
          )}
        </div>

        <div className="mt-3.5 grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
          {trends.slice(0, 8).map((topic) => {
            const isRising = topic.status === "Rising";
            const isDeclining = topic.status === "Declining";
            const statusClasses = isRising
              ? "bg-emerald-50 text-emerald-700 ring-emerald-200"
              : isDeclining
                ? "bg-rose-50 text-rose-700 ring-rose-200"
                : topic.status === "Peaking"
                  ? "bg-amber-50 text-amber-800 ring-amber-200"
                  : "bg-slate-100 text-slate-700 ring-slate-200";

            return (
              <div
                key={topic.topic_id}
                className="rounded-xl border border-slate-100 bg-slate-50/70 p-3 text-xs"
              >
                <div className="flex items-center justify-between gap-1">
                  <span
                    className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold ring-1 ${statusClasses}`}
                  >
                    {isRising && <TrendingUp className="h-3 w-3" />}
                    {isDeclining && <TrendingDown className="h-3 w-3" />}
                    {topic.status}
                  </span>
                  <span className="font-semibold text-slate-700">
                    {topic.trend_multiplier.toFixed(2)}x
                  </span>
                </div>
                <p
                  className="mt-1.5 truncate font-semibold text-slate-900"
                  title={topic.topic_label}
                >
                  {topic.topic_label}
                </p>
                <p className="mt-0.5 text-[11px] text-slate-500">
                  Forecast:{" "}
                  <strong
                    className={
                      topic.forecast_growth_pct >= 0
                        ? "text-emerald-700"
                        : "text-rose-700"
                    }
                  >
                    {formatSignedPercent(topic.forecast_growth_pct)}
                  </strong>
                </p>
              </div>
            );
          })}
        </div>
      </section>

      {/* Anonymized Creator Catalog Table */}
      <section className="rounded-2xl border border-slate-200 bg-white shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-5 py-3.5">
          <h2 className="text-sm font-bold text-slate-900">
            Anonymized Creator Catalog ({creators.length} of {totalMatched}{" "}
            matched)
          </h2>
          <span className="text-xs text-slate-500">
            Rates are deterministically simulated from pre-T0 median views
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[780px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-100 bg-slate-50/80 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                <th className="px-4 py-2.5">Creator</th>
                <th className="px-3 py-2.5">Format &amp; Tier</th>
                <th className="px-3 py-2.5 text-right">Pre-T0 Med Views</th>
                <th className="px-3 py-2.5 text-right">Sim. Rate / Post</th>
                <th className="px-3 py-2.5">Primary Topic &amp; Trend</th>
                <th className="px-3 py-2.5">Audit Status</th>
                <th className="px-4 py-2.5 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {creators.map((item) => {
                const isVerified = item.audit_status === "Verified Consistent";
                return (
                  <tr
                    key={item.creator_id}
                    className="transition hover:bg-slate-50/70"
                  >
                    <td className="px-4 py-3">
                      <div className="font-semibold text-slate-900">
                        {item.display_handle}
                      </div>
                      <div className="text-[11px] text-slate-500">
                        {formatNiche(item.niche)} &bull; {item.creator_id}
                      </div>
                    </td>
                    <td className="px-3 py-3 text-slate-600">
                      <div>{item.dominant_format}</div>
                      <div className="text-[11px] text-slate-400">
                        {item.creator_tier} &bull; {item.pre_t0_post_count}{" "}
                        posts
                      </div>
                    </td>
                    <td className="px-3 py-3 text-right font-semibold text-slate-900">
                      {formatViewsCompact(item.pre_t0_median_views)}
                    </td>
                    <td className="px-3 py-3 text-right font-semibold text-slate-900">
                      {formatInr(item.price_per_post_inr)}
                    </td>
                    <td className="max-w-[200px] px-3 py-3">
                      <div className="truncate font-medium text-slate-800">
                        {item.primary_topic_label}
                      </div>
                      <div className="text-[11px] text-slate-500">
                        Trend: {item.trend_status}
                      </div>
                    </td>
                    <td className="px-3 py-3">
                      <span
                        className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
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
                      <div className="mt-0.5 text-[10px] text-slate-400">
                        Trust {item.trust_score.toFixed(0)}/100
                      </div>
                    </td>
                    <td className="px-4 py-3 text-right">
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => onInspectCreator(item.display_handle)}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-700 transition hover:border-blue-300 hover:text-blue-700 disabled:opacity-50"
                        >
                          <Eye className="h-3 w-3" />
                          Inspect
                        </button>
                        {hasActivePlan && (
                          <button
                            type="button"
                            disabled={isBusy}
                            onClick={() => onLockIntoPlan(item.display_handle)}
                            className="inline-flex items-center gap-1 rounded-lg bg-blue-600 px-2.5 py-1 text-[11px] font-semibold text-white transition hover:bg-blue-700 disabled:opacity-50"
                          >
                            <Lock className="h-3 w-3" />
                            Lock
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })}
              {!isLoading && creators.length === 0 && (
                <tr>
                  <td
                    colSpan={7}
                    className="px-4 py-10 text-center text-slate-500"
                  >
                    No creators match the current filters.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
