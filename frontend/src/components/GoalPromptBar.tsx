"use client";

/**
 * Module Purpose:
 *   Zero-form campaign goal entry bar allowing brand managers to describe a
 *   campaign in plain language, optionally override the INR budget, trigger
 *   starter scenarios, and inspect the constraints parsed by the Co-Pilot.
 *
 * Layer:
 *   Frontend UI Component — Primary Workspace Header (Phase 5.2)
 *
 * Inputs & Outputs:
 *   Inputs:
 *     - goalPrompt: current textarea value controlled by the parent workspace
 *     - isLoading: disables inputs and shows progress while the solver runs
 *     - activeConstraints / interpretedBrief: parsed backend state to surface
 *   Outputs:
 *     - Invokes onSubmitGoal(prompt, optionalBudgetInr) to generate a new plan.
 *
 * Key Design Decisions / Guardrails:
 *   1. Zero-Form First: Managers can submit a single sentence without filling
 *      dropdowns; budget override stays optional and unobtrusive.
 *   2. Transparent Constraint Echo: Displays parsed niches, format, risk
 *      profile, and safety flags immediately below the bar so managers can
 *      verify how the Co-Pilot interpreted their prompt.
 */

import type { FormEvent, KeyboardEvent } from "react";
import { useState } from "react";
import {
  IndianRupee,
  Loader2,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";

import { formatInr, formatNiche } from "@/lib/format";
import type { CampaignConstraints } from "@/types/api";

/** Starter campaign presets tailored to the 6 catalog niches for rapid demos. */
interface GoalPreset {
  label: string;
  prompt: string;
}

const STARTER_PRESETS: readonly GoalPreset[] = [
  {
    label: "Sunscreen Shorts (₹10L)",
    prompt:
      "Launch an affordable daily sunscreen for Indian college students with a 10 lakh budget, focusing on YouTube Shorts and tutorial/review creators.",
  },
  {
    label: "Fintech SIP App (₹8L Safe)",
    prompt:
      "Promote a beginner-friendly mutual fund SIP app to young earners with an 8 lakh budget. Keep risk conservative and avoid flagged creators.",
  },
  {
    label: "Whey Protein Launch (₹12L Growth)",
    prompt:
      "Drive maximum reach for a new whey protein brand across fitness creators with a 12 lakh growth-oriented budget.",
  },
  {
    label: "Budget Earbuds (₹10L Tech)",
    prompt:
      "Launch budget ANC earbuds under ₹2,000 for Indian tech buyers with a 10 lakh budget, mixing unboxings and quick reviews.",
  },
];

/** Props accepted by the GoalPromptBar component. */
export interface GoalPromptBarProps {
  goalPrompt: string;
  onGoalPromptChange: (value: string) => void;
  onSubmitGoal: (prompt: string, budgetOverride: number | null) => void;
  isLoading: boolean;
  activeConstraints: CampaignConstraints | null;
  interpretedBrief: string | null;
}

/**
 * Renders the zero-form campaign prompt bar, starter presets, and parsed
 * constraint chips.
 */
export function GoalPromptBar({
  goalPrompt,
  onGoalPromptChange,
  onSubmitGoal,
  isLoading,
  activeConstraints,
  interpretedBrief,
}: GoalPromptBarProps) {
  const [budgetInput, setBudgetInput] = useState<string>("");

  /** Parse optional manual INR override (returns null if blank or invalid). */
  const parseOptionalBudget = (): number | null => {
    const cleaned = budgetInput.replace(/[^\d]/g, "");
    if (!cleaned) {
      return null;
    }
    const parsed = Number.parseInt(cleaned, 10);
    if (!Number.isFinite(parsed) || parsed < 25_000) {
      return null;
    }
    return parsed;
  };

  /** Handle form submission when the prompt has enough context to plan. */
  const handleSubmit = (event: FormEvent<HTMLFormElement>): void => {
    event.preventDefault();
    const trimmed = goalPrompt.trim();
    if (trimmed.length < 5 || isLoading) {
      return;
    }
    onSubmitGoal(trimmed, parseOptionalBudget());
  };

  /** Support Cmd/Ctrl + Enter inside the textarea for fast keyboard iteration. */
  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>): void => {
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
      event.preventDefault();
      const trimmed = goalPrompt.trim();
      if (trimmed.length >= 5 && !isLoading) {
        onSubmitGoal(trimmed, parseOptionalBudget());
      }
    }
  };

  /** Fill the prompt from a preset and immediately trigger plan generation. */
  const handlePresetClick = (preset: GoalPreset): void => {
    onGoalPromptChange(preset.prompt);
    setBudgetInput("");
    if (!isLoading) {
      onSubmitGoal(preset.prompt, null);
    }
  };

  return (
    <section
      aria-label="Campaign Goal Input"
      className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm"
    >
      <form onSubmit={handleSubmit} className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-blue-600" />
            <h2 className="text-sm font-semibold text-slate-900">
              Describe your campaign goal &amp; budget
            </h2>
          </div>
          <span className="text-xs text-slate-500">
            Zero forms required &bull; Press Ctrl/⌘ + Enter to optimize
          </span>
        </div>

        <div className="flex flex-col gap-3 lg:flex-row">
          <textarea
            rows={2}
            value={goalPrompt}
            onChange={(e) => onGoalPromptChange(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={isLoading}
            placeholder="e.g., Launch an affordable daily sunscreen for Indian college students with a ₹10 lakh budget, focus on YouTube Shorts..."
            className="min-h-[68px] flex-1 resize-y rounded-xl border border-slate-300 bg-slate-50/50 px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blue-500/20 disabled:opacity-60"
          />

          <div className="flex flex-col justify-between gap-2 sm:flex-row lg:w-64 lg:flex-col">
            {/* Optional explicit budget override when manager prefers typing a number */}
            <div className="relative flex-1 lg:flex-none">
              <IndianRupee className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
              <input
                type="text"
                inputMode="numeric"
                value={budgetInput}
                onChange={(e) => setBudgetInput(e.target.value)}
                disabled={isLoading}
                placeholder="Budget override (optional)"
                aria-label="Optional budget override in INR"
                className="w-full rounded-xl border border-slate-300 bg-white py-2 pl-8 pr-3 text-xs text-slate-800 placeholder:text-slate-400 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/20 disabled:opacity-60"
              />
            </div>

            <button
              type="submit"
              disabled={isLoading || goalPrompt.trim().length < 5}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-blue-600 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500/40 disabled:cursor-not-allowed disabled:bg-slate-300"
            >
              {isLoading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>Optimizing Plan...</span>
                </>
              ) : (
                <>
                  <Sparkles className="h-4 w-4" />
                  <span>Build Spending Plan</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* One-click starter scenarios for instant testing */}
        <div className="flex flex-wrap items-center gap-2 pt-0.5">
          <span className="text-xs font-medium text-slate-500">
            Try a brief:
          </span>
          {STARTER_PRESETS.map((preset) => (
            <button
              key={preset.label}
              type="button"
              disabled={isLoading}
              onClick={() => handlePresetClick(preset)}
              className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-700 transition hover:border-blue-300 hover:bg-blue-50 hover:text-blue-700 disabled:opacity-50"
            >
              {preset.label}
            </button>
          ))}
        </div>
      </form>

      {/* Active interpreted brief + constraint echo strip */}
      {activeConstraints && (
        <div className="mt-4 border-t border-slate-100 pt-3">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="inline-flex items-center gap-1 font-semibold text-slate-600">
              <SlidersHorizontal className="h-3.5 w-3.5 text-slate-400" />
              Active Scope:
            </span>
            <span className="rounded-md bg-blue-50 px-2 py-0.5 font-medium text-blue-700">
              Budget {formatInr(activeConstraints.budget_inr)}
            </span>
            <span className="rounded-md bg-slate-100 px-2 py-0.5 font-medium text-slate-700">
              {activeConstraints.target_niches.length > 0
                ? activeConstraints.target_niches.map(formatNiche).join(", ")
                : "Cross-Niche"}
            </span>
            <span className="rounded-md bg-slate-100 px-2 py-0.5 font-medium text-slate-700">
              Format: {activeConstraints.preferred_format.replace("_", " ")}
            </span>
            <span className="rounded-md bg-slate-100 px-2 py-0.5 font-medium text-slate-700">
              Risk: {activeConstraints.risk_profile}
            </span>
            {activeConstraints.avoid_flagged_creators && (
              <span className="rounded-md bg-emerald-50 px-2 py-0.5 font-medium text-emerald-700">
                Verified Only
              </span>
            )}
            {activeConstraints.exclude_creator_ids.length > 0 && (
              <span className="rounded-md bg-rose-50 px-2 py-0.5 font-medium text-rose-700">
                {activeConstraints.exclude_creator_ids.length} Excluded
              </span>
            )}
            {activeConstraints.lock_creator_ids.length > 0 && (
              <span className="rounded-md bg-indigo-50 px-2 py-0.5 font-medium text-indigo-700">
                {activeConstraints.lock_creator_ids.length} Locked
              </span>
            )}
          </div>
          {interpretedBrief && (
            <p className="mt-1.5 text-xs text-slate-500">{interpretedBrief}</p>
          )}
        </div>
      )}
    </section>
  );
}
