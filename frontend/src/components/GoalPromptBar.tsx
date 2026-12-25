"use client";

/**
 * Module Purpose:
 *   Zero-form campaign goal entry component supporting two responsive modes:
 *     1. Centered Command Canvas (before a plan exists): clean editorial prompt
 *        input, inline INR budget override, and starter campaign briefs.
 *     2. Compact Campaign Brief Bar (once a plan is active): collapses into a
 *        single scannable strip so KPIs and creator recommendations sit above
 *        the fold on mobile and 1366x768 laptop screens, with one-click Edit.
 *
 * Layer:
 *   Frontend UI Component — Goal-First Entry (UI Enhancement Pass 1)
 *
 * Inputs & Outputs:
 *   Inputs:
 *     - goalPrompt, onGoalPromptChange, onSubmitGoal, isLoading
 *     - activeConstraints, interpretedBrief
 *   Outputs:
 *     - Emits (prompt, optionalBudgetInr) to POST /api/v1/plans/generate.
 */

import type { FormEvent, KeyboardEvent } from "react";
import { useState } from "react";
import { ArrowRight, Loader2, Pencil, X } from "lucide-react";

import { formatInrCompact, formatNiche } from "@/lib/format";
import type { CampaignConstraints } from "@/types/api";

/** Props accepted by GoalPromptBar. */
export interface GoalPromptBarProps {
  goalPrompt: string;
  onGoalPromptChange: (nextPrompt: string) => void;
  onSubmitGoal: (prompt: string, budgetOverride: number | null) => void;
  isLoading: boolean;
  activeConstraints: CampaignConstraints | null;
  interpretedBrief: string | null;
}

interface StarterBrief {
  label: string;
  tag: string;
  prompt: string;
  budgetInr: number;
}

const STARTER_BRIEFS: readonly StarterBrief[] = [
  {
    label: "Sunscreen Shorts",
    tag: "₹10L",
    prompt:
      "We are launching an affordable everyday sunscreen for Indian college students with a 10 lakh budget, focusing on YouTube Shorts and trustworthy creators.",
    budgetInr: 1_000_000,
  },
  {
    label: "Tech Earbuds Launch",
    tag: "₹10L",
    prompt:
      "Launch noise-cancelling budget wireless earbuds for young professionals with 10 lakh budget. Prioritize honest long-form reviews and rising tech topics.",
    budgetInr: 1_000_000,
  },
  {
    label: "Protein & Fitness",
    tag: "₹8L",
    prompt:
      "Promote a clean plant protein powder for gym beginners in India with an 8 lakh budget, avoiding hyped or flagged creators with a balanced risk profile.",
    budgetInr: 800_000,
  },
  {
    label: "Personal Finance App",
    tag: "₹10L",
    prompt:
      "Grow downloads for a beginner SIP investing app for Gen-Z earners with 10 lakh budget. Keep risk conservative for predictable reach.",
    budgetInr: 1_000_000,
  },
];

/** Format format-preference enum for compact display. */
function formatFormatLabel(
  fmt: CampaignConstraints["preferred_format"],
): string {
  if (fmt === "short") return "Shorts";
  if (fmt === "long_form") return "Long-form";
  return "Any format";
}

/**
 * Renders either the centered Goal-First entry canvas or the compact active brief bar.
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
  const [isEditing, setIsEditing] = useState<boolean>(false);

  const hasActivePlan = activeConstraints !== null;

  /** Parse optional numeric INR override without breaking empty/auto mode. */
  const parseBudgetOverride = (): number | null => {
    const cleaned = budgetInput.replace(/[^0-9]/g, "");
    if (!cleaned) return null;
    const numeric = Number.parseInt(cleaned, 10);
    return Number.isFinite(numeric) && numeric >= 50_000 ? numeric : null;
  };

  /** Submit current prompt and collapse the editor if already in plan view. */
  const triggerSubmit = (): void => {
    const trimmed = goalPrompt.trim();
    if (trimmed.length < 5 || isLoading) {
      return;
    }
    setIsEditing(false);
    onSubmitGoal(trimmed, parseBudgetOverride());
  };

  /** Handle HTML form submission. */
  const handleSubmit = (event: FormEvent<HTMLFormElement>): void => {
    event.preventDefault();
    triggerSubmit();
  };

  /** Allow Ctrl/Cmd + Enter to submit quickly from the textarea. */
  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>): void => {
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
      event.preventDefault();
      triggerSubmit();
    }
  };

  /** Load a starter brief and submit immediately for a zero-friction demo. */
  const handleSelectStarter = (brief: StarterBrief): void => {
    onGoalPromptChange(brief.prompt);
    setBudgetInput(String(brief.budgetInr));
    setIsEditing(false);
    onSubmitGoal(brief.prompt, brief.budgetInr);
  };

  /* -----------------------------------------------------------------------
   * Mode 1: Compact Collapsible Brief Strip (when an active plan exists)
   * --------------------------------------------------------------------- */
  if (hasActivePlan && !isEditing) {
    const nicheSummary =
      activeConstraints.target_niches.length > 0
        ? activeConstraints.target_niches.map(formatNiche).join(", ")
        : "All niches";

    return (
      <section
        aria-label="Active Campaign Brief"
        className="rounded-xl border border-[#E5E5E0] bg-white px-4 py-3 sm:px-5"
      >
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="min-w-0 flex-1 space-y-1">
            <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] font-medium text-[#8A8882]">
              <span className="uppercase tracking-wider text-[#575652]">
                Active Brief
              </span>
              <span aria-hidden="true">&middot;</span>
              <span className="num-tabular font-mono font-medium text-[#141413]">
                {formatInrCompact(activeConstraints.budget_inr)}
              </span>
              <span aria-hidden="true">&middot;</span>
              <span>{nicheSummary}</span>
              <span aria-hidden="true">&middot;</span>
              <span>
                {formatFormatLabel(activeConstraints.preferred_format)}
              </span>
              <span aria-hidden="true">&middot;</span>
              <span className="capitalize">
                {activeConstraints.risk_profile} risk
              </span>
              {activeConstraints.avoid_flagged_creators && (
                <>
                  <span aria-hidden="true">&middot;</span>
                  <span className="text-teal-700">Verified-only</span>
                </>
              )}
            </div>

            <p className="line-clamp-2 text-[13px] leading-snug text-[#141413] sm:line-clamp-1">
              {interpretedBrief || goalPrompt}
            </p>
          </div>

          <button
            type="button"
            disabled={isLoading}
            onClick={() => setIsEditing(true)}
            className="inline-flex h-8 shrink-0 items-center justify-center gap-1.5 self-start rounded-lg border border-[#E5E5E0] bg-white px-3 text-xs font-medium text-[#141413] transition hover:border-[#D4D4CD] hover:bg-[#F7F7F5] disabled:opacity-50 sm:self-center"
          >
            <Pencil className="h-3.5 w-3.5 text-[#575652]" strokeWidth={1.75} />
            New / Edit Brief
          </button>
        </div>
      </section>
    );
  }

  /* -----------------------------------------------------------------------
   * Mode 2: Editorial Command Canvas (initial entry or expanded edit mode)
   * --------------------------------------------------------------------- */
  return (
    <section
      aria-label="Campaign Goal Composer"
      className={
        hasActivePlan
          ? "rounded-xl border border-[#E5E5E0] bg-white p-4 sm:p-5"
          : "mx-auto w-full max-w-3xl py-6 sm:py-12"
      }
    >
      {!hasActivePlan ? (
        <div className="mb-6 space-y-2 text-left sm:mb-8 sm:text-center">
          <p className="text-[11px] font-medium uppercase tracking-[0.12em] text-teal-700">
            AI-Native Creator Campaign Planner
          </p>
          <h2 className="text-2xl font-semibold tracking-tight text-[#141413] sm:text-[32px] sm:leading-[1.15]">
            Describe your campaign.
            <br className="hidden sm:inline" /> Get a spending plan you can
            defend.
          </h2>
          <p className="mx-auto max-w-xl text-sm leading-relaxed text-[#575652]">
            Write your product, audience, and INR budget in plain English. Three
            ML agents and a HiGHS optimizer decide who to back, how much to
            spend, and what could prove the plan wrong.
          </p>
        </div>
      ) : (
        <div className="mb-3 flex items-center justify-between">
          <span className="text-xs font-medium uppercase tracking-wider text-[#575652]">
            Edit Campaign Goal
          </span>
          <button
            type="button"
            onClick={() => setIsEditing(false)}
            className="inline-flex h-7 items-center gap-1 rounded-md px-2 text-xs font-medium text-[#575652] transition hover:bg-[#F1F1EE] hover:text-[#141413]"
          >
            <X className="h-3.5 w-3.5" strokeWidth={1.75} />
            Cancel
          </button>
        </div>
      )}

      <form
        onSubmit={handleSubmit}
        className={`rounded-xl border border-[#E5E5E0] bg-white transition focus-within:border-teal-700/60 ${
          hasActivePlan ? "p-3" : "p-3.5 sm:p-4"
        }`}
      >
        <label htmlFor="campaign-goal-input" className="sr-only">
          Describe your campaign goal and budget
        </label>
        <textarea
          id="campaign-goal-input"
          rows={hasActivePlan ? 2 : 3}
          value={goalPrompt}
          onChange={(e) => onGoalPromptChange(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={isLoading}
          placeholder='e.g. "We are launching an affordable sunscreen for college students with ₹10,00,000, focusing on YouTube Shorts and consistent creators."'
          className="w-full resize-none border-0 bg-transparent px-1 py-1 text-sm leading-relaxed text-[#141413] placeholder:text-[#8A8882] focus:outline-none disabled:opacity-60"
        />

        {/* Responsive Action Footer: stacks cleanly on mobile, inline on sm+ */}
        <div className="mt-3 flex flex-col gap-3 border-t border-[#E5E5E0] pt-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-2">
            <label
              htmlFor="budget-override-input"
              className="text-xs font-medium text-[#575652]"
            >
              Budget (₹)
            </label>
            <input
              id="budget-override-input"
              type="text"
              inputMode="numeric"
              value={budgetInput}
              onChange={(e) => setBudgetInput(e.target.value)}
              disabled={isLoading}
              placeholder="Auto-detected"
              className="num-tabular h-8 w-36 rounded-lg border border-[#E5E5E0] bg-[#F7F7F5] px-2.5 font-mono text-xs text-[#141413] placeholder:font-sans placeholder:text-[#8A8882] focus:border-teal-700 focus:bg-white focus:outline-none"
            />
          </div>

          <div className="flex items-center justify-between gap-3 sm:justify-end">
            <span className="hidden text-[11px] text-[#8A8882] md:inline">
              Ctrl + Enter to run
            </span>
            <button
              type="submit"
              disabled={isLoading || goalPrompt.trim().length < 5}
              className="inline-flex h-9 w-full items-center justify-center gap-2 rounded-lg bg-[#141413] px-4 text-[13px] font-medium text-white transition hover:bg-[#2A2A28] disabled:cursor-not-allowed disabled:bg-[#8A8882] sm:w-auto"
            >
              {isLoading ? (
                <>
                  <Loader2
                    className="h-4 w-4 animate-spin"
                    strokeWidth={1.75}
                  />
                  Solving plan...
                </>
              ) : (
                <>
                  {hasActivePlan ? "Regenerate Plan" : "Build Plan"}
                  <ArrowRight className="h-4 w-4" strokeWidth={1.75} />
                </>
              )}
            </button>
          </div>
        </div>
      </form>

      {/* Starter Briefs — clean understated chips */}
      <div className="mt-4">
        <p className="mb-2 text-[11px] font-medium text-[#8A8882]">
          Try a sample brief
        </p>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {STARTER_BRIEFS.map((brief) => (
            <button
              key={brief.label}
              type="button"
              disabled={isLoading}
              onClick={() => handleSelectStarter(brief)}
              className="group flex items-center justify-between gap-2 rounded-lg border border-[#E5E5E0] bg-white px-3 py-2.5 text-left transition hover:border-[#D4D4CD] hover:bg-[#F1F1EE]/60 disabled:opacity-50"
            >
              <span className="truncate text-xs font-medium text-[#141413]">
                {brief.label}
              </span>
              <span className="num-tabular shrink-0 font-mono text-[11px] text-[#575652] group-hover:text-teal-700">
                {brief.tag} &rarr;
              </span>
            </button>
          ))}
        </div>
      </div>

      {/* Subtle Credibility Footnote (Initial Entry Only) */}
      {!hasActivePlan && (
        <div className="mt-8 flex flex-wrap items-center justify-start gap-x-4 gap-y-1.5 border-t border-[#E5E5E0] pt-4 text-[11px] text-[#8A8882] sm:justify-center">
          <span>197 anonymized YouTube creators</span>
          <span aria-hidden="true">&middot;</span>
          <span>Strict pre-T0 cutoff (2026-11-24)</span>
          <span aria-hidden="true">&middot;</span>
          <span>Calibrated 80% Split CQR intervals</span>
          <span aria-hidden="true">&middot;</span>
          <span>HiGHS MILP solver</span>
        </div>
      )}
    </section>
  );
}
