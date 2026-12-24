"use client";

/**
 * Module Purpose:
 *   Interactive Co-Pilot pushback sidebar allowing brand managers to challenge
 *   the active spending plan in plain language (e.g., cut budget, drop flagged
 *   creators, ask why a creator was excluded) and review grounded tool actions.
 *
 * Layer:
 *   Frontend UI Component — Grounded Co-Pilot Conversation
 *
 * Inputs & Outputs:
 *   Inputs:
 *     - messages: ordered conversation log with optional action metadata
 *     - activePlan: current CampaignPlanResponse used to generate contextual chips
 *     - isSending: disables composer while the backend runs tools & HiGHS MILP
 *   Outputs:
 *     - Invokes onSendMessage(message) to trigger POST /api/v1/plans/pushback.
 *
 * Key Design Decisions / Guardrails:
 *   1. Action Transparency: Every assistant reply displays the exact tool action
 *      executed (`reoptimize`, `explain_creator`, `explain_plan`) and each
 *      applied constraint mutation alongside the grounding disclosure.
 *   2. Contextual Quick-Prompts: Dynamically references the active plan's budget
 *      and top runner-up handle so managers can test live pushback in one click.
 */

import type { FormEvent, KeyboardEvent } from "react";
import { useEffect, useRef, useState } from "react";
import {
  Bot,
  Loader2,
  MessageSquare,
  Send,
  ShieldCheck,
  Sparkles,
  User,
  Wrench,
} from "lucide-react";

import { formatInrCompact } from "@/lib/format";
import type { CampaignPlanResponse, PushbackActionSummary } from "@/types/api";

/** Single UI message item rendered inside the Co-Pilot pushback thread. */
export interface CopilotMessageItem {
  id: string;
  role: "user" | "assistant";
  content: string;
  action?: PushbackActionSummary;
  groundingNote?: string;
}

/** Props accepted by PushbackChatPanel. */
export interface PushbackChatPanelProps {
  messages: CopilotMessageItem[];
  activePlan: CampaignPlanResponse | null;
  isSending: boolean;
  onSendMessage: (message: string) => void;
}

/** Map backend action_type enum to a readable human label. */
function formatActionLabel(
  actionType: PushbackActionSummary["action_type"],
): string {
  switch (actionType) {
    case "reoptimize":
      return "MILP Re-Optimized";
    case "explain_creator":
      return "Creator Spotlight";
    case "compare_creator":
      return "Creator Comparison";
    case "explain_plan":
      return "Plan Breakdown";
    case "clarify":
      return "Clarification";
  }
}

/** Build context-aware one-click pushback prompts from the active plan. */
function buildQuickSuggestions(plan: CampaignPlanResponse | null): string[] {
  if (!plan) {
    return [];
  }

  const reducedBudget = Math.max(
    100_000,
    Math.round((plan.summary.budget_inr * 0.6) / 50_000) * 50_000,
  );
  const suggestions: string[] = [
    `Cut budget to ${formatInrCompact(reducedBudget)} and avoid flagged creators`,
    "Switch to a conservative risk profile for tighter reach certainty",
  ];

  const topRunnerUp = plan.runner_ups[0];
  if (topRunnerUp) {
    suggestions.unshift(
      `Why is ${topRunnerUp.display_handle} not in the plan?`,
    );
  }

  const flaggedAlloc = plan.allocations.find(
    (a) => a.auditor_signal.audit_status !== "Verified Consistent",
  );
  if (flaggedAlloc) {
    suggestions.push(`Drop ${flaggedAlloc.display_handle} from the plan`);
  } else {
    suggestions.push("What are the biggest downside risks in this plan?");
  }

  return suggestions.slice(0, 4);
}

/**
 * Renders the sticky grounded Co-Pilot pushback chat panel.
 */
export function PushbackChatPanel({
  messages,
  activePlan,
  isSending,
  onSendMessage,
}: PushbackChatPanelProps) {
  const [draft, setDraft] = useState<string>("");
  const scrollAnchorRef = useRef<HTMLDivElement | null>(null);

  // Keep the latest assistant response scrolled into view after each turn
  useEffect(() => {
    scrollAnchorRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, isSending]);

  const quickSuggestions = buildQuickSuggestions(activePlan);

  /** Submit trimmed pushback message and clear input box. */
  const submitDraft = (): void => {
    const trimmed = draft.trim();
    if (trimmed.length < 2 || isSending || !activePlan) {
      return;
    }
    setDraft("");
    onSendMessage(trimmed);
  };

  /** Handle form submit button click. */
  const handleFormSubmit = (event: FormEvent<HTMLFormElement>): void => {
    event.preventDefault();
    submitDraft();
  };

  /** Allow Enter to submit while preserving Shift+Enter for new lines. */
  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>): void => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitDraft();
    }
  };

  return (
    <aside
      aria-label="Co-Pilot Pushback Chat"
      className="flex h-[680px] flex-col rounded-2xl border border-slate-200 bg-white shadow-sm lg:sticky lg:top-6"
    >
      {/* Panel Header */}
      <div className="flex items-center justify-between border-b border-slate-100 px-4 py-3.5">
        <div className="flex items-center gap-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-blue-600 text-white">
            <MessageSquare className="h-4 w-4" />
          </div>
          <div>
            <h2 className="text-sm font-bold text-slate-900">
              Co-Pilot Pushback
            </h2>
            <p className="text-[11px] text-slate-500">
              Challenge picks, shift budget, or inspect trade-offs
            </p>
          </div>
        </div>
        <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 text-[10px] font-semibold text-emerald-700 ring-1 ring-emerald-200">
          <ShieldCheck className="h-3 w-3" />
          Grounded
        </span>
      </div>

      {/* Scrollable Conversation Thread */}
      <div className="flex-1 space-y-3 overflow-y-auto px-4 py-3.5">
        {messages.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center text-center">
            <Sparkles className="h-7 w-7 text-blue-500/70" />
            <p className="mt-2 text-sm font-semibold text-slate-800">
              Ready for your pushback
            </p>
            <p className="mt-1 max-w-xs text-xs text-slate-500">
              Generate a plan first, then ask why a creator was skipped, cut the
              budget, change risk appetite, or swap creators live.
            </p>
          </div>
        ) : (
          messages.map((msg) => {
            const isUser = msg.role === "user";
            return (
              <div
                key={msg.id}
                className={`flex gap-2.5 ${isUser ? "justify-end" : "justify-start"}`}
              >
                {!isUser && (
                  <div className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-slate-900 text-white">
                    <Bot className="h-3.5 w-3.5" />
                  </div>
                )}

                <div
                  className={`max-w-[88%] rounded-2xl px-3.5 py-2.5 text-xs leading-relaxed ${
                    isUser
                      ? "bg-blue-600 text-white"
                      : "border border-slate-200 bg-slate-50 text-slate-800"
                  }`}
                >
                  {/* Executed Backend Action Audit Strip */}
                  {!isUser && msg.action && (
                    <div className="mb-2 flex flex-wrap items-center gap-1.5 border-b border-slate-200/80 pb-1.5">
                      <span className="inline-flex items-center gap-1 rounded-md bg-white px-2 py-0.5 text-[10px] font-semibold text-slate-700 ring-1 ring-slate-200">
                        <Wrench className="h-2.5 w-2.5 text-blue-600" />
                        {formatActionLabel(msg.action.action_type)}
                      </span>
                      {msg.action.applied_changes.map((chg) => (
                        <span
                          key={chg}
                          className="rounded-md bg-indigo-50 px-2 py-0.5 text-[10px] font-medium text-indigo-700"
                        >
                          {chg}
                        </span>
                      ))}
                    </div>
                  )}

                  {/* Preserves line breaks & bullet lists cleanly without unsafe HTML */}
                  <div className="whitespace-pre-wrap break-words">
                    {msg.content}
                  </div>

                  {!isUser && msg.groundingNote && (
                    <p className="mt-2 border-t border-slate-200/70 pt-1.5 text-[10px] text-slate-500">
                      {msg.groundingNote}
                    </p>
                  )}
                </div>

                {isUser && (
                  <div className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-blue-100 text-blue-700">
                    <User className="h-3.5 w-3.5" />
                  </div>
                )}
              </div>
            );
          })
        )}

        {isSending && (
          <div className="flex items-center gap-2 text-xs text-slate-500">
            <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-600" />
            <span>Running agents &amp; HiGHS optimizer...</span>
          </div>
        )}
        <div ref={scrollAnchorRef} />
      </div>

      {/* Contextual Quick-Pushback Suggestions */}
      {quickSuggestions.length > 0 && (
        <div className="border-t border-slate-100 bg-slate-50/70 px-3.5 py-2.5">
          <p className="mb-1.5 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
            Quick Pushback
          </p>
          <div className="flex flex-wrap gap-1.5">
            {quickSuggestions.map((prompt) => (
              <button
                key={prompt}
                type="button"
                disabled={isSending}
                onClick={() => onSendMessage(prompt)}
                className="rounded-full border border-slate-200 bg-white px-2.5 py-1 text-left text-[11px] font-medium text-slate-700 transition hover:border-blue-300 hover:bg-blue-50 hover:text-blue-700 disabled:opacity-50"
              >
                {prompt}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Composer Footer */}
      <form
        onSubmit={handleFormSubmit}
        className="border-t border-slate-200 p-3"
      >
        <div className="flex items-end gap-2">
          <textarea
            rows={2}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={isSending || !activePlan}
            placeholder={
              activePlan
                ? "Ask 'Why not GlowLab_05?' or 'Cut budget to 6 lakh'..."
                : "Generate a spending plan to unlock Co-Pilot pushback..."
            }
            className="flex-1 resize-none rounded-xl border border-slate-300 bg-slate-50/60 px-3 py-2 text-xs text-slate-900 placeholder:text-slate-400 focus:border-blue-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blue-500/20 disabled:opacity-60"
          />
          <button
            type="submit"
            disabled={isSending || !activePlan || draft.trim().length < 2}
            aria-label="Send pushback message"
            className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-blue-600 text-white shadow-sm transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-slate-300"
          >
            {isSending ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Send className="h-4 w-4" />
            )}
          </button>
        </div>
      </form>
    </aside>
  );
}
