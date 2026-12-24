"use client";

/**
 * Module Purpose:
 *   Primary Spend It Right interactive decision workspace assembling the
 *   zero-form campaign goal bar, portfolio KPI & live diff strip, 3-agent
 *   creator allocation cards, Runner-Up swap table, grounded Co-Pilot pushback
 *   sidebar, Creator Spotlight & Approval Brief modals, Validation Drawer, and
 *   Catalog & Trends Explorer tab.
 *
 * Layer:
 *   Frontend App Router — Main Workspace Page (Phase 5.4)
 *
 * Inputs & Outputs:
 *   Inputs:
 *     - User campaign goals, pushback prompts, filter selections, and swap clicks
 *     - Live JSON responses from FastAPI /api/v1 endpoints
 *   Outputs:
 *     - End-to-end interactive planning, pushback, diffing, and audit UI.
 *
 * Key Design Decisions / Guardrails:
 *   1. Stateless-Resilient Pushback: Always forwards both plan_id and client
 *      copies of current_constraints / previous_plan so free-tier backend
 *      restarts never lose active session diffs.
 *   2. Single-Action Coordination: All card/table actions (Exclude, Swap In,
 *      Ask "Why Not?") route cleanly through the grounded pushback endpoint so
 *      every mutation produces an auditable chat turn and a live diff banner.
 */

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Compass,
  LayoutDashboard,
  ShieldCheck,
  Sparkles,
} from "lucide-react";

import { AllocationCard } from "@/components/AllocationCard";
import { ApprovalBriefModal } from "@/components/ApprovalBriefModal";
import { CatalogExplorer } from "@/components/CatalogExplorer";
import { CreatorSpotlightModal } from "@/components/CreatorSpotlightModal";
import { GoalPromptBar } from "@/components/GoalPromptBar";
import { PlanSummaryStrip } from "@/components/PlanSummaryStrip";
import {
  PushbackChatPanel,
  type CopilotMessageItem,
} from "@/components/PushbackChatPanel";
import { RunnerUpsTable } from "@/components/RunnerUpsTable";
import { ValidationDrawer } from "@/components/ValidationDrawer";
import {
  fetchCreatorSpotlight,
  fetchHealth,
  generateCampaignPlan,
  sendPlanPushback,
} from "@/lib/api";
import { formatInr, formatViewsCompact } from "@/lib/format";
import type {
  CampaignPlanResponse,
  ChatTurn,
  CreatorSpotlight,
  HealthStatusResponse,
} from "@/types/api";

type WorkspaceTab = "planner" | "catalog";

/** Create a unique client-side message identifier for React keys. */
function makeMessageId(prefix: string): string {
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

/**
 * Main Spend It Right interactive workspace page.
 */
export default function HomePage() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("planner");
  const [health, setHealth] = useState<HealthStatusResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [goalPrompt, setGoalPrompt] = useState<string>("");
  const [activePlan, setActivePlan] = useState<CampaignPlanResponse | null>(
    null,
  );
  const [messages, setMessages] = useState<CopilotMessageItem[]>([]);

  const [isGenerating, setIsGenerating] = useState<boolean>(false);
  const [isPushingBack, setIsPushingBack] = useState<boolean>(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const [spotlight, setSpotlight] = useState<CreatorSpotlight | null>(null);
  const [isBriefOpen, setIsBriefOpen] = useState<boolean>(false);
  const [isValidationOpen, setIsValidationOpen] = useState<boolean>(false);

  // Probe FastAPI backend readiness once on initial mount
  useEffect(() => {
    let cancelled = false;
    async function probeBackend(): Promise<void> {
      try {
        const res = await fetchHealth();
        if (!cancelled) {
          setHealth(res);
          setHealthError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setHealthError(
            err instanceof Error
              ? err.message
              : "Backend API unreachable. Start FastAPI on port 8000.",
          );
        }
      }
    }
    void probeBackend();
    return () => {
      cancelled = true;
    };
  }, []);

  // Largest upper-bound view count across booked creators for proportional CQR bars
  const maxPlanHighViews = useMemo(() => {
    if (!activePlan || activePlan.allocations.length === 0) {
      return 100_000;
    }
    return Math.max(
      ...activePlan.allocations.map((item) => item.expected_views_high),
      100_000,
    );
  }, [activePlan]);

  /** Generate a fresh spending plan from a plain-language goal prompt. */
  const handleGeneratePlan = useCallback(
    async (prompt: string, budgetOverride: number | null): Promise<void> => {
      setIsGenerating(true);
      setErrorBanner(null);
      setActiveTab("planner");

      try {
        const plan = await generateCampaignPlan({
          goal_prompt: prompt,
          budget_inr: budgetOverride,
        });
        setActivePlan(plan);
        setMessages([
          {
            id: makeMessageId("sys"),
            role: "assistant",
            content:
              `Built plan ${plan.plan_id}: allocated ${formatInr(plan.summary.total_spend_inr)} ` +
              `(simulated) across ${plan.summary.num_creators} creators (${plan.summary.total_posts} posts) ` +
              `for ${formatViewsCompact(plan.summary.total_views_med)} median expected views ` +
              `(80% band: ${formatViewsCompact(plan.summary.total_views_low)}–${formatViewsCompact(plan.summary.total_views_high)}).\n\n` +
              "Push back below to cut budget, avoid flagged creators, swap in runner-ups, or ask why any creator was picked or skipped.",
            groundingNote:
              "All reach ranges, trust checks, trend forecasts, and simulated INR rates come from trained ML artifacts and HiGHS MILP.",
          },
        ]);
      } catch (err) {
        setErrorBanner(
          err instanceof Error
            ? err.message
            : "Could not generate campaign plan. Check that the backend API is running.",
        );
      } finally {
        setIsGenerating(false);
      }
    },
    [],
  );

  /** Send a grounded pushback message (or quick action) to the Co-Pilot. */
  const handlePushback = useCallback(
    async (userMessage: string): Promise<void> => {
      if (!activePlan || isPushingBack || isGenerating) {
        return;
      }

      setActiveTab("planner");
      setIsPushingBack(true);
      setErrorBanner(null);

      const userTurn: CopilotMessageItem = {
        id: makeMessageId("usr"),
        role: "user",
        content: userMessage,
      };
      setMessages((prev) => [...prev, userTurn]);

      // Build compact recent history window for multi-turn Co-Pilot context
      const recentHistory: ChatTurn[] = messages.slice(-6).map((item) => ({
        role: item.role,
        content: item.content,
      }));

      try {
        const res = await sendPlanPushback({
          plan_id: activePlan.plan_id,
          message: userMessage,
          current_goal_prompt: activePlan.goal_prompt,
          current_constraints: activePlan.constraints_used,
          previous_plan: activePlan,
          history: recentHistory,
        });

        if (res.updated_plan) {
          setActivePlan(res.updated_plan);
        }
        if (res.creator_spotlight) {
          setSpotlight(res.creator_spotlight);
        }

        const assistantTurn: CopilotMessageItem = {
          id: makeMessageId("ast"),
          role: "assistant",
          content: res.reply_markdown,
          action: res.action,
          groundingNote: res.grounding_note,
        };
        setMessages((prev) => [...prev, assistantTurn]);
      } catch (err) {
        const detail =
          err instanceof Error
            ? err.message
            : "Pushback request failed. Verify the backend API is reachable.";
        setErrorBanner(detail);
        setMessages((prev) => [
          ...prev,
          {
            id: makeMessageId("err"),
            role: "assistant",
            content: `Could not complete that update: ${detail}`,
          },
        ]);
      } finally {
        setIsPushingBack(false);
      }
    },
    [activePlan, isPushingBack, isGenerating, messages],
  );

  /** Open the 3-agent spotlight modal for any creator handle or ID. */
  const handleInspectCreator = useCallback(
    async (displayHandle: string): Promise<void> => {
      setErrorBanner(null);
      try {
        const data = await fetchCreatorSpotlight(
          displayHandle,
          activePlan?.plan_id,
        );
        setSpotlight(data);
      } catch (err) {
        setErrorBanner(
          err instanceof Error
            ? err.message
            : `Failed to inspect creator ${displayHandle}.`,
        );
      }
    },
    [activePlan],
  );

  const isBusy = isGenerating || isPushingBack;

  return (
    <div className="min-h-screen bg-slate-50">
      {/* Top Navigation & System Readiness Header */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur-xs">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-blue-600 text-white shadow-sm">
              <Sparkles className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-slate-900">
                Spend It Right
              </h1>
              <p className="text-[11px] text-slate-500">
                Multi-Agent Creator Campaign Co-Pilot &bull; HiGHS MILP + 80%
                CQR
              </p>
            </div>
          </div>

          {/* Workspace Mode Switcher + Validation & Health Badges */}
          <div className="flex flex-wrap items-center gap-2">
            <nav
              aria-label="Workspace Views"
              className="inline-flex rounded-xl border border-slate-200 bg-slate-100/80 p-0.5 text-xs"
            >
              <button
                type="button"
                onClick={() => setActiveTab("planner")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-semibold transition ${
                  activeTab === "planner"
                    ? "bg-white text-slate-900 shadow-xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                <LayoutDashboard className="h-3.5 w-3.5" />
                Campaign Planner
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("catalog")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-semibold transition ${
                  activeTab === "catalog"
                    ? "bg-white text-slate-900 shadow-xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                <Compass className="h-3.5 w-3.5" />
                Catalog &amp; Trends
              </button>
            </nav>

            <button
              type="button"
              onClick={() => setIsValidationOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-1.5 text-xs font-semibold text-emerald-800 transition hover:bg-emerald-100"
            >
              <ShieldCheck className="h-3.5 w-3.5 text-emerald-600" />
              Validation Report
            </button>

            {health ? (
              <span
                title={`Models loaded: ${Object.keys(health.models_loaded).join(", ")}`}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-[11px] font-medium text-slate-600"
              >
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
                API Ready ({health.num_creators} creators)
              </span>
            ) : healthError ? (
              <span className="inline-flex items-center gap-1.5 rounded-xl border border-rose-200 bg-rose-50 px-2.5 py-1.5 text-[11px] font-semibold text-rose-700">
                <AlertCircle className="h-3.5 w-3.5" />
                API Offline
              </span>
            ) : null}
          </div>
        </div>
      </header>

      {/* Main Content Container */}
      <main className="mx-auto max-w-7xl space-y-5 px-4 py-5 sm:px-6">
        {/* Global API / Connection Error Banner */}
        {(errorBanner || healthError) && (
          <div
            role="alert"
            className="flex items-start gap-2.5 rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-900"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            <div>
              <p className="font-semibold">
                {errorBanner ?? "Backend API Connection Required"}
              </p>
              {healthError && !errorBanner && (
                <p className="mt-0.5 text-rose-800/90">
                  {healthError} Start FastAPI locally with:{" "}
                  <code className="rounded bg-rose-100 px-1.5 py-0.5 font-mono">
                    uvicorn backend.app.main:app --reload --port 8000
                  </code>
                </p>
              )}
            </div>
          </div>
        )}

        {activeTab === "planner" ? (
          <>
            {/* Zero-Form Goal Prompt Input */}
            <GoalPromptBar
              goalPrompt={goalPrompt}
              onGoalPromptChange={setGoalPrompt}
              onSubmitGoal={(prompt, budgetOverride) => {
                void handleGeneratePlan(prompt, budgetOverride);
              }}
              isLoading={isGenerating}
              activeConstraints={activePlan?.constraints_used ?? null}
              interpretedBrief={activePlan?.interpreted_brief ?? null}
            />

            {activePlan ? (
              <div className="space-y-5">
                {/* KPI Strip, Live Diff Banner & Risks */}
                <PlanSummaryStrip
                  plan={activePlan}
                  onOpenApprovalBrief={() => setIsBriefOpen(true)}
                  onOpenValidation={() => setIsValidationOpen(true)}
                />

                {/* Split Workspace: Creator Roster + Runner-Ups (Left) & Pushback Chat (Right) */}
                <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
                  <div className="space-y-5 lg:col-span-8">
                    <section
                      aria-label="Recommended Creator Roster"
                      className="space-y-3"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <h2 className="text-sm font-bold text-slate-900">
                          Recommended Creator Allocations (
                          {activePlan.allocations.length})
                        </h2>
                        <span className="text-xs text-slate-500">
                          Sorted by simulated spend &bull; Conflict policies
                          applied automatically
                        </span>
                      </div>

                      {activePlan.allocations.map((allocation) => (
                        <AllocationCard
                          key={allocation.creator_id}
                          allocation={allocation}
                          maxPlanHighViews={maxPlanHighViews}
                          onInspectCreator={(handle) => {
                            void handleInspectCreator(handle);
                          }}
                          onExcludeCreator={(handle) => {
                            void handlePushback(
                              `Exclude ${handle} from the plan`,
                            );
                          }}
                          isBusy={isBusy}
                        />
                      ))}
                    </section>

                    <RunnerUpsTable
                      runnerUps={activePlan.runner_ups}
                      onInspectCreator={(handle) => {
                        void handleInspectCreator(handle);
                      }}
                      onAskWhyNot={(handle) => {
                        void handlePushback(
                          `Why is ${handle} not in the plan?`,
                        );
                      }}
                      onSwapInCreator={(handle) => {
                        void handlePushback(`Lock ${handle} into the plan`);
                      }}
                      isBusy={isBusy}
                    />
                  </div>

                  <div className="lg:col-span-4">
                    <PushbackChatPanel
                      messages={messages}
                      activePlan={activePlan}
                      isSending={isPushingBack}
                      onSendMessage={(msg) => {
                        void handlePushback(msg);
                      }}
                    />
                  </div>
                </div>
              </div>
            ) : (
              /* Clean Onboarding State Before First Plan Generation */
              <section className="rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center">
                <Sparkles className="mx-auto h-8 w-8 text-blue-600" />
                <h2 className="mt-3 text-lg font-bold text-slate-900">
                  Turn a campaign goal into a risk-calibrated INR spending plan
                </h2>
                <p className="mx-auto mt-1.5 max-w-xl text-xs leading-relaxed text-slate-500">
                  Pick one of the starter briefs above or type your own goal.
                  Spend It Right runs <strong>Trend Scout</strong> (4-week
                  Holt-Winters), <strong>Influencer Intel</strong> (LightGBM +
                  80% Split CQR), and <strong>Campaign Auditor</strong>{" "}
                  (Isolation Forest + brand fit) through a{" "}
                  <strong>HiGHS MILP</strong> budget solver in seconds.
                </p>
              </section>
            )}
          </>
        ) : (
          /* Secondary Tab: Anonymized Creator Catalog & Trend Scout Forecasts */
          <CatalogExplorer
            hasActivePlan={activePlan !== null}
            onInspectCreator={(handle) => {
              void handleInspectCreator(handle);
            }}
            onLockIntoPlan={(handle) => {
              void handlePushback(`Lock ${handle} into the plan`);
            }}
            isBusy={isBusy}
          />
        )}
      </main>

      {/* Modals & Drawers */}
      <CreatorSpotlightModal
        spotlight={spotlight}
        onClose={() => setSpotlight(null)}
        onLockIntoPlan={(handle) => {
          void handlePushback(`Lock ${handle} into the plan`);
        }}
        onExcludeFromPlan={(handle) => {
          void handlePushback(`Exclude ${handle} from the plan`);
        }}
        isBusy={isBusy}
      />

      {activePlan && (
        <ApprovalBriefModal
          isOpen={isBriefOpen}
          planId={activePlan.plan_id}
          markdownBrief={activePlan.approval_brief_markdown}
          onClose={() => setIsBriefOpen(false)}
        />
      )}

      <ValidationDrawer
        isOpen={isValidationOpen}
        onClose={() => setIsValidationOpen(false)}
      />
    </div>
  );
}
