"use client";

/**
 * Module Purpose:
 *   Displays the solver-generated Markdown executive approval brief with
 *   one-click Copy to Clipboard and Download (.md) export so brand managers
 *   can share grounded spending plans directly with stakeholders.
 *
 * Layer:
 *   Frontend UI Component — Stakeholder Brief Export Modal
 *
 * Inputs & Outputs:
 *   Inputs:
 *     - isOpen: controls modal visibility
 *     - planId: active plan identifier used for naming downloaded file
 *     - markdownBrief: deterministic Markdown brief from CampaignPlanResponse
 *     - onClose: callback to dismiss the modal
 *   Outputs:
 *     - Copies Markdown text to clipboard or triggers a browser .md download.
 *
 * Key Design Decisions / Guardrails:
 *   1. Zero-Hallucination Output: Displays `approval_brief_markdown` verbatim
 *      from the Python HiGHS solver so exported figures match UI KPIs 100%.
 *   2. Safe Browser Export: Cleans up temporary object URLs immediately after
 *      download to avoid memory leaks.
 */

import { useEffect, useState } from "react";
import { Check, Copy, Download, FileText, Info, X } from "lucide-react";

/** Props accepted by ApprovalBriefModal. */
export interface ApprovalBriefModalProps {
  isOpen: boolean;
  planId: string;
  markdownBrief: string;
  onClose: () => void;
}

/**
 * Renders the stakeholder Approval Brief viewer and export modal.
 */
export function ApprovalBriefModal({
  isOpen,
  planId,
  markdownBrief,
  onClose,
}: ApprovalBriefModalProps) {
  const [copied, setCopied] = useState<boolean>(false);

  // Dismiss modal on Escape key press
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

  /** Copy the raw Markdown approval brief to the user's clipboard. */
  const handleCopy = async (): Promise<void> => {
    try {
      await navigator.clipboard.writeText(markdownBrief);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false);
    }
  };

  /** Trigger a local .md file download named after the active plan ID. */
  const handleDownload = (): void => {
    const blob = new Blob([markdownBrief], {
      type: "text/markdown;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `spend-it-right-${planId}.md`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Stakeholder Campaign Approval Brief"
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        className="flex max-h-[88vh] w-full max-w-3xl flex-col rounded-2xl border border-slate-200 bg-white shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-100 px-5 py-4">
          <div className="flex items-center gap-2">
            <FileText className="h-5 w-5 text-blue-600" />
            <div>
              <h2 className="text-base font-bold text-slate-900">
                Stakeholder Approval Brief
              </h2>
              <p className="text-xs text-slate-500">
                Plan ID: {planId} &bull; Deterministic solver export
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close approval brief modal"
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-100 hover:text-slate-700"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Markdown Preview Body */}
        <div className="flex-1 overflow-y-auto px-5 py-4">
          <div className="mb-3 flex items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600">
            <Info className="h-4 w-4 shrink-0 text-blue-600" />
            <span>
              Ready to paste into Notion, Slack, or email. All figures match the
              HiGHS MILP allocation and include simulated-pricing disclosures.
            </span>
          </div>

          <pre className="overflow-x-auto whitespace-pre-wrap rounded-xl border border-slate-200 bg-slate-950 p-4 font-mono text-xs leading-relaxed text-slate-100">
            {markdownBrief}
          </pre>
        </div>

        {/* Action Footer */}
        <div className="flex flex-wrap items-center justify-end gap-2 border-t border-slate-100 px-5 py-3.5">
          <button
            type="button"
            onClick={onClose}
            className="rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
          >
            Close
          </button>
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-800 transition hover:bg-slate-50"
          >
            {copied ? (
              <>
                <Check className="h-3.5 w-3.5 text-emerald-600" />
                Copied!
              </>
            ) : (
              <>
                <Copy className="h-3.5 w-3.5" />
                Copy Markdown
              </>
            )}
          </button>
          <button
            type="button"
            onClick={handleDownload}
            className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-slate-700"
          >
            <Download className="h-3.5 w-3.5" />
            Download .md
          </button>
        </div>
      </div>
    </div>
  );
}
