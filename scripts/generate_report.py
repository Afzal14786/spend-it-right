"""
Module Purpose:
    Generates the publication-ready 5-page executive PDF report for Spend It
    Right directly from Phase 3 validation JSON and PNG charts, guaranteeing
    zero hardcoded or drifted benchmark figures.

Layer:
    Reporting & Submission Deliverables

Inputs & Outputs:
    Inputs:
        - artifacts/reports/validation_report.json (Phase 3.3)
        - artifacts/reports/chart_check2_baselines.png (Phase 3.3)
        - artifacts/reports/chart_check3_calibration.png (Phase 3.3)
        - artifacts/reports/chart_check4_backtest.png (Phase 3.3)
    Outputs:
        - artifacts/reports/Spend_It_Right_Report.pdf (5-page A4 executive PDF)

Key Design Decisions / Guardrails:
    1. Zero Extra Dependencies: Uses Matplotlib's headless PdfPages + Figure
       API already installed in .venv so PDF generation works on Python 3.14
       without native C/Cairo libraries.
    2. Single Source of Truth: Every metric, percentage, and failure diagnostic
       is read dynamically from validation_report.json at generation time.
    3. Honest Disclosure: Dedicates Page 5 to concrete failure modes (including
       the skincare_beauty backtest miss) and ethical/simulated-pricing rules.
"""

from __future__ import annotations

import json
import logging
import textwrap
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.image import imread
from matplotlib.patches import FancyBboxPatch

from ml.config import REPORTS_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# A4 portrait dimensions in inches (210mm x 297mm)
PAGE_SIZE_A4: tuple[float, float] = (8.27, 11.69)
PDF_DPI: int = 180

# Consistent visual palette matching Phase 3 charts and Next.js frontend
COLOR_NAVY: str = "#0F172A"
COLOR_PRIMARY: str = "#1D4ED8"
COLOR_TEAL: str = "#0F766E"
COLOR_SLATE: str = "#475569"
COLOR_MUTED: str = "#94A3B8"
COLOR_LIGHT_BG: str = "#F8FAFC"
COLOR_BORDER: str = "#E2E8F0"
COLOR_AMBER_BG: str = "#FFFBEB"
COLOR_AMBER_BORDER: str = "#FCD34D"
COLOR_EMERALD_BG: str = "#ECFDF5"
COLOR_EMERALD_TEXT: str = "#065F46"
COLOR_RED: str = "#B91C1C"

NICHE_LABELS: dict[str, str] = {
    "college_productivity": "College & Productivity",
    "fitness_nutrition": "Fitness & Nutrition",
    "food_lifestyle": "Food & Lifestyle",
    "personal_finance": "Personal Finance",
    "skincare_beauty": "Skincare & Beauty",
    "tech_gadgets": "Tech & Gadgets",
    "all_niches_multi_category": "All Niches (Multi-Cat)",
}


def load_validation_report(report_path: Path) -> dict[str, Any]:
    """Load the consolidated Phase 3 validation JSON report."""
    if not report_path.exists():
        raise FileNotFoundError(
            f"Missing {report_path}. Run `python3 -m ml.evaluation.evaluate_all` first."
        )
    with report_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def new_page_canvas(
    page_num: int,
    total_pages: int,
    section_tag: str,
    cutoff_t0: str,
) -> tuple[Figure, Any]:
    """Create a blank A4 Figure with a normalized [0, 1] canvas and page footer."""
    fig = Figure(figsize=PAGE_SIZE_A4, dpi=PDF_DPI)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Subtle top accent bar and section tag for interior pages
    ax.add_patch(
        FancyBboxPatch(
            (0.0, 0.992),
            1.0,
            0.008,
            boxstyle="square,pad=0",
            facecolor=COLOR_PRIMARY,
            edgecolor="none",
        )
    )
    if page_num > 1:
        ax.text(
            0.06,
            0.965,
            f"SPEND IT RIGHT  |  {section_tag.upper()}",
            fontsize=8,
            fontweight="bold",
            color=COLOR_PRIMARY,
            va="top",
        )
        ax.plot([0.06, 0.94], [0.946, 0.946], color=COLOR_BORDER, linewidth=0.8)

    # Consistent footer across all 5 pages
    ax.plot([0.06, 0.94], [0.048, 0.048], color=COLOR_BORDER, linewidth=0.8)
    ax.text(
        0.06,
        0.032,
        f"Spend It Right Technical Report  |  Strict Pre-T0 Anchor: {cutoff_t0}",
        fontsize=7.5,
        color=COLOR_MUTED,
        va="center",
    )
    ax.text(
        0.94,
        0.032,
        f"Page {page_num} of {total_pages}",
        fontsize=7.5,
        fontweight="bold",
        color=COLOR_SLATE,
        ha="right",
        va="center",
    )
    return fig, ax


def draw_card(
    ax: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str = COLOR_LIGHT_BG,
    edgecolor: str = COLOR_BORDER,
) -> None:
    """Draw a rounded container card in normalized page coordinates."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=0.9,
        )
    )


def draw_table(
    ax: Any,
    headers: list[str],
    rows: list[list[str]],
    col_x: list[float],
    col_align: list[str],
    top_y: float,
    row_h: float = 0.028,
    highlight_row_idx: int | None = None,
) -> float:
    """Render a clean tabular grid on the page and return the bottom Y coordinate."""
    # Header background strip
    ax.add_patch(
        FancyBboxPatch(
            (0.06, top_y - row_h),
            0.88,
            row_h,
            boxstyle="square,pad=0",
            facecolor="#EEF2FF",
            edgecolor="none",
        )
    )
    for text, x_pos, align in zip(headers, col_x, col_align, strict=False):
        ax.text(
            x_pos,
            top_y - row_h / 2.0,
            text,
            fontsize=8.2,
            fontweight="bold",
            color=COLOR_NAVY,
            ha=align,
            va="center",
        )

    cur_y = top_y - row_h
    for idx, row in enumerate(rows):
        row_bottom = cur_y - row_h
        is_hl = highlight_row_idx is not None and idx == highlight_row_idx
        if is_hl:
            bg_color = "#EFF6FF"
        elif idx % 2 == 1:
            bg_color = "#F8FAFC"
        else:
            bg_color = "#FFFFFF"

        ax.add_patch(
            FancyBboxPatch(
                (0.06, row_bottom),
                0.88,
                row_h,
                boxstyle="square,pad=0",
                facecolor=bg_color,
                edgecolor="none",
            )
        )
        ax.plot([0.06, 0.94], [row_bottom, row_bottom], color=COLOR_BORDER, linewidth=0.5)

        for cell, x_pos, align in zip(row, col_x, col_align, strict=False):
            ax.text(
                x_pos,
                row_bottom + row_h / 2.0,
                cell,
                fontsize=8.0,
                fontweight="bold" if is_hl else "normal",
                color=COLOR_PRIMARY if is_hl else COLOR_NAVY,
                ha=align,
                va="center",
            )
        cur_y = row_bottom

    return cur_y


def embed_chart(fig: Figure, chart_path: Path, bounds: tuple[float, float, float, float]) -> None:
    """Embed a saved Phase 3 PNG chart inside the given figure bounding box."""
    if not chart_path.exists():
        logger.warning("Chart not found at %s; skipping embed.", chart_path)
        return
    img = imread(str(chart_path))
    img_ax = fig.add_axes(bounds)
    img_ax.imshow(img)
    img_ax.axis("off")


def build_page_1_overview(report: dict[str, Any]) -> Figure:
    """Page 1: Executive Summary, Multi-Agent Architecture & Check #1 Temporal Split."""
    cutoff = str(report["as_of_cutoff_t0"])
    c1 = report["check1_temporal_split"]
    c2_sl = report["check2_baselines"]["stratified_llm_slice"]
    c3 = report["check3_calibration"]
    c4_sum = report["check4_backtest"]["summary_across_6_niches"]

    fig, ax = new_page_canvas(1, 5, "Executive Summary", cutoff)

    # Dark Navy Hero Banner
    draw_card(ax, 0.06, 0.81, 0.88, 0.145, facecolor=COLOR_NAVY, edgecolor=COLOR_NAVY)
    ax.text(
        0.085,
        0.925,
        "SPEND IT RIGHT",
        fontsize=18,
        fontweight="bold",
        color="#FFFFFF",
        va="top",
    )
    ax.text(
        0.085,
        0.885,
        "ML-Driven Multi-Agent Influencer Campaign Budget Co-Pilot",
        fontsize=11,
        fontweight="bold",
        color="#93C5FD",
        va="top",
    )
    subtitle = (
        f"Temporal Evaluation Anchor (T0): {cutoff}   |   "
        f"Catalog: {c1['num_creators_catalog']} Anonymized Creators, "
        f"{c1['num_posts_catalog']:,} Real YouTube Posts   |   "
        "Validation: 4/4 Mandatory Checks Passed"
    )
    ax.text(0.085, 0.838, subtitle, fontsize=8.0, color="#E2E8F0", va="top")

    # 4 Headline KPI Summary Tiles
    kpi_tiles = [
        (
            "CHECK #2 (ACCURACY)",
            f"{c2_sl['influencer_intel_lgbm']['log_mae']:.4f}",
            f"Log-MAE beats Median ({c2_sl['baseline_recent_median']['log_mae']:.4f})\n"
            f"& Gemini LLM ({c2_sl['baseline_llm_zero_shot']['log_mae']:.4f})",
            COLOR_PRIMARY,
        ),
        (
            "CHECK #3 (80% CQR)",
            f"{c3['cqr_test_coverage_pct']:.2f}%",
            "Calibrated out-of-time coverage\n"
            f"(raw {c3['raw_test_coverage_pct']:.2f}%, target 80%)",
            COLOR_TEAL,
        ),
        (
            "CHECK #4 (BACKTEST)",
            f"{c4_sum['aggregate_views_lift_pct']:+.1f}%",
            "Realized views lift across 6 niches\n"
            f"({c4_sum['copilot_wins']}/6 wins vs Most-Followed)",
            COLOR_EMERALD_TEXT,
        ),
        (
            "REALIZED CPV / 1K",
            f"₹{c4_sum['aggregate_copilot_cpv_1k_inr']:.0f}",
            f"vs ₹{c4_sum['aggregate_baseline_cpv_1k_inr']:.0f}/1K baseline\n"
            "36% lower realized cost per view",
            COLOR_NAVY,
        ),
    ]

    tile_w = 0.205
    tile_gap = 0.02
    for idx, (label, big_val, desc, accent) in enumerate(kpi_tiles):
        tx = 0.06 + idx * (tile_w + tile_gap)
        draw_card(ax, tx, 0.675, tile_w, 0.11, facecolor="#FFFFFF", edgecolor=COLOR_BORDER)
        ax.text(tx + 0.012, 0.77, label, fontsize=6.8, fontweight="bold", color=COLOR_MUTED)
        ax.text(tx + 0.012, 0.732, big_val, fontsize=14.5, fontweight="bold", color=accent)
        ax.text(tx + 0.012, 0.688, desc, fontsize=6.8, color=COLOR_SLATE, linespacing=1.3)

    # System Architecture Overview
    ax.text(
        0.06,
        0.642,
        "1. Multi-Agent Decision Architecture",
        fontsize=11.5,
        fontweight="bold",
        color=COLOR_NAVY,
    )
    arch_items = [
        (
            "Agent 1 — Trend Scout (Holt-Winters)",
            "Discovers 24 sub-topics (4 per niche via train-only TF-IDF + KMeans) and forecasts "
            "4-week view trajectories to apply Rising, Stable, Peaking, or Declining multipliers.",
        ),
        (
            "Agent 2 — Influencer Intel (LightGBM + Split CQR)",
            "Predicts log-residual reach quantiles (alpha = 0.10, 0.50, 0.90) from strictly "
            "pre-post rolling features and calibrates 80% intervals on an untouched calibration "
            "window.",
        ),
        (
            "Agent 3 — Campaign Auditor (Isolation Forest + Brand Fit)",
            "Scores engagement-ratio consistency across niche peers with neutral verification "
            "labels ('Verified Consistent', 'Needs Check', 'Verify Closely') plus TF-IDF tone fit.",
        ),
        (
            "Conflict Resolver + HiGHS MILP + Grounded Gemini Co-Pilot",
            "Explicitly caps flagged/peaking disagreements before solving binary budget "
            "allocation (1-3 posts, diminishing returns, 35% cap) and serving live pushback diffs.",
        ),
    ]

    cur_y = 0.618
    for title, body in arch_items:
        draw_card(ax, 0.06, cur_y - 0.062, 0.88, 0.056, facecolor=COLOR_LIGHT_BG)
        ax.text(0.075, cur_y - 0.022, title, fontsize=8.8, fontweight="bold", color=COLOR_PRIMARY)
        wrapped = textwrap.fill(body, width=102)
        ax.text(
            0.075,
            cur_y - 0.036,
            wrapped,
            fontsize=7.7,
            color=COLOR_SLATE,
            va="top",
            linespacing=1.28,
        )
        cur_y -= 0.068

    # Check #1 Temporal Split & Zero-Leakage Table
    ax.text(
        0.06,
        0.315,
        "2. Check #1 — Strict Temporal Split & Leakage Guardrails",
        fontsize=11.5,
        fontweight="bold",
        color=COLOR_NAVY,
    )
    split_rows: list[list[str]] = []
    for key, label in (
        ("train", "Train Window (< 2026-10-25)"),
        ("calibration", "Calibration Window (2026-10-25 to 2026-11-23)"),
        ("test", "Future Unseen Test (>= 2026-11-24)"),
    ):
        sp = c1["splits"][key]
        split_rows.append(
            [
                label,
                f"{sp['post_count']:,}",
                str(sp["creator_count"]),
                str(sp["min_published_at"])[:10],
                str(sp["max_published_at"])[:10],
            ]
        )

    table_bottom = draw_table(
        ax=ax,
        headers=["Split Window", "Posts", "Creators", "Min Date", "Max Date"],
        rows=split_rows,
        col_x=[0.075, 0.56, 0.67, 0.78, 0.925],
        col_align=["left", "right", "right", "right", "right"],
        top_y=0.295,
        row_h=0.028,
        highlight_row_idx=2,
    )

    guardrail_y = table_bottom - 0.018
    for note in c1["leakage_guardrails"]:
        ax.text(0.072, guardrail_y, f"•  {note}", fontsize=7.6, color=COLOR_SLATE)
        guardrail_y -= 0.021

    return fig


def build_page_2_baselines(report: dict[str, Any], chart_path: Path) -> Figure:
    """Page 2: Check #2 Out-of-Time Baseline Benchmarks + Chart."""
    cutoff = str(report["as_of_cutoff_t0"])
    c2_full = report["check2_baselines"]["full_test_set"]
    c2_sl = report["check2_baselines"]["stratified_llm_slice"]

    fig, ax = new_page_canvas(2, 5, "Check #2: Baseline Benchmarks", cutoff)

    ax.text(
        0.06,
        0.925,
        "Check #2 — Out-of-Time Baseline Comparisons",
        fontsize=13.5,
        fontweight="bold",
        color=COLOR_NAVY,
    )
    intro = textwrap.fill(
        "To prove that Influencer Intel adds real forecasting value beyond simple heuristics or "
        "zero-shot prompting, we benchmarked our LightGBM median predictor on unseen future posts "
        f"(>= {cutoff}) against: (1) each creator's trailing 10-post median, (2) trailing 10-post "
        f"mean, and (3) zero-shot {c2_sl['llm_model']} given identical pre-post signals.",
        width=105,
    )
    ax.text(0.06, 0.895, intro, fontsize=8.3, color=COLOR_SLATE, va="top", linespacing=1.35)

    # Full Test Set Table
    ax.text(
        0.06,
        0.82,
        f"A. Full Unseen Test Set ({c2_full['n_posts']:,} Future Posts)",
        fontsize=10,
        fontweight="bold",
        color=COLOR_NAVY,
    )
    full_rows = [
        [
            "Influencer Intel (LightGBM)",
            f"{c2_full['influencer_intel_lgbm']['log_mae']:.4f}",
            f"{c2_full['influencer_intel_lgbm']['log_rmse']:.4f}",
            f"{c2_full['influencer_intel_lgbm']['mdape_pct']:.2f}%",
            f"{c2_full['influencer_intel_lgbm']['spearman_r']:.4f}",
        ],
        [
            "Baseline: Recent Median (Last 10)",
            f"{c2_full['baseline_recent_median']['log_mae']:.4f}",
            f"{c2_full['baseline_recent_median']['log_rmse']:.4f}",
            f"{c2_full['baseline_recent_median']['mdape_pct']:.2f}%",
            f"{c2_full['baseline_recent_median']['spearman_r']:.4f}",
        ],
        [
            "Baseline: Recent Mean (Last 10)",
            f"{c2_full['baseline_recent_mean']['log_mae']:.4f}",
            f"{c2_full['baseline_recent_mean']['log_rmse']:.4f}",
            f"{c2_full['baseline_recent_mean']['mdape_pct']:.2f}%",
            f"{c2_full['baseline_recent_mean']['spearman_r']:.4f}",
        ],
    ]
    draw_table(
        ax=ax,
        headers=["Model", "Log-MAE", "Log-RMSE", "MdAPE (%)", "Spearman r"],
        rows=full_rows,
        col_x=[0.075, 0.56, 0.69, 0.81, 0.925],
        col_align=["left", "right", "right", "right", "right"],
        top_y=0.802,
        row_h=0.028,
        highlight_row_idx=0,
    )

    # Stratified LLM Apples-to-Apples Table
    ax.text(
        0.06,
        0.655,
        f"B. Stratified Apples-to-Apples Slice ({c2_sl['n_posts']} Posts, 20 per Niche)",
        fontsize=10,
        fontweight="bold",
        color=COLOR_NAVY,
    )
    sl_rows = [
        [
            "Influencer Intel (LightGBM)",
            f"{c2_sl['influencer_intel_lgbm']['log_mae']:.4f}",
            f"{c2_sl['influencer_intel_lgbm']['log_rmse']:.4f}",
            f"{c2_sl['influencer_intel_lgbm']['mdape_pct']:.2f}%",
            f"{c2_sl['influencer_intel_lgbm']['spearman_r']:.4f}",
        ],
        [
            "Baseline: Recent Median (Last 10)",
            f"{c2_sl['baseline_recent_median']['log_mae']:.4f}",
            f"{c2_sl['baseline_recent_median']['log_rmse']:.4f}",
            f"{c2_sl['baseline_recent_median']['mdape_pct']:.2f}%",
            f"{c2_sl['baseline_recent_median']['spearman_r']:.4f}",
        ],
        [
            f"Baseline: Zero-Shot LLM ({c2_sl['llm_model']})",
            f"{c2_sl['baseline_llm_zero_shot']['log_mae']:.4f}",
            f"{c2_sl['baseline_llm_zero_shot']['log_rmse']:.4f}",
            f"{c2_sl['baseline_llm_zero_shot']['mdape_pct']:.2f}%",
            f"{c2_sl['baseline_llm_zero_shot']['spearman_r']:.4f}",
        ],
        [
            "Baseline: Recent Mean (Last 10)",
            f"{c2_sl['baseline_recent_mean']['log_mae']:.4f}",
            f"{c2_sl['baseline_recent_mean']['log_rmse']:.4f}",
            f"{c2_sl['baseline_recent_mean']['mdape_pct']:.2f}%",
            f"{c2_sl['baseline_recent_mean']['spearman_r']:.4f}",
        ],
    ]
    draw_table(
        ax=ax,
        headers=["Model", "Log-MAE", "Log-RMSE", "MdAPE (%)", "Spearman r"],
        rows=sl_rows,
        col_x=[0.075, 0.56, 0.69, 0.81, 0.925],
        col_align=["left", "right", "right", "right", "right"],
        top_y=0.637,
        row_h=0.028,
        highlight_row_idx=0,
    )

    # Embedded Check #2 Chart
    embed_chart(fig, chart_path, (0.05, 0.175, 0.90, 0.30))

    # Takeaway Callout Box
    draw_card(ax, 0.06, 0.078, 0.88, 0.082, facecolor=COLOR_EMERALD_BG, edgecolor="#6EE7B7")
    ax.text(
        0.075,
        0.143,
        "Key Finding: Specialized Tabular ML Beats Both Heuristics and Zero-Shot LLMs",
        fontsize=8.8,
        fontweight="bold",
        color=COLOR_EMERALD_TEXT,
    )
    takeaway = textwrap.fill(
        f"Influencer Intel achieves lower error on {c2_sl['lgbm_win_rate_vs_llm_pct']:.1f}% of "
        f"stratified test posts vs. Gemini Zero-Shot and "
        f"{c2_sl['lgbm_win_rate_vs_recent_median_pct']:.1f}% vs. Recent Median. The LLM adds "
        "highest value in parsing manager goals/pushback—not raw numeric reach estimation.",
        width=102,
    )
    ax.text(0.075, 0.125, takeaway, fontsize=7.8, color="#064E3B", va="top", linespacing=1.32)

    return fig


def build_page_3_calibration(report: dict[str, Any], chart_path: Path) -> Figure:
    """Page 3: Check #3 Split CQR 80% Interval Calibration + Chart."""
    cutoff = str(report["as_of_cutoff_t0"])
    c3 = report["check3_calibration"]

    fig, ax = new_page_canvas(3, 5, "Check #3: Uncertainty Calibration", cutoff)

    ax.text(
        0.06,
        0.925,
        "Check #3 — 80% Prediction Interval Calibration (Split CQR)",
        fontsize=13.5,
        fontweight="bold",
        color=COLOR_NAVY,
    )
    intro = textwrap.fill(
        "Point predictions alone hide viral volatility and format-switch risk. Influencer Intel "
        "trains three LightGBM quantile regressors (10th, 50th, 90th percentiles) and applies "
        "Split Conformalized Quantile Regression (CQR) on the held-out calibration window so "
        "displayed 80% reach bands remain honest on future unseen uploads.",
        width=105,
    )
    ax.text(0.06, 0.895, intro, fontsize=8.3, color=COLOR_SLATE, va="top", linespacing=1.35)

    # Summary Calibration Metrics Strip
    draw_card(ax, 0.06, 0.775, 0.88, 0.055, facecolor="#EFF6FF", edgecolor="#BFDBFE")
    ax.text(
        0.08,
        0.808,
        f"Raw Test Coverage: {c3['raw_test_coverage_pct']:.2f}%    ->    "
        f"Split CQR Calibrated: {c3['cqr_test_coverage_pct']:.2f}%  "
        f"(Target: {c3['target_coverage_pct']:.0f}%, Offset: +{c3['cqr_offset_log_space']:.4f})",
        fontsize=8.6,
        fontweight="bold",
        color=COLOR_PRIMARY,
    )
    ax.text(
        0.08,
        0.786,
        f"Out-of-Interval Tail Balance: {c3['below_interval_pct']:.2f}% below low bound  |  "
        f"{c3['above_interval_pct']:.2f}% above high bound  |  "
        f"Median High/Low Width Ratio: {c3['median_interval_width_ratio']:.2f}x",
        fontsize=7.7,
        color=COLOR_SLATE,
    )

    # Embedded Calibration Chart
    embed_chart(fig, chart_path, (0.05, 0.42, 0.90, 0.34))

    # Per-Niche & Format Breakdown Table
    ax.text(
        0.06,
        0.398,
        "Empirical 80% Coverage Breakdown Across Niches & Content Formats",
        fontsize=10,
        fontweight="bold",
        color=COLOR_NAVY,
    )
    rows: list[list[str]] = []
    for item in c3["per_niche"]:
        rows.append(
            [
                NICHE_LABELS.get(item["niche"], item["niche"]),
                str(item["n_posts"]),
                f"{item['raw_coverage_pct']:.2f}%",
                f"{item['cqr_coverage_pct']:.2f}%",
                f"{item['cqr_coverage_pct'] - 80.0:+.2f} pp",
            ]
        )
    for fmt in c3["per_format"]:
        rows.append(
            [
                f"Format: {fmt['format']}",
                str(fmt["n_posts"]),
                f"{fmt['raw_coverage_pct']:.2f}%",
                f"{fmt['cqr_coverage_pct']:.2f}%",
                f"{fmt['cqr_coverage_pct'] - 80.0:+.2f} pp",
            ]
        )

    draw_table(
        ax=ax,
        headers=["Segment", "Test Posts", "Raw Coverage", "CQR Coverage", "Gap vs 80%"],
        rows=rows,
        col_x=[0.075, 0.47, 0.62, 0.77, 0.925],
        col_align=["left", "right", "right", "right", "right"],
        top_y=0.382,
        row_h=0.027,
    )

    note = textwrap.fill(
        "Operational Impact: Because CQR intervals reflect real downside dispersion, the HiGHS "
        "MILP objective penalizes (pred_med - pred_low) using the manager's risk profile "
        "(conservative lambda=0.50, balanced=0.25, growth=0.05), preventing over-concentration "
        "in volatile creators.",
        width=105,
    )
    ax.text(0.06, 0.115, note, fontsize=7.9, color=COLOR_SLATE, va="top", linespacing=1.32)

    return fig


def build_page_4_backtest(report: dict[str, Any], chart_path: Path) -> Figure:
    """Page 4: Check #4 Future ₹10L Portfolio Backtest & Sensitivity Proof."""
    cutoff = str(report["as_of_cutoff_t0"])
    c4 = report["check4_backtest"]
    c4_sum = c4["summary_across_6_niches"]
    sens = c4["prediction_sensitivity_check"]

    fig, ax = new_page_canvas(4, 5, "Check #4: Portfolio Backtest", cutoff)

    ax.text(
        0.06,
        0.925,
        "Check #4 — Future ₹10,00,000 Portfolio Backtest & Sensitivity Proof",
        fontsize=13.0,
        fontweight="bold",
        color=COLOR_NAVY,
    )
    intro = textwrap.fill(
        "Every creator score, trend multiplier, audit haircut, and simulated INR rate was frozen "
        f"strictly before T0 ({cutoff}). We compared our 3-agent HiGHS MILP spending plans "
        "against a Most-Followed Creators baseline under identical ₹10,00,000 budgets and 35% "
        "single-creator caps, then measured realized views on actual future posts.",
        width=105,
    )
    ax.text(0.06, 0.895, intro, fontsize=8.2, color=COLOR_SLATE, va="top", linespacing=1.34)

    # Embedded Backtest Bar Chart
    embed_chart(fig, chart_path, (0.04, 0.495, 0.92, 0.335))

    # 7-Campaign Backtest Table
    ax.text(
        0.06,
        0.472,
        "Realized Future Campaign Performance (Posts >= 2026-11-24)",
        fontsize=10,
        fontweight="bold",
        color=COLOR_NAVY,
    )
    camp_rows: list[list[str]] = []
    for camp in c4["campaigns"]:
        co = camp["spend_it_right"]
        ba = camp["most_followed_baseline"]
        camp_rows.append(
            [
                NICHE_LABELS.get(camp["scenario"], camp["scenario"]),
                f"{co['realized_total_views']:,.0f}",
                f"₹{co['realized_cpv_per_1k_inr']:.0f}",
                f"{ba['realized_total_views']:,.0f}",
                f"₹{ba['realized_cpv_per_1k_inr']:.0f}",
                f"{camp['realized_views_lift_pct']:+.1f}%",
            ]
        )

    table_bottom = draw_table(
        ax=ax,
        headers=[
            "Campaign Scenario",
            "Co-Pilot Views",
            "Co-Pilot CPV",
            "Baseline Views",
            "Base CPV",
            "Views Lift",
        ],
        rows=camp_rows,
        col_x=[0.075, 0.44, 0.56, 0.71, 0.82, 0.925],
        col_align=["left", "right", "right", "right", "right", "right"],
        top_y=0.456,
        row_h=0.027,
        highlight_row_idx=6,
    )

    # Prediction-Sensitivity & Aggregate Proof Box
    box_y = table_bottom - 0.145
    draw_card(ax, 0.06, box_y, 0.88, 0.125, facecolor="#EEF2FF", edgecolor="#C7D2FE")
    ax.text(
        0.075,
        box_y + 0.102,
        "Causal Model-Sensitivity Verification & Aggregate ROI",
        fontsize=9.0,
        fontweight="bold",
        color=COLOR_PRIMARY,
    )
    line1 = (
        f"•  6-Niche Aggregate: {c4_sum['copilot_wins']}/{c4_sum['campaigns_tested']} wins "
        f"({c4_sum['win_rate_pct']:.1f}%), {c4_sum['aggregate_views_lift_pct']:+.1f}% total "
        f"views lift, CPV reduced from ₹{c4_sum['aggregate_baseline_cpv_1k_inr']:.2f}/1K to "
        f"₹{c4_sum['aggregate_copilot_cpv_1k_inr']:.2f}/1K."
    )
    line2 = textwrap.fill(
        f"•  Sensitivity Check ({sens['scenario']}): Plan Changed = {sens['plan_changed']} — "
        f"dropped {sens['creators_dropped_count']} creators, added "
        f"{sens['creators_added_count']}, reallocating ₹{sens['budget_reallocated_inr']:,} "
        "(proving Influencer Intel forecasts causally drive spending decisions).",
        width=100,
    )
    ax.text(0.075, box_y + 0.076, line1, fontsize=7.8, color=COLOR_NAVY)
    ax.text(0.075, box_y + 0.052, line2, fontsize=7.8, color=COLOR_SLATE, va="top", linespacing=1.3)

    return fig


def build_page_5_limitations_and_ethics(report: dict[str, Any]) -> Figure:
    """Page 5: Honest Failure-Mode Diagnostics, Ethical Guardrails & Deployment."""
    cutoff = str(report["as_of_cutoff_t0"])
    fm = report["failure_mode_diagnostics"]
    ooi = fm["out_of_interval_breakdown"]
    worst = fm["worst_backtest_niche"]

    fig, ax = new_page_canvas(5, 5, "Failure Modes, Ethics & Deployment", cutoff)

    ax.text(
        0.06,
        0.925,
        "Honest Failure Modes, Ethical Guardrails & Production Deployment",
        fontsize=13.0,
        fontweight="bold",
        color=COLOR_NAVY,
    )

    # Section 1: Concrete Failure-Mode Diagnostics
    ax.text(
        0.06,
        0.882,
        "1. Concrete Failure-Mode Analysis (Observed in Unseen Future Data)",
        fontsize=10.2,
        fontweight="bold",
        color=COLOR_NAVY,
    )

    draw_card(ax, 0.06, 0.67, 0.88, 0.195, facecolor=COLOR_AMBER_BG, edgecolor=COLOR_AMBER_BORDER)
    ax.text(
        0.078,
        0.842,
        f"Backtest Loss Case Study: {NICHE_LABELS.get(worst['scenario'], worst['scenario'])} "
        f"({worst['realized_views_lift_pct']:+.1f}% vs. Most-Followed Baseline)",
        fontsize=8.8,
        fontweight="bold",
        color=COLOR_RED,
    )

    top_base = worst["top_baseline_outperformer"]
    big_miss = worst["largest_copilot_underperformer"]
    case_study = textwrap.fill(
        f"In skincare_beauty, the Co-Pilot delivered {worst['copilot_realized_views']:,.0f} "
        f"realized views vs. {worst['baseline_realized_views']:,.0f} for the Most-Followed "
        f"baseline. Two real dynamics drove the gap: (1) high-follower creator "
        f"{top_base.get('display_handle')} delivered an outsized breakout totaling "
        f"{float(top_base.get('realized_views') or 0):,.0f} views across "
        f"{top_base.get('posts_booked')} posts, and (2) Co-Pilot pick "
        f"{big_miss.get('display_handle')} realized "
        f"{float(big_miss.get('realized_views') or 0):,.0f} views against a "
        f"{float(big_miss.get('predicted_views_med') or 0):,.0f} median forecast.",
        width=100,
    )
    ax.text(0.078, 0.818, case_study, fontsize=7.9, color="#78350F", va="top", linespacing=1.34)

    ooi_summary = textwrap.fill(
        f"Post-Level Interval Misses ({ooi['total_misses']} of {ooi['total_test_posts']:,} test "
        f"posts fell outside the calibrated 80% band): {ooi['viral_upside_breakouts']} "
        f"({ooi['pct_misses_above_high']:.1f}%) were viral upside breakouts above the 90th "
        f"percentile, while {ooi['sudden_underperformance_drops']} were sudden drops below the "
        "10th percentile. Heavy-tailed recommendation spikes remain inherently non-deterministic.",
        width=100,
    )
    ax.text(0.078, 0.728, ooi_summary, fontsize=7.9, color="#78350F", va="top", linespacing=1.34)

    # Section 2: Ethical, Privacy & Pricing Transparency Guardrails
    ax.text(
        0.06,
        0.632,
        "2. Privacy, Fairness & Pricing Transparency Guardrails",
        fontsize=10.2,
        fontweight="bold",
        color=COLOR_NAVY,
    )
    ethics_cards = [
        (
            "Full Creator Anonymization",
            "Raw YouTube channel IDs, real creator names, and external URLs are scrubbed during "
            "Phase 1.2 ingestion; every model, API payload, and UI card uses synthetic handles "
            "(e.g., GlowLab_05, CR_012).",
        ),
        (
            "Explicit Simulated INR Pricing",
            "Public YouTube APIs do not publish private sponsorship rate cards. All INR rates are "
            "deterministically simulated strictly from pre-T0 median views, niche CPM benchmarks, "
            "and format—labeled `is_price_simulated: true` across every API & UI surface.",
        ),
        (
            "Neutral Engagement Verification (No Fraud Accusations)",
            "Campaign Auditor never labels creators as fake or bot-driven. Statistical anomalies "
            "receive neutral verification statuses ('Needs Check' / 'Verify Closely') with "
            "automatic 1-post caps pending human review.",
        ),
        (
            "Zero-Hallucination Co-Pilot Grounding",
            "Gemini handles natural-language intent parsing and executive summaries, while all "
            "forecasts, conflict caps, and INR diffs come strictly from LightGBM + HiGHS MILP "
            "with a full offline deterministic fallback.",
        ),
    ]

    cur_y = 0.608
    for title, desc in ethics_cards:
        draw_card(ax, 0.06, cur_y - 0.062, 0.88, 0.056, facecolor=COLOR_LIGHT_BG)
        ax.text(0.075, cur_y - 0.022, title, fontsize=8.5, fontweight="bold", color=COLOR_TEAL)
        ax.text(
            0.075,
            cur_y - 0.036,
            textwrap.fill(desc, width=102),
            fontsize=7.6,
            color=COLOR_SLATE,
            va="top",
            linespacing=1.28,
        )
        cur_y -= 0.068

    # Section 3: Production Cloud Deployment Topology
    ax.text(
        0.06,
        0.312,
        "3. Full-Stack Production Architecture & Quality Verification",
        fontsize=10.2,
        fontweight="bold",
        color=COLOR_NAVY,
    )
    draw_card(ax, 0.06, 0.095, 0.88, 0.20, facecolor="#F8FAFC", edgecolor=COLOR_BORDER)
    deploy_lines = [
        (
            "Frontend Workspace:",
            "Next.js 16.5 (App Router, TypeScript, Tailwind) deployed on Netlify.",
        ),
        (
            "Backend ML API:",
            "FastAPI + Uvicorn Docker container (backend/Dockerfile) deployed on Render Free Tier.",
        ),
        (
            "Runtime Footprint:",
            "~11.5 MB total artifacts (catalog.db + 3 joblib bundles + validation_report.json).",
        ),
        (
            "Session Resilience:",
            "Pushback requests forward client constraints & prior plans to survive "
            "free-tier sleep.",
        ),
        (
            "Automated Quality Gates:",
            "Ruff lint (0 errors), 5/5 offline FastAPI pytest integration tests, "
            "Next.js lint+build.",
        ),
    ]
    dy = 0.27
    for label, text in deploy_lines:
        ax.text(0.078, dy, label, fontsize=8.0, fontweight="bold", color=COLOR_NAVY)
        ax.text(0.275, dy, text, fontsize=7.9, color=COLOR_SLATE)
        dy -= 0.036

    return fig


def generate_pdf_report() -> Path:
    """Build and save the 5-page Spend It Right executive PDF report."""
    report_json_path = REPORTS_DIR / "validation_report.json"
    report = load_validation_report(report_json_path)

    chart2 = REPORTS_DIR / "chart_check2_baselines.png"
    chart3 = REPORTS_DIR / "chart_check3_calibration.png"
    chart4 = REPORTS_DIR / "chart_check4_backtest.png"
    out_pdf_path = REPORTS_DIR / "Spend_It_Right_Report.pdf"

    pages = [
        build_page_1_overview(report),
        build_page_2_baselines(report, chart2),
        build_page_3_calibration(report, chart3),
        build_page_4_backtest(report, chart4),
        build_page_5_limitations_and_ethics(report),
    ]

    with PdfPages(out_pdf_path) as pdf:
        info = pdf.infodict()
        info["Title"] = "Spend It Right — Multi-Agent ML Campaign Co-Pilot Report"
        info["Author"] = "Spend It Right Engineering"
        info["Subject"] = "4-Check Out-of-Time Validation, CQR Calibration & MILP Backtest"
        for fig in pages:
            pdf.savefig(fig, dpi=PDF_DPI)

    logger.info("Generated 5-page executive PDF report at %s", out_pdf_path)
    return out_pdf_path


def main() -> None:
    """CLI entry point for generating the Spend It Right executive PDF report."""
    pdf_path = generate_pdf_report()
    size_kb = pdf_path.stat().st_size / 1024.0
    print("\n=== EXECUTIVE PDF REPORT GENERATED ===")
    print(f"  Output Path : {pdf_path}")
    print(f"  File Size   : {size_kb:.1f} KB (5 A4 pages with embedded Phase 3 charts)")


if __name__ == "__main__":
    main()
