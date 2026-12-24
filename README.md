# Spend It Right — AI-Native Creator Campaign Planning Co-Pilot

> **EnCode × Live2.ai | UDGAM '27, IIT Guwahati**  
> Turning a plain-language campaign goal and budget (e.g., ₹10,00,000) into an explainable, calibrated, and dynamically adjustable creator spending plan backed by real machine learning.

---

## Problem & Core Idea

Brand managers typically plan creator campaigns by filtering spreadsheets, chasing raw follower counts, and guessing whether a trend has already peaked. **Spend It Right** replaces filter-driven search with a **Plan-First AI Co-Pilot**:

1. **Goal-first entry:** Describe the campaign and budget in plain language—no forms or filter sidebars.
2. **Three specialist agents behind one unified decision:**
   - **Trend Scout:** Time-series forecasting (Holt-Winters) of topic growth over the coming weeks.
   - **Influencer Intel:** Trained LightGBM Quantile models ($\alpha = 0.10, 0.50, 0.90$) with Split Conformal Calibration (CQR) predicting next-post lift over a creator's usual baseline with calibrated 80% prediction intervals.
   - **Campaign Auditor:** Isolation Forest engagement-anomaly checks and semantic brand-suitability scoring.
3. **Explicit Conflict Resolution & MILP Optimization:** When agents disagree (e.g., rising trend vs. unusual engagement ratios), deterministic policies resolve the tension transparently, and a `PuLP` MILP solver allocates budget across creators and post counts while generating runner-ups and downside risks.
4. **Grounded Pushback:** Ask _"Why not Creator X?"_ or _"Cut the budget to ₹6,00,000"_ to recalculate live with before/after diffs. Every number comes strictly from trained models, real data, or user input—never LLM hallucinations.

---

## System Architecture

```mermaid
flowchart TD
    U[Brand Manager Goal / Pushback] --> LLM[LLM Co-Pilot - Gemini Structured Tool Calling]
    LLM --> TS[Trend Scout<br/>Weekly Topic Forecasting]
    LLM --> II[Influencer Intel<br/>LightGBM Quantiles + 80% CQR]
    LLM --> CA[Campaign Auditor<br/>Isolation Forest + Brand Fit]
    TS --> CR[Conflict Resolver & Risk-Adjusted Scorer]
    II --> CR
    CA --> CR
    CR --> OPT[PuLP MILP Budget Optimizer<br/>Allocations + Runner-Ups + Diffs]
    OPT --> LLM
    LLM --> UI[Next.js AI-Native Decision Workspace]
```

# Dataset, Privacy & Disclosures

## Public Data Source

YouTube Data API v3 (public channels & videos collected across 6 brand-relevant verticals):

- `skincare_beauty`
- `tech_gadgets`
- `fitness_nutrition`
- `personal_finance`
- `food_lifestyle`
- `college_productivity`

## Anonymized Catalog (`artifacts/catalog.db`)

- Contains **197 anonymized creators** and **11,646 real timestamped posts**.
- All raw channel IDs, channel names, video IDs, handles, URLs, and emails are scrubbed prior to storage and verified via an automated privacy audit (**0 raw IDs, 0 URLs**).
- Raw source files remain strictly local and gitignored under `data_raw/`.

## Strict Temporal Splits (Simulated "Today" $T_0 = \text{2026-11-24}$)

| Split                                    | Window                                    | Posts |
| ---------------------------------------- | ----------------------------------------- | ----- |
| **Train**                                | `published_at < 2026-11-01`               | 6,909 |
| **Calibration (Conformal CQR)**          | `2026-11-01 <= published_at < 2026-11-24` | 2,013 |
| **Unseen Future Test & Backtest Window** | `published_at >= 2026-11-24`              | 2,724 |

## Simulated Pricing Disclosure

Real creator rate cards are private. All INR sponsorship rates are **deterministically simulated** from strictly pre-$T_0$ median views, niche multipliers, and content format (`ml/data/simulate_pricing.py`) and are explicitly labeled as **Simulated** throughout the application and reports.

## Leakage Disclosure

YouTube Data API v3 reports `subscriber_count_at_fetch` and engagement totals as of the collection timestamp (**2026-12-24 UTC**) rather than historical point-in-time snapshots. Core predictive features rely strictly on pre-post historical records (`timestamp < t_i`) and do not rely on future metadata.

```text
spend-it-right/
├── ml/
│   ├── config.py                  # Central constants, temporal cutoffs, pricing & optimizer config
│   ├── data/
│   │   ├── collect_youtube.py     # Quota-efficient YouTube Data API v3 collector (writes to data_raw/)
│   │   ├── simulate_pricing.py    # Deterministic simulated INR rate card calculator
│   │   └── anonymize.py           # PII/URL scrubber, privacy auditor & SQLite catalog builder
│   ├── features/                  # Leak-free pre-post feature engineering (Phase 2)
│   ├── models/                    # Trend Scout, Influencer Intel & Campaign Auditor trainers (Phase 2)
│   └── evaluation/                # 4 mandatory validation checks & portfolio backtest (Phase 3)
├── artifacts/
│   ├── catalog.db                 # Anonymized SQLite catalog (197 creators, 11,646 posts)
│   ├── models/                    # Trained lightweight model artifacts
│   └── reports/                   # Reproducible validation metrics & plots
├── backend/                       # FastAPI multi-agent runtime, MILP optimizer & Co-Pilot (Phase 4)
├── frontend/                      # Next.js AI-native decision workspace (Phase 5)
└── docs/                          # Architecture, ethics disclosures & report materials (Phase 6)
```
