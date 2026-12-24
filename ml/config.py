"""
Module Purpose:
    Central configuration registry for the Spend It Right ML pipeline, evaluation
    suite, and runtime agents. Eliminates magic numbers across data collection,
    feature engineering, modeling, pricing simulation, and budget optimization.

Layer:
    ML Pipeline & Shared Configuration

Inputs & Outputs:
    Inputs: Static project constants and path definitions.
    Outputs: Strongly typed Path objects, temporal split dates, niche definitions,
             simulated pricing parameters, and model hyperparameters.

Key Design Decisions / Guardrails:
    1. Strict Temporal Separation: All splits use explicit UTC calendar cutoffs
       so future posts (>= CUTOFF_DATE_T0) never leak into training or calibration.
    2. Privacy Isolation: RAW_DATA_DIR is strictly gitignored; only anonymized
       artifacts are written to ARTIFACTS_DIR.
    3. Transparent Simulation: Creator pricing parameters are explicitly grouped
       here so every INR figure in the UI/report is traceable and labeled simulated.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RAW_DATA_DIR: Path = PROJECT_ROOT / "data_raw"  # Gitignored: holds un-anonymized data
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
MODELS_DIR: Path = ARTIFACTS_DIR / "models"
REPORTS_DIR: Path = ARTIFACTS_DIR / "reports"
CATALOG_DB_PATH: Path = ARTIFACTS_DIR / "catalog.db"

# ---------------------------------------------------------------------------
# Reproducibility & Temporal Split Cutoffs (UTC ISO Dates)
# ---------------------------------------------------------------------------
# Simulated "Today" is 2026-11-24 (T0), creating a realistic 30-day forward
# campaign evaluation window (2026-11-24 -> 2026-12-24):
#   - Train window:       published_at < 2026-11-01
#   - Calibration window: 2026-11-01 <= published_at < 2026-11-24 (Conformal CQR)
#   - Future test window: published_at >= 2026-11-24 (Unseen ground truth & backtest)
RANDOM_SEED: int = 42
TRAIN_END_DATE: str = "2026-11-01"
CUTOFF_DATE_T0: str = "2026-11-24"

# Minimum/maximum historical posts collected per creator
MIN_POSTS_PER_CREATOR: int = 12
MAX_POSTS_PER_CREATOR: int = 60

# ---------------------------------------------------------------------------
# Public Data Collection Niches (Indian & Global Brand-Relevant Verticals)
# ---------------------------------------------------------------------------
NICHE_SEARCH_QUERIES: dict[str, list[str]] = {
    "skincare_beauty": [
        "indian skincare routine sunscreen review",
        "budget skincare college students india",
        "dermatologist skincare tips shorts",
    ],
    "tech_gadgets": [
        "budget smartphone laptop review india",
        "tech unboxing gadgets students",
        "coding setup productivity tech review",
    ],
    "fitness_nutrition": [
        "home workout protein diet india",
        "fitness tips beginner gym routine",
        "healthy high protein indian meals",
    ],
    "personal_finance": [
        "personal finance investing beginners india",
        "mutual funds credit card tips india",
        "student money saving budgeting india",
    ],
    "food_lifestyle": [
        "quick hostel recipes budget cooking india",
        "healthy snacks coffee recipes shorts",
        "street food cafe review india",
    ],
    "college_productivity": [
        "college vlog study tips india",
        "exam preparation productivity routine",
        "hostel life essentials students india",
    ],
}

TARGET_CREATORS_PER_NICHE: int = 35

# ---------------------------------------------------------------------------
# Simulated Creator Pricing Model (Transparently Labeled "Simulated" in UI)
# ---------------------------------------------------------------------------
DEFAULT_CAMPAIGN_BUDGET_INR: int = 1_000_000  # ₹10,00,000 example from brief


@dataclass(frozen=True)
class SimulatedPricingConfig:
    """Parameters for transparent, deterministic simulated creator rates (INR).

    Pricing uses a realistic Indian YouTube sponsorship CPM anchored to
    pre-cutoff median views, plus a modest brand-tier prestige multiplier so
    macro creators carry realistic agency markups rather than steeper discounts.
    """

    base_fee_inr: float = 5_000.0
    base_cpm_inr: float = 1_100.0
    prestige_reference_views: float = 25_000.0
    prestige_exponent: float = 0.12
    min_price_inr: int = 10_000
    max_price_inr: int = 750_000
    rounding_unit_inr: int = 5_000
    niche_multipliers: tuple[tuple[str, float], ...] = (
        ("personal_finance", 1.35),
        ("tech_gadgets", 1.25),
        ("skincare_beauty", 1.15),
        ("fitness_nutrition", 1.05),
        ("college_productivity", 0.95),
        ("food_lifestyle", 0.90),
    )

    def get_niche_multiplier(self, niche: str) -> float:
        """Return the simulated CPM multiplier for a creator niche."""
        lookup = dict(self.niche_multipliers)
        return lookup.get(niche, 1.0)


PRICING_CONFIG = SimulatedPricingConfig()

# ---------------------------------------------------------------------------
# Modeling & Optimization Hyperparameters
# ---------------------------------------------------------------------------
QUANTILE_ALPHAS: tuple[float, float, float] = (0.10, 0.50, 0.90)
TARGET_COVERAGE_LEVEL: float = 0.80  # 80% prediction interval check

MULTI_POST_REACH_MULTIPLIERS: dict[int, float] = {
    1: 1.00,
    2: 1.85,
    3: 2.55,
}
MAX_CREATOR_BUDGET_SHARE: float = 0.35
DEFAULT_RISK_AVERSION_LAMBDA: float = 0.25
