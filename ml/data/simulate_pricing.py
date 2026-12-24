"""
Module Purpose:
    Computes transparent, deterministic simulated creator sponsorship rates
    in Indian Rupees (INR) from pre-cutoff historical performance and niche.

Layer:
    ML Pipeline — Data Preparation & Pricing Simulation (Phase 1.2a)

Inputs & Outputs:
    Inputs:
        - Pre-cutoff median views per post (strictly timestamp < CUTOFF_DATE_T0)
        - Creator primary niche (e.g., 'skincare_beauty', 'tech_gadgets')
        - Optional dominant content format ('short' | 'long_form' | 'mixed')
        - PRICING_CONFIG constants from ml/config.py
    Outputs:
        - SimulatedRateQuote dataclass containing rounded INR rate per post,
          creator tier label, implied CPM, and explicit is_simulated=True flag.

Key Design Decisions / Guardrails:
    1. Honest Labeling: Real creator rate cards are private; every rate object
       explicitly flags `is_simulated=True` for UI and report disclosure.
    2. Leakage Prevention: Pricing depends strictly on pre-cutoff historical
       views so Check #4 (future portfolio backtest) uses only prior information.
    3. Realistic Creator Economics: Combines a production floor with a niche-
       adjusted Indian CPM and a modest prestige exponent so macro creators
       carry realistic agency markups instead of artificially cheap CPMs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from ml.config import PRICING_CONFIG, SimulatedPricingConfig

ContentFormat = Literal["short", "long_form", "mixed"]
CreatorTier = Literal["Nano", "Micro", "Mid-Tier", "Macro"]

FORMAT_MULTIPLIERS: dict[str, float] = {
    "short": 0.85,
    "long_form": 1.00,
    "mixed": 0.95,
}

TIER_THRESHOLDS_VIEWS: tuple[tuple[float, CreatorTier], ...] = (
    (150_000.0, "Macro"),
    (35_000.0, "Mid-Tier"),
    (8_000.0, "Micro"),
    (0.0, "Nano"),
)


@dataclass(frozen=True)
class SimulatedRateQuote:
    """Structured simulated rate card for a single creator."""

    price_per_post_inr: int
    creator_tier: CreatorTier
    niche_multiplier: float
    format_multiplier: float
    basis_median_views: float
    implied_cpm_inr: float
    is_simulated: bool = True

    def to_dict(self) -> dict[str, object]:
        """Serialize quote to a plain dictionary for SQLite/JSON storage."""
        return asdict(self)


def classify_creator_tier(pre_cutoff_median_views: float) -> CreatorTier:
    """Assign an interpretable tier label from pre-cutoff median views."""
    safe_views = max(0.0, float(pre_cutoff_median_views))
    for threshold, label in TIER_THRESHOLDS_VIEWS:
        if safe_views >= threshold:
            return label
    return "Nano"


def round_to_nearest(value: float, unit: int) -> int:
    """Round a positive numeric value to the nearest pricing increment."""
    if unit <= 0:
        return int(round(value))
    return int(round(value / unit) * unit)


def estimate_simulated_rate(
    pre_cutoff_median_views: float,
    niche: str,
    dominant_format: ContentFormat = "mixed",
    config: SimulatedPricingConfig = PRICING_CONFIG,
) -> SimulatedRateQuote:
    """Calculate a deterministic simulated sponsorship price (INR) per post.

    Formula:
        prestige_mult = (views / prestige_ref) ** prestige_exponent
        raw_price = base_fee + niche_mult * format_mult * (views / 1000)
                    * base_cpm * prestige_mult
        final_price = round_to_nearest(clip(raw_price, min_price, max_price), 5000)

    Args:
        pre_cutoff_median_views: Median views across posts strictly before T0.
        niche: Primary creator vertical from NICHE_SEARCH_QUERIES.
        dominant_format: Creator's primary upload format ('short', 'long_form', 'mixed').
        config: Pricing parameters from ml/config.py.

    Returns:
        SimulatedRateQuote with final INR rate, tier, and implied CPM.
    """
    safe_views = max(500.0, float(pre_cutoff_median_views))
    niche_mult = config.get_niche_multiplier(niche)
    format_mult = FORMAT_MULTIPLIERS.get(dominant_format, 1.0)
    prestige_mult = (safe_views / config.prestige_reference_views) ** config.prestige_exponent

    raw_price = config.base_fee_inr + (
        niche_mult
        * format_mult
        * (safe_views / 1000.0)
        * config.base_cpm_inr
        * prestige_mult
    )
    clipped = max(float(config.min_price_inr), min(float(config.max_price_inr), raw_price))
    rounded_price = round_to_nearest(clipped, config.rounding_unit_inr)
    final_price = max(config.min_price_inr, min(config.max_price_inr, rounded_price))

    implied_cpm = round((final_price / safe_views) * 1000.0, 2)
    tier = classify_creator_tier(safe_views)

    return SimulatedRateQuote(
        price_per_post_inr=final_price,
        creator_tier=tier,
        niche_multiplier=niche_mult,
        format_multiplier=format_mult,
        basis_median_views=round(safe_views, 1),
        implied_cpm_inr=implied_cpm,
        is_simulated=True,
    )


if __name__ == "__main__":
    print("Simulated INR Rate Sanity Check (skincare_beauty, mixed format):")
    for views in (2_500, 10_000, 25_000, 50_000, 200_000, 500_000):
        quote = estimate_simulated_rate(views, niche="skincare_beauty", dominant_format="mixed")
        print(
            f"  Median Views: {views:>9,} | Tier: {quote.creator_tier:<8} | "
            f"Rate: ₹{quote.price_per_post_inr:>7,} | Implied CPM: ₹{quote.implied_cpm_inr:>7.2f}"
        )
