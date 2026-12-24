# Spend It Right — Mandatory 4-Check Validation Summary

**Simulated Today ($T_0$):** `2026-11-24` | **Train Cutoff:** `< 2026-11-01` | **Catalog:** 197 anonymized creators, 11,646 real posts

## Check #1 — Strict Temporal Split & Zero Leakage
- **Status:** PASS
- **Train:** 6,909 posts | **Calibration:** 2,013 posts | **Future Test:** 2,724 posts

## Check #2 — Out-of-Time Baseline Comparisons
### Full Test Set (2,724 unseen posts)
| Model | Log-MAE | Log-RMSE | MdAPE (%) | Spearman r |
| :--- | ---: | ---: | ---: | ---: |
| **Influencer Intel (LGBM)** | **0.8990** | **1.2271** | **66.15%** | **0.8057** |
| Baseline: Recent Median | 0.9488 | 1.2931 | 68.66% | 0.7794 |
| Baseline: Recent Mean | 1.2646 | 1.6580 | 118.69% | 0.7308 |

### Stratified Apples-to-Apples Slice (120 posts, LLM = `gemini-3.5-flash-lite`)
| Model | Log-MAE | Log-RMSE | MdAPE (%) | Spearman r |
| :--- | ---: | ---: | ---: | ---: |
| **Influencer Intel (LGBM)** | **0.6881** | **0.9177** | **52.62%** | **0.8999** |
| Baseline: Recent Median | 0.7176 | 0.9476 | 56.97% | 0.8921 |
| Baseline: LLM Zero-Shot | 0.7648 | 0.9994 | 57.46% | 0.8823 |
| Baseline: Recent Mean | 1.0704 | 1.3884 | 114.57% | 0.8401 |

- Pairwise Log-Error Win Rate: **60.0%** vs LLM, **54.2%** vs Recent Median.

## Check #3 — 80% Prediction Interval Calibration (Split CQR)
- **Raw LightGBM Coverage:** 73.35%
- **Split CQR Calibrated Coverage:** **77.53%** (Target: 80.00%, Offset: `+0.1230` in log space)
- **Tail Split:** 16.78% below low bound, 5.69% above high bound.

## Check #4 — Future ₹10,00,000 Portfolio Backtest & Sensitivity
- **Niche Campaign Win Rate:** **5/6 (83.3%)**
- **Aggregate Realized Views Lift:** **+56.9%**
- **Aggregate Realized CPV:** **₹369.72/1K** (Co-Pilot) vs ₹578.97/1K (Most-Followed)
- **Model-Sensitivity Proof:** Cutting selected creators' predicted views by 50% reallocated **₹970,000** (dropped 6, added 9).

## Honest Failure Modes & Limitations
- Heavy-tailed viral Shorts remain inherently hard to pinpoint: a minority of breakout uploads exceed even calibrated 90th-percentile bounds.
- In skincare_beauty, the Most-Followed baseline won (-23.8% lift) because a large creator delivered an unusually strong breakout post during the 30-day window.
- All INR sponsorship prices are simulated from pre-T0 median views; real rate-card negotiations can shift creator cost-efficiency.
