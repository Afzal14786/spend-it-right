# ML Methodology & Validation — Spend It Right

This document details the offline machine learning pipeline (`ml/`), strict temporal causality guarantees anchored at $T_0 = \text{2026-11-24}$, mathematical formulations for all three specialist agents, the mandatory 4-check validation suite, and an honest breakdown of observed failure modes.

---

## 1. Dataset, Anonymization & Simulated Pricing

### Catalog Overview

The runtime catalog (`artifacts/catalog.db`) contains **197 anonymized YouTube creators** and **11,646 real published posts** distributed across **6 consumer niches**:

- `skincare_beauty`
- `tech_gadgets`
- `fitness_nutrition`
- `personal_finance`
- `food_lifestyle`
- `college_productivity`

### Privacy & Anonymization (`ml/data/anonymize.py`)

Raw ingestion dumps (`data_raw/youtube_channels_raw.json`, `data_raw/youtube_posts_raw.json`, and `data_raw/creator_id_map.json`) remain strictly local and are excluded from Git and Docker images (`.dockerignore`). Before entering SQLite or any ML pipeline:

1. Real YouTube channel IDs, channel names, and external URLs are scrubbed.
2. Each creator is assigned a deterministic anonymized `creator_id` (e.g., `CR_012`) and niche-aligned `display_handle` (e.g., `GlowLab_05`).
3. Only post metadata, text titles/descriptions, format metadata, timestamps, and engagement counts are retained for modeling.

### Deterministic Pre-$T_0$ Simulated Pricing (`ml/data/simulate_pricing.py`)

Because public YouTube APIs do not expose private brand sponsorship rate cards, per-post INR pricing is deterministically simulated strictly from **pre-$T_0$** (`< 2026-11-24`) creator statistics:

- **Inputs:** Pre-$T_0$ median views, niche CPM benchmarks, creator tier, and dominant content format (`short` vs. `long_form`).
- **Causality Guardrail:** Post-$T_0$ test views are never used when computing sponsorship rates, preventing look-ahead price bias in backtesting.
- **Transparency:** Every API payload, UI card, and exported approval brief flags `is_price_simulated: true` alongside an explicit disclosure notice.

---

## 2. Strict Temporal Split & Zero-Leakage Guardrails (Check #1)

All modeling and evaluation follow a strict chronological three-way partition anchored at **`T0 = 2026-11-24`**:

| Split                    | Date Window                  | Purpose                                                                                                                                  |
| :----------------------- | :--------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------- |
| **Train**                | `< 2026-10-25`               | Fits TF-IDF vectorizers, KMeans sub-topic clusters, Holt-Winters models, LightGBM quantile regressors, and Isolation Forest peer models. |
| **Calibration**          | `2026-10-25` to `2026-11-23` | Held-out pre-$T_0$ window used exclusively to compute the Split CQR conformity offset.                                                   |
| **Test (Future Unseen)** | `>= 2026-11-24`              | Untouched future evaluation window used for baseline benchmarks, empirical 80% coverage checks, and ₹10,00,000 portfolio backtesting.    |

### Zero-Leakage Rules Enforced Across `ml/`

1. **Strictly Pre-Post Features:** Every rolling creator statistic (trailing median/mean views, volatility, upload cadence, topic counts, format ratios) is computed using strictly earlier timestamps (`published_at < current_post_published_at`).
2. **Pre-$T_0$ Artifacts Only:** Topic discovery (TF-IDF + KMeans), Trend Scout forecasts, Campaign Auditor peer baselines, and simulated INR rates are frozen strictly before `2026-11-24`.
3. **Zero Target Peeking in Calibration:** The Split CQR offset is estimated exclusively on the `calibration` split and never refitted on `test`.

---

## 3. Causal Feature Engineering (`ml/features/build_features.py`)

Each training/evaluation row represents a single published post paired with features available **before** that post goes live (persisted to `artifacts/models/feature_pipeline_artifacts.joblib` and `features_dataset.csv.gz`):

- **Creator Baseline Scale:** Trailing pre-post median and mean log-views (rolling windows such as last 10 posts and full prior history), plus prior post count and creator tier.
- **Historical Volatility & Trend:** Trailing log-view standard deviation/IQR, recent-vs-long-term momentum ratio, and upload recency/cadence.
- **Format & Topic Context:** Content format (`short` vs. `long_form`), historical format-specific post count and median ratio, assigned Trend Scout `topic_id`, and creator-specific topic sample count.
- **Content & Semantic Signals:** Lightweight pre-post title/caption cues (tutorial/review indicators, length/keyword signals) and niche identifiers.
- **Online $T_0$ Snapshots:** At the end of feature construction, the pipeline freezes each creator's latest pre-$T_0$ feature state inside `influencer_intel_bundle.joblib` so the FastAPI runtime can adapt format, topic, and goal cues on the fly without touching future data.

---

## 4. Specialist Agent Formulations

### Agent 1 — Trend Scout (`ml/models/train_trend_scout.py`)

Forecasts 4-week sub-topic momentum to distinguish rising themes from saturated or cooling themes:

1. **Sub-Topic Discovery:** Within each of the 6 niches, fits a train-only TF-IDF vectorizer + KMeans (`k = 4`), discovering **24 sub-topics** overall and assigning every post to its nearest sub-topic centroid (`post_topic_assignments.csv`).
2. **Time-Series Forecasting:** Aggregates weekly pre-$T_0$ post volume and median views per sub-topic, then fits exponential smoothing (Holt-Winters) to forecast 4-week forward view/volume growth from $T_0$.
3. **Lifecycle Classification:** Categorizes each sub-topic as **`Rising`**, **`Stable`**, **`Peaking`**, or **`Declining`** and maps it to a bounded `trend_multiplier` consumed by the Conflict Resolver and HiGHS MILP solver.

### Agent 2 — Influencer Intel (`ml/models/train_influencer_intel.py`)

Predicts calibrated 80% reach intervals for each creator's next sponsored post:

1. **Log-Residual Target Formulation:**
   Because YouTube view counts span multiple orders of magnitude across tiers, modeling raw views directly lets mega-channels dominate squared/absolute losses. Instead, Influencer Intel models the **log-view residual** relative to the creator's pre-post baseline median $\tilde{v}_i$:

   $$r_j = \log(1 + y_j) - \log(1 + \tilde{v}_{i(j)})$$

2. **Quantile LightGBM Regressors:**
   Three separate LightGBM models with pinball (`quantile`) loss are trained on the `train` split for $\alpha \in \{0.10, 0.50, 0.90\}$, outputting raw log-residual predictions $\hat{r}_{0.10}(x), \hat{r}_{0.50}(x), \hat{r}_{0.90}(x)$. Monotonicity is enforced post-prediction ($\hat{r}_{0.10} \le \hat{r}_{0.50} \le \hat{r}_{0.90}$).

3. **Split Conformalized Quantile Regression (Split CQR):**
   Raw tree-based quantile regressors systematically under-cover on out-of-time social data. On the held-out `calibration` split ($n_{\text{cal}}$ posts), we compute non-conformity scores:

   $$E_j = \max\!\big(\hat{r}_{0.10}(x_j) - r_j,\; r_j - \hat{r}_{0.90}(x_j)\big)$$

   We take the finite-sample corrected $(1 - \alpha_{\text{target}})$ quantile ($\alpha_{\text{target}} = 0.20$ for 80% coverage):

   $$\hat{Q} = \text{Quantile}_{\lceil (1 - 0.20)(n_{\text{cal}} + 1) \rceil / n_{\text{cal}}}\big(\{E_j\}_{j=1}^{n_{\text{cal}}}\big)$$

   At inference time, the calibrated 80% prediction interval in view space is:

   $$\hat{y}_{\text{low}} = \exp\!\big(\log(1 + \tilde{v}_i) + \hat{r}_{0.10}(x) - \hat{Q}\big) - 1$$
   $$\hat{y}_{\text{med}} = \exp\!\big(\log(1 + \tilde{v}_i) + \hat{r}_{0.50}(x)\big) - 1$$
   $$\hat{y}_{\text{high}} = \exp\!\big(\log(1 + \tilde{v}_i) + \hat{r}_{0.90}(x) + \hat{Q}\big) - 1$$

   The width ratio $\hat{y}_{\text{high}} / \max(\hat{y}_{\text{low}}, 1)$ drives the UI confidence badge (`High`, `Moderate`, `Wide Range`), while the downside spread $(\hat{y}_{\text{med}} - \hat{y}_{\text{low}})$ enters the MILP risk penalty.

### Agent 3 — Campaign Auditor (`ml/models/train_campaign_auditor.py`)

Combines peer-normalized engagement verification with semantic brand-fit scoring:

1. **Peer-Normalized Engagement Consistency:** Aggregates pre-$T_0$ engagement ratios (like-to-view, comment-to-view, dispersion, and spike characteristics) normalized within each niche peer group, then fits an **Isolation Forest** to produce a `trust_score` (0–100), deterministic `audit_haircut`, and strictly neutral verification status:
   - **`Verified Consistent`** — Engagement patterns align with niche peers.
   - **`Needs Check`** — Moderate statistical variance; triggers a 1-post / 15% share cap and human verification prompt.
   - **`Verify Closely`** — Stronger statistical outlier relative to niche peers; triggers a 1-post / 10% share cap and heavier haircut.
2. **Semantic & Tone Brand Fit:** Fits a pre-$T_0$ TF-IDF corpus over creator post titles/descriptions so runtime queries score live cosine relevance, niche alignment, style tags, brand-safety tone checks, and manager `avoid_keywords`.

---

## 5. Mandatory 4-Check Validation Suite (`ml/evaluation/`)

Running `python3 -m ml.evaluation.evaluate_all` executes all four checks on unseen future data (`>= 2026-11-24`), writes `artifacts/reports/validation_report.json` and `validation_summary.md`, and generates the three publication charts embedded in `Spend_It_Right_Report.pdf`.

### Summary of Verified Results

| Validation Check                                                          | Key Metric / Test                                                              | Observed Result                                                                                                  | Verdict  |
| :------------------------------------------------------------------------ | :----------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------- | :------: |
| **Check #1: Temporal Split**                                              | Strict chronology across 197 creators & 11,646 posts                           | Zero date overlap across Train / Calibration / Test; all encoders & rates frozen pre-$T_0$                       | **PASS** |
| **Check #2: Out-of-Time Baselines** (`ml/evaluation/baselines.py`)        | Stratified unseen test slice (`n = 120`, 20/niche)                             | LightGBM Log-MAE **`0.6881`** beats Recent 10-Post Median (**`0.7176`**) and Zero-Shot Gemini LLM (**`0.7648`**) | **PASS** |
| **Check #3: 80% CQR Calibration**                                         | Empirical coverage on unseen future test set                                   | Lifted from **`73.35%`** (raw LightGBM quantiles) to **`77.53%`** (Split CQR vs. 80.00% target)                  | **PASS** |
| **Check #4: ₹10L Portfolio Backtest** (`ml/evaluation/backtest_plans.py`) | 6 niche campaigns vs. Most-Followed Creators baseline (equal budget & 35% cap) | **`5/6` niche wins**, **`+56.9%`** aggregate realized views lift, **~36% lower realized CPV/1K**                 | **PASS** |

### Causal Model-Sensitivity Verification (Check #4 Sub-Check)

To prove that Influencer Intel predictions causally drive budget allocation (rather than rates or niche filters doing all the work), Check #4 perturbs forecast predictions and re-solves the HiGHS MILP under identical constraints. The spending plan materially reorganizes—reallocating **₹9.7L** across dropped and newly added creators—confirming direct downstream sensitivity to model predictions.

---

## 6. Honest Failure-Mode Analysis & Limitations

Rather than reporting only aggregate wins, `evaluate_all.py` inspects the worst-performing backtest segment and post-level interval misses:

1. **Backtest Miss in `skincare_beauty` (`-23.8%` vs. Most-Followed Baseline):**
   - In the future test window for `skincare_beauty`, the Co-Pilot portfolio trailed the Most-Followed baseline by `23.8%` in realized views.
   - Root cause: Two heavy-tailed effects compounded—a single mega-follower creator chosen by the baseline posted an outsized viral breakout, while one of the Co-Pilot's booked creators significantly underperformed its pre-$T_0$ median forecast.
2. **Heavy-Tailed Shorts Volatility (Out-of-Interval Tail Misses):**
   - YouTube Shorts distribution algorithms produce right-skewed viral breakouts that cannot be predicted purely from pre-upload metadata.
   - Across test posts falling outside the calibrated 80% CQR band, misses consist of both viral upside spikes (above the 90th percentile) and sudden audience drop-offs (below the 10th percentile).
3. **Simulated Rate Card Assumption:**
   - Real-world creator negotiations involve bundling discounts, usage rights, exclusivity clauses, and agency markups that a deterministic pre-$T_0$ CPM rate formula cannot capture. Live campaigns should replace simulated rates with actual creator quotes before signing.
4. **Statistical Verification != Fraud Detection:**
   - Isolation Forest flags capture unusual engagement-to-view geometry (which can also happen organically from giveaway posts, pinned comments, or Shorts virality). Campaign Auditor outputs are therefore strictly framed as pre-contract verification prompts for human managers.

---

## 7. Reproducing Training, Validation & Report Artifacts

Run all commands from the repository root with `.venv` activated:

```bash
source .venv/bin/activate

# 1. Anonymize raw data & generate pre-T0 simulated INR rates (requires data_raw/)
python3 -m ml.data.anonymize
python3 -m ml.data.simulate_pricing

# 2. Train all 3 specialist agents & build strictly causal feature table
python3 -m ml.models.train_trend_scout
python3 -m ml.features.build_features
python3 -m ml.models.train_influencer_intel
python3 -m ml.models.train_campaign_auditor

# 3. Execute all 4 mandatory validation checks & regenerate PNG charts
python3 -m ml.evaluation.evaluate_all

# 4. Regenerate the 5-page executive PDF report
python3 -m scripts.generate_report
```

All generated validation outputs are stored under `artifacts/reports/`:

- `validation_report.json` (served live by `GET /api/v1/validation/summary`)
- `validation_summary.md`
- `chart_check2_baselines.png`, `chart_check3_calibration.png`, `chart_check4_backtest.png`
- `Spend_It_Right_Report.pdf`
