# Architecture Decision Records (ADRs) — Spend It Right

This document records the key architectural, modeling, ethical, and infrastructure decisions made during the design and implementation of **Spend It Right**, along with the trade-offs considered and consequences accepted.

---

## ADR-001: HiGHS MILP Budget Optimizer over Greedy Ranking

- **Status:** Accepted
- **Location:** `backend/app/optimizer/budget_solver.py`

### Context

Selecting creators and post counts (`1–3` posts per creator) under a fixed INR budget, a 35% single-creator concentration cap, diminishing multi-post returns, minimum/maximum portfolio diversity bounds, and manager-imposed locks/exclusions is a constrained combinatorial knapsack problem. A greedy sort-by-CPV heuristic frequently leaves large unspent budget gaps, violates diversity bounds, or fails when a manager locks a high-cost creator.

### Decision

Formulate budget allocation as a binary Mixed-Integer Linear Program solved via `scipy.optimize.milp` (bundled **HiGHS** solver) with progressive feasibility relaxation if manager locks and diversity bounds conflict.

### Consequences

- **Pros:** Globally optimal risk-adjusted portfolio utility in milliseconds; zero external solver binaries or paid licenses; natively supports exact before-vs-after diffs and runner-up ranking.
- **Cons:** Requires linearizing diminishing returns via discrete binary slot variables ($x_{i,k} \in \{0,1\}$ for $k \in \{1,2,3\}$) rather than continuous spend variables.

---

## ADR-002: Split Conformalized Quantile Regression (80% CQR) over Raw Quantiles

- **Status:** Accepted
- **Location:** `ml/models/train_influencer_intel.py`, `backend/app/agents/influencer_intel.py`

### Context

Social media view counts are heavy-tailed. Raw LightGBM quantile regressors ($\alpha = 0.10, 0.50, 0.90$) trained on historical data systematically under-covered on future unseen posts (`73.35%` empirical coverage vs. an `80.00%` target), giving brand managers overly narrow and misleading reach guarantees.

### Decision

Model log-view residuals relative to each creator's pre-post median and apply **Split CQR** on a strictly held-out chronological calibration window (`2026-10-25` to `2026-11-23`) to compute a finite-sample conformity offset applied uniformly at inference time.

### Consequences

- **Pros:** Lifted out-of-time test coverage from `73.35%` to `77.53%` (within 2.5 pp of target) without refitting on test data; feeds calibrated downside spread $(\hat{y}_{50} - \hat{y}_{10})$ directly into the MILP risk penalty.
- **Cons:** Reserves a chronological calibration slice from training data; single global conformity offset still exhibits slight niche-to-niche coverage variance on heavy-tailed Shorts.

---

## ADR-003: Deterministic Pre-$T_0$ Simulated Pricing & Full Anonymization

- **Status:** Accepted
- **Location:** `ml/data/anonymize.py`, `ml/data/simulate_pricing.py`

### Context

Public YouTube APIs do not publish private sponsorship rate cards, and surfacing real creator identities alongside automated statistical engagement flags creates unnecessary privacy and reputational risks.

### Decision

1. Scrub all real YouTube channel IDs, names, and URLs prior to SQLite ingestion (`artifacts/catalog.db`), assigning synthetic IDs (`CR_012`) and niche handles (`GlowLab_05`). Keep `data_raw/` strictly excluded from Git and Docker images.
2. Compute deterministic simulated INR sponsorship rates strictly from **pre-$T_0$** (`< 2026-11-24`) median views, niche CPM benchmarks, tier, and format, and flag every API payload, UI card, and exported brief with `is_price_simulated: true`.

### Consequences

- **Pros:** Eliminates look-ahead pricing leakage in Check #4 backtesting; protects real creators; maintains full transparency for stakeholders reviewing CPV estimates.
- **Cons:** Live commercial deployments must replace simulated rates with actual negotiated creator quotes before contract execution.

---

## ADR-004: Explicit Inter-Agent Conflict Resolution with Neutral Audit Framing

- **Status:** Accepted
- **Location:** `backend/app/agents/conflict_resolver.py`, `ml/models/train_campaign_auditor.py`

### Context

Specialist agents frequently disagree (e.g., a creator has strong predicted reach in a `Rising` topic, while Campaign Auditor flags unusual peer engagement geometry). Silently blending scores into a single opaque number hides risk from decision-makers, while labeling statistical anomalies as "fake followers" or "bots" is ethically unsound.

### Decision

1. Surface every inter-agent disagreement as an explicit `AgentConflictDetail` object on the creator card with deterministic policy caps (e.g., 1-post / 10–15% budget-share cap for `Needs Check` / `Verify Closely`, 2-post cap for `Peaking` / `Declining` trends).
2. Frame all Isolation Forest outputs strictly as neutral pre-contract verification prompts (`Verified Consistent`, `Needs Check`, `Verify Closely`) rather than fraud accusations.

### Consequences

- **Pros:** High explainability for brand managers; deterministic risk containment inside the MILP solver; defensible ethical posture.
- **Cons:** Conservative caps can occasionally limit upside if a flagged creator later delivers an organic viral breakout.

---

## ADR-005: Grounded Gemini Co-Pilot with Full Offline Deterministic Fallback

- **Status:** Accepted
- **Location:** `backend/app/copilot/llm_client.py`, `backend/app/copilot/orchestrator.py`

### Context

Large language models excel at parsing messy natural-language briefs and conversational pushback (_"Cut budget to 6 lakh and avoid flagged creators"_), but Check #2 proved that zero-shot LLMs underperform specialized tabular ML on numeric reach forecasting (`0.7648` vs. `0.6881` Log-MAE) and can hallucinate figures if left ungrounded. External LLM APIs are also subject to rate limits and quota exhaustion.

### Decision

Restrict Gemini strictly to structured intent/constraint parsing and summarizing pre-computed `grounded_facts` JSON from the ML agents and HiGHS solver. Pair every LLM call with a complete, deterministic regex/template fallback that activates automatically when `GEMINI_API_KEY` is absent, rate-limited, or mocked in `pytest`.

### Consequences

- **Pros:** Zero hallucinated KPIs or INR totals; 100% offline-safe CI/CD test suite (`backend/tests/test_api.py` runs in ~6 seconds with zero API quota); graceful degradation under free-tier LLM limits.
- **Cons:** Complex, multi-clause pushback phrasing falls back to narrower rule matching when Gemini is offline.

---

## ADR-006: Stateless-Resilient Pushback for Free-Tier Cloud Hosting

- **Status:** Accepted
- **Location:** `backend/app/copilot/orchestrator.py`, `frontend/src/app/page.tsx`

### Context

The backend stores active plans in a lightweight in-memory LRU `PlanSessionStore` (max 100 plans) to avoid provisioning an external database for ephemeral planning sessions. On Render's free tier, containers spin down after 15 minutes of inactivity, wiping in-memory session state.

### Decision

Design `POST /api/v1/plans/pushback` to accept optional client-forwarded `current_constraints`, `current_goal_prompt`, and `previous_plan` alongside `plan_id`. When `plan_id` is missing from server memory, the orchestrator transparently reconstructs session context from the client payload and still computes exact before-vs-after diffs.

### Consequences

- **Pros:** Zero external Redis/Postgres dependency for session state; pushback conversations and live diffs survive backend cold restarts without user disruption.
- **Cons:** Slightly larger JSON request payloads on `/plans/pushback` turns.

---

## ADR-007: Split Cloud Deployment (Netlify Frontend + Render Docker Backend)

- **Status:** Accepted
- **Location:** `netlify.toml`, `render.yaml`, `backend/Dockerfile`, `.dockerignore`

### Context

The frontend is a Next.js 16 App Router workspace requiring fast global CDN delivery, while the backend requires a persistent Python 3.12 runtime with `libgomp1` (for LightGBM), SciPy HiGHS, and ~11.5 MB of pre-warmed ML artifacts.

### Decision

Deploy `frontend/` on **Netlify** (managed OpenNext adapter, Node 22) and `backend/` + `ml/` + `artifacts/` as a Docker container on **Render Free Tier**, communicating over HTTPS with explicit `CORS_ORIGINS` allowlisting.

### Consequences

- **Pros:** Instant UI loads with zero frontend cold starts; full native Python/LightGBM container control on Render; zero hosting cost on free tiers.
- **Cons:** First backend request after 15 minutes of idle time incurs a ~50-second Render free-tier wake-up delay.
