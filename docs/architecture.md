# System Architecture — Spend It Right

**Spend It Right** is a decoupled, multi-agent ML decision system designed to convert plain-language marketing goals and Indian Rupee (INR) budgets into risk-calibrated creator spending plans. Every numeric forecast, conflict cap, budget allocation, and before-vs-after diff is computed deterministically by trained ML artifacts and a HiGHS Mixed-Integer Linear Program (MILP), while the Gemini LLM layer handles natural-language intent parsing and grounded executive communication.

---

## 1. High-Level System Topology

The system separates offline ML training from low-latency online inference and splits cloud deployment across two specialized runtimes:

```mermaid
flowchart LR
    User([Brand Manager])

    subgraph Frontend["Next.js 16.5 Workspace (Netlify)"]
        UI[Goal Bar / KPI & Diff Strip / CQR Cards / Pushback Chat]
        Client[Typed REST Client<br/>frontend/src/lib/api.ts]
        UI --> Client
    end

    subgraph Backend["FastAPI + Multi-Agent Runtime (Render Docker)"]
        API[FastAPI /api/v1 Routes<br/>backend/app/api/routes.py]
        Orch[CampaignCopilotOrchestrator<br/>Session Store + Stateless Recovery]
        LLM[GeminiCopilotClient<br/>Structured JSON + Offline Fallback]

        subgraph Agents["MultiAgentScoringEngine"]
            TS[Trend Scout<br/>Holt-Winters 4-Wk]
            II[Influencer Intel<br/>LightGBM + 80% CQR]
            CA[Campaign Auditor<br/>IsoForest + TF-IDF Fit]
            CR[Explicit Conflict Resolver<br/>Deterministic Caps & Haircuts]
            TS --> CR
            II --> CR
            CA --> CR
        end

        MILP[HiGHS MILP Budget Solver<br/>Runner-Ups + Live Diff + Brief]
        Artifacts[(Pre-T0 Runtime Artifacts<br/>catalog.db + 3 joblib bundles + JSON)]

        API --> Orch
        Orch <--> LLM
        Orch --> Agents
        CR --> MILP
        Artifacts -. Lifespan Pre-Warm .-> Agents
    end

    User <--> UI
    Client <-->|HTTPS JSON| API
```

### Runtime Layer Responsibilities

| Layer                      | Location        | Technology                                                   | Responsibility                                                                                                                     |
| :------------------------- | :-------------- | :----------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------- |
| **Offline ML Pipeline**    | `ml/`           | Python, LightGBM, Statsmodels, scikit-learn, SciPy           | Strictly pre-$T_0$ (`2026-11-24`) anonymization, simulated pricing, feature engineering, 3-agent training, and 4-check validation. |
| **Artifact Store**         | `artifacts/`    | SQLite + Joblib + JSON (~11.5 MB total)                      | Immutable trained bundles and anonymized creator catalog pre-loaded once into memory at API startup.                               |
| **Backend API & Co-Pilot** | `backend/app/`  | FastAPI, Uvicorn, Pydantic v2, SciPy HiGHS, Google GenAI SDK | Orchestrates intent parsing, 3-agent scoring, conflict resolution, MILP optimization, creator spotlights, and session diffs.       |
| **Frontend Workspace**     | `frontend/src/` | Next.js 16.5 (App Router), TypeScript, Tailwind CSS, Lucide  | Zero-form campaign goal entry, log-scaled 80% CQR reach visualization, pushback sidebar, modals, and validation drawer.            |
| **Executive Reporting**    | `scripts/`      | Python + Matplotlib `PdfPages`                               | Reproducibly generates the 5-page executive PDF directly from Phase 3 validation JSON and charts.                                  |

---

## 2. End-to-End Request Lifecycle

### A. Zero-Form Plan Generation (`POST /api/v1/plans/generate`)

```mermaid
sequenceDiagram
    participant UI as Next.js Workspace
    participant API as FastAPI Route
    participant Orch as Co-Pilot Orchestrator
    participant LLM as Gemini Client (or Regex Fallback)
    participant Eng as MultiAgentScoringEngine
    participant Solver as HiGHS MILP Solver

    UI->>API: POST /api/v1/plans/generate {goal_prompt, budget_inr?}
    API->>Orch: generate_plan(req)
    Orch->>LLM: parse_goal_to_constraints(goal_prompt)
    LLM-->>Orch: CampaignConstraints + interpreted_brief
    Orch->>Eng: score_candidates(goal_prompt, constraints)
    Note over Eng: 1. Trend Scout topic match<br/>2. Influencer Intel batched LightGBM + CQR<br/>3. Campaign Auditor TF-IDF fit + avoid rules<br/>4. Deterministic Conflict Resolution
    Eng-->>Orch: list[ScoredCreatorCandidate]
    Orch->>Solver: build_optimized_campaign_plan(...)
    Note over Solver: HiGHS binary MILP + Top 5 Runner-Ups + Approval Brief
    Solver-->>Orch: CampaignPlanResponse (plan_id)
    Orch->>Orch: Save to bounded LRU PlanSessionStore (max 100)
    Orch-->>UI: CampaignPlanResponse JSON
```

### B. Conversational Pushback & Live Diffs (`POST /api/v1/plans/pushback`)

1. **Session Recovery:** `CampaignCopilotOrchestrator` looks up `plan_id` in its in-memory `PlanSessionStore` (LRU capacity `100`). If the container restarted or slept (e.g., on Render Free Tier), it seamlessly falls back to the client-supplied `previous_plan` and `current_constraints`.
2. **Structured Intent Classification:** `GeminiCopilotClient.parse_pushback_intent` classifies the turn into one of five typed actions (`reoptimize`, `explain_creator`, `compare_creator`, `explain_plan`, `clarify`) and extracts concrete constraint mutations or target creator handles.
3. **Deterministic Tool Execution:**
   - **`reoptimize`:** Applies constraint mutations (`budget_inr`, `risk_profile`, `preferred_format`, `avoid_flagged_creators`, `lock_creator_ids`, `exclude_creator_ids`, `target_niches`, `avoid_keywords`), re-runs all 3 agents + HiGHS MILP, and computes exact before-vs-after deltas via `compute_plan_diff`.
   - **`explain_creator` / `compare_creator`:** Scores the referenced creator(s) across all niches (`build_creator_spotlight`) and returns an explicit `comparison_verdict`.
   - **`explain_plan`:** Extracts exact KPIs, portfolio risks, conflict summaries, and runner-ups from the active plan.
4. **Strictly Grounded Reply Drafting:** The orchestrator first constructs a complete deterministic fallback Markdown summary, then passes strictly structured `grounded_facts` JSON to Gemini so the assistant never invents metrics, costs, or CPVs.

---

## 3. Multi-Agent Scoring & Explicit Conflict Resolution

Rather than silently averaging conflicting signals, `backend/app/agents/conflict_resolver.py` evaluates every candidate creator across all three specialist agents and records explicit `AgentConflictDetail` objects whenever agents disagree.

### Specialist Agent Outputs

1. **Trend Scout (`backend/app/agents/trend_scout.py`):**
   - Matches the campaign goal to the closest discovered sub-topic per niche using train-fitted TF-IDF cluster centroids (with keyword overlap fallback).
   - Assigns the matched sub-topic if the creator has at least `MIN_CREATOR_TOPIC_MATCH_POSTS = 2` pre-$T_0$ posts in that topic; otherwise uses the creator's primary topic.
   - Emits `TrendSignalView` (`status`, `forecast_growth_pct`, `trend_multiplier`, `rationale`).
2. **Influencer Intel (`backend/app/agents/influencer_intel.py`):**
   - Adapts each creator's pre-$T_0$ feature snapshot live for the requested `preferred_format` (`any`, `short`, `long_form`), matched `topic_id`, and tutorial/review goal cues.
   - Executes a single batched LightGBM quantile inference pass ($\alpha = 0.10, 0.50, 0.90$), enforces monotonicity, and applies the Split CQR log-space offset.
   - Emits `IntelPredictionView` (`pred_views_low`, `pred_views_med`, `pred_views_high`, `expected_lift_vs_usual_pct`, `confidence_label`, `uncertainty_note`).
3. **Campaign Auditor (`backend/app/agents/campaign_auditor.py`):**
   - Serves pre-$T_0$ Isolation Forest engagement verification status (`Verified Consistent`, `Needs Check`, `Verify Closely`) and `audit_haircut`.
   - Computes live `brand_fit_score` (clamped to `[10, 99]`) by blending normalized TF-IDF cosine similarity (45 pts), niche match (30 pts), and campaign tone alignment (25 pts), minus brand-safety (`-15`) and manager avoid-keyword (`-25`) penalties.

### Deterministic Conflict Resolution Policy Matrix

Base brand-fit multiplier:

$$m_{\text{fit}, i} = 0.75 + 0.35 \cdot \left(\frac{\text{brand\_fit\_score}_i}{100}\right)$$

Every candidate starts with `max_posts = 3` and `max_share = constraints.max_creator_budget_share` (default `0.35`), then applies all triggered conflict policies:

| Conflict Type                |        Severity        | Trigger Condition                                                          | Deterministic Resolution Policy                                                                                                         |
| :--------------------------- | :--------------------: | :------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------- |
| `opportunity_vs_audit_check` | `warning` / `critical` | `audit_status != "Verified Consistent"`                                    | Cap at **1 test post**; cap budget share at **15%** (`Needs Check`) or **10%** (`Verify Closely`); multiply utility by `audit_haircut`. |
| `reach_vs_cooling_trend`     |       `warning`        | `trend.status` in `{"Peaking", "Declining"}` and predicted lift $\ge -5\%$ | Cap at **2 posts** to limit late-cycle saturation; apply `trend_multiplier`.                                                            |
| `upside_vs_uncertainty`      |         `info`         | `confidence_label == "Wide Range"` and predicted lift $\ge +10\%$          | Surface warning badge; MILP objective penalizes downside spread $(\hat{y}_{50} - \hat{y}_{10})$ via active risk profile $\lambda$.      |
| `reach_vs_brand_fit`         |   `warning` / `info`   | `brand_safety_status != "Brand Safe"` OR `brand_fit_score < 48.0`          | Cap at **1 post**; apply extra haircut (`0.72x` for tone safety review, `0.78x` for low semantic fit).                                  |

The final conflict-resolved multiplier passed to the optimizer is:

$$m_i = \text{trend\_multiplier}_i \times \text{audit\_haircut}_i \times m_{\text{fit}, i}$$

---

## 4. HiGHS MILP Budget Optimizer Formulation

Implemented in `backend/app/optimizer/budget_solver.py` using `scipy.optimize.milp` (bundled HiGHS solver, zero external solver binaries).

### Decision Variables

For each eligible creator $i \in \mathcal{E}$ and allowed post count $k \in \{1, \dots, K_i^{\max}\} \subseteq \{1, 2, 3\}$:

$$x_{i,k} \in \{0, 1\}$$

where $x_{i,k} = 1$ means booking creator $i$ for exactly $k$ posts.

### Risk-Adjusted Objective

Let $\lambda \in \{0.50, 0.25, 0.05\}$ be the downside risk-aversion weight mapped from `constraints.risk_profile` (`conservative`, `balanced`, `growth`), and let $d_k$ be the diminishing multi-post reach multiplier from `ml/config.py`.

Single-post risk-adjusted utility:

$$u_i = m_i \cdot \max\Big(1,\ \hat{y}_{i,50} - \lambda \cdot \max(0,\ \hat{y}_{i,50} - \hat{y}_{i,10})\Big)$$

The HiGHS solver maximizes total portfolio utility:

$$\max_{x} \sum_{i \in \mathcal{E}} \sum_{k} \left(u_i \cdot d_k\right) x_{i,k}$$

### Linear Constraints

1. **Total Budget Constraint:**
   $$\sum_{i \in \mathcal{E}} \sum_{k} (c_i \cdot k) \, x_{i,k} \le B$$
   where $c_i$ is creator $i$'s simulated per-post INR rate and $B$ is `budget_inr`.
2. **Portfolio Diversification Bounds:**
   $$N_{\min}^{\text{feasible}} \le \sum_{i \in \mathcal{E}} \sum_{k} x_{i,k} \le N_{\max}$$
3. **Single Slot per Creator (and Locked Creator Enforcement):**
   $$\sum_{k} x_{i,k} \le 1 \quad \forall i \in \mathcal{E} \setminus \mathcal{L}, \qquad \sum_{k} x_{i,k} = 1 \quad \forall i \in \mathcal{L}$$
   where $\mathcal{L}$ is the set of manager-locked creators that are individually affordable.
4. **Per-Creator Cap Pre-Filtering:** Any slot $(i, k)$ whose spend $c_i \cdot k$ exceeds $B \cdot \min(\text{max\_creator\_budget\_share}, \text{max\_budget\_share\_allowed}_i)$ is excluded prior to matrix assembly (with an exception permitting $k = 1$ for an explicitly locked creator if $c_i \le B$).

### Progressive Feasibility Fallback

If tight simultaneous locks and minimum-creator bounds render the MILP infeasible, the solver gracefully relaxes constraints in two steps rather than returning an empty plan:

1. Relax $N_{\min}^{\text{feasible}} \to 0$ while preserving locked creators.
2. If still infeasible (e.g., locked creators collectively exceed $B$), relax locks and record the exact `unfulfilled_locks` inside `portfolio_risks`.

---

## 5. Runtime Artifact Footprint & Startup Lifespan

All runtime models are pre-warmed once during FastAPI's `lifespan` hook (`backend/app/main.py`) via `@lru_cache(maxsize=1)` singletons (`get_scoring_engine`, `get_orchestrator`), keeping cold-start initialization under a second and steady-state planning responses in milliseconds.

| Artifact Path                                     | Approximate Size | Consumed By                                                                        |
| :------------------------------------------------ | :--------------: | :--------------------------------------------------------------------------------- |
| `artifacts/catalog.db`                            |      6.9 MB      | `MultiAgentScoringEngine` (197 anonymized creators)                                |
| `artifacts/models/campaign_auditor_bundle.joblib` |      3.3 MB      | `CampaignAuditorAgent` (TF-IDF index + Isolation Forest profiles)                  |
| `artifacts/models/influencer_intel_bundle.joblib` |      969 KB      | `InfluencerIntelAgent` (3 LightGBM quantile models + CQR offset + $T_0$ snapshots) |
| `artifacts/models/trend_scout_bundle.joblib`      |      236 KB      | `TrendScoutAgent` (6 niche TF-IDF/KMeans models + 24 Holt-Winters forecasts)       |
| `artifacts/reports/validation_report.json`        |      72 KB       | `GET /api/v1/validation/summary` -> UI Validation Drawer                           |

> **Container Hygiene:** `.dockerignore` explicitly excludes `data_raw/`, `.env`, `frontend/`, tests, and training-only CSVs so un-anonymized ingestion files and local secrets never enter the production Docker image.
