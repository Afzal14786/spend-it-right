# REST API Reference — Spend It Right (`/api/v1`)

This document specifies every HTTP endpoint exposed by the **Spend It Right** FastAPI backend (`backend/app/main.py` & `backend/app/api/routes.py`), including request/response schemas, query parameters, `curl` examples, error codes, and stateless session-recovery behavior.

- **Local Base URL:** `http://localhost:8000`
- **Interactive OpenAPI / Swagger UI:** `GET /docs`
- **ReDoc Specification:** `GET /redoc`
- **Content Type:** `application/json`

---

## 1. System & Health Endpoints

### `GET /`

Returns minimal service metadata and discovery links.

**Response (`200 OK`):**

```json
{
  "service": "Spend It Right API",
  "version": "1.0.0",
  "docs": "/docs",
  "health": "/health",
  "api_prefix": "/api/v1"
}
```

---

### `GET /health` and `GET /api/v1/health`

Reports runtime readiness for `artifacts/catalog.db`, all three pre-warmed ML agent bundles, and Gemini API key configuration. Used by Render zero-downtime health probes and the Next.js top-bar status indicator.

**Example:**

```bash
curl -s http://localhost:8000/api/v1/health | python3 -m json.tool
```

**Response (`200 OK`):**

```json
{
  "status": "ok",
  "app_name": "Spend It Right API",
  "app_version": "1.0.0",
  "as_of_cutoff_t0": "2026-11-24",
  "catalog_loaded": true,
  "num_creators": 197,
  "models_loaded": {
    "trend_scout": true,
    "influencer_intel": true,
    "campaign_auditor": true
  },
  "gemini_configured": true
}
```

| Field               | Type                 | Notes                                                                                |
| :------------------ | :------------------- | :----------------------------------------------------------------------------------- |
| `status`            | `"ok" \| "degraded"` | `"ok"` only when the SQLite catalog and all 3 `joblib` bundles are loaded.           |
| `gemini_configured` | `boolean`            | If `false`, the Co-Pilot runs cleanly on its offline deterministic parser/formatter. |

---

## 2. Campaign Planning & Pushback Endpoints

### `POST /api/v1/plans/generate`

Converts a plain-language campaign goal (and optional budget or explicit constraints) into a conflict-resolved, HiGHS MILP-optimized INR spending plan.

**Request Body (`PlanGenerateRequest`):**

| Field         | Type                          | Required | Description                                                                |
| :------------ | :---------------------------- | :------: | :------------------------------------------------------------------------- |
| `goal_prompt` | `string`                      |   Yes    | Plain-language campaign brief (audience, product, niche, format, budget).  |
| `budget_inr`  | `integer \| null`             |    No    | Optional explicit INR budget override (takes precedence over parsed text). |
| `constraints` | `CampaignConstraints \| null` |    No    | Optional pre-structured constraint object bypassing goal parsing.          |

**Example:**

```bash
curl -s -X POST http://localhost:8000/api/v1/plans/generate \
  -H "Content-Type: application/json" \
  -d '{
    "goal_prompt": "Launch an affordable sunscreen for Indian college students with a 10 lakh budget focusing on YouTube Shorts"
  }' | python3 -m json.tool
```

**Response (`200 OK` — `CampaignPlanResponse`):**

- `plan_id` (`string`): Unique session identifier (stored in the bounded LRU `PlanSessionStore`).
- `generated_at_utc` (`string`), `as_of_cutoff_t0` (`string`): Timestamps and temporal anchor (`2026-11-24`).
- `goal_prompt` (`string`), `interpreted_brief` (`string`): Original prompt and human-readable interpretation.
- `constraints_used` (`CampaignConstraints`): Exact constraints passed to the 3 agents and HiGHS solver.
- `summary` (`PlanSummaryMetrics`): Total spend, unspent reserve, utilization %, 80% CQR reach band (`total_views_low`, `total_views_med`, `total_views_high`), blended CPV/1K, conflict count, and `is_pricing_simulated: true` + `pricing_disclosure`.
- `allocations` (`CreatorAllocationCard[]`): Booked creators sorted by spend, each containing `trend_signal`, `intel_signal`, `auditor_signal`, `conflicts[]`, `posts_booked`, and simulated INR spend.
- `runner_ups` (`RunnerUpCreator[]`): Top 5 near-miss creators with `exclusion_reason` and `trade_off_note`.
- `portfolio_risks` (`string[]`), `conflicts_overview` (`string[]`): Portfolio-level watchouts.
- `diff_from_previous` (`PlanDiffSummary | null`): Always `null` on initial generation; populated after pushback re-optimization.
- `approval_brief_markdown` (`string`): Stakeholder-ready Markdown export matching UI KPIs verbatim.

---

### `GET /api/v1/plans/{plan_id}`

Retrieves a previously generated `CampaignPlanResponse` from the in-memory session store.

**Path Parameters:**

- `plan_id` (`string`): Plan identifier returned by `/plans/generate` or `/plans/pushback`.

**Error Responses:**

- `404 Not Found`: Returned if `plan_id` is unknown or evicted after a container restart.

---

### `POST /api/v1/plans/pushback`

Processes a manager pushback turn in plain language (_"Why is GlowLab_05 not in the plan?"_, _"Cut budget to 6 lakh and avoid flagged creators"_, _"Lock TechPulse_02 into the plan"_), executes grounded backend tools, and returns either a creator spotlight, an explanation, or a re-optimized plan with a live before-vs-after diff.

**Request Body (`PushbackRequest`):**

| Field                 | Type                           | Required | Description                                                                               |
| :-------------------- | :----------------------------- | :------: | :---------------------------------------------------------------------------------------- |
| `message`             | `string`                       |   Yes    | Manager's pushback prompt or question.                                                    |
| `plan_id`             | `string \| null`               |    No    | Active plan ID for server-side session lookup.                                            |
| `current_goal_prompt` | `string`                       |    No    | Client-side fallback goal prompt if the server restarted.                                 |
| `current_constraints` | `CampaignConstraints \| null`  |    No    | Client-side fallback constraints for stateless recovery.                                  |
| `previous_plan`       | `CampaignPlanResponse \| null` |    No    | Client-side fallback plan used to compute `diff_from_previous` even after a cold restart. |
| `history`             | `ChatTurn[]`                   |    No    | Compact recent conversation turns (`{role, content}`).                                    |

**Example:**

```bash
curl -s -X POST http://localhost:8000/api/v1/plans/pushback \
  -H "Content-Type: application/json" \
  -d '{
    "plan_id": "plan_abc123",
    "message": "Cut budget to 6 lakh and avoid flagged creators"
  }' | python3 -m json.tool
```

**Response (`200 OK` — `PushbackResponse`):**

- `reply_markdown` (`string`): Grounded executive reply referencing only tool-computed numbers.
- `action` (`PushbackActionSummary`):
  - `action_type`: `"reoptimize" | "explain_creator" | "compare_creator" | "explain_plan" | "clarify"`
  - `applied_changes` (`string[]`): Audit list of exact constraint mutations applied.
  - `target_creator_handles` (`string[]`): Referenced creators.
  - `used_llm` (`boolean`): Whether Gemini or the deterministic fallback handled the turn.
- `updated_plan` (`CampaignPlanResponse | null`): Populated on `reoptimize` with `diff_from_previous` filled in.
- `creator_spotlight` (`CreatorSpotlight | null`): Populated on `explain_creator` / `compare_creator`.
- `grounding_note` (`string`): Transparency footer explaining data provenance.

> **Stateless-Resilient Design:** On free-tier cloud hosts (such as Render Free Tier) where containers sleep after 15 minutes of inactivity, the Next.js client forwards `current_constraints` and `previous_plan` alongside `plan_id` so pushback turns and live diffs never break across restarts.

---

## 3. Anonymized Creator Catalog & Spotlight Endpoints

### `GET /api/v1/creators`

Browses and filters the 197 anonymized creators with pre-$T_0$ median views, simulated INR rates, primary Trend Scout topic, and Campaign Auditor status.

**Query Parameters:**

| Parameter      | Type      | Default | Description                                                                                                                                |
| :------------- | :-------- | :-----: | :----------------------------------------------------------------------------------------------------------------------------------------- |
| `niche`        | `string`  | `null`  | Exact niche filter (`skincare_beauty`, `tech_gadgets`, `fitness_nutrition`, `personal_finance`, `food_lifestyle`, `college_productivity`). |
| `audit_status` | `string`  | `null`  | Exact audit filter (`Verified Consistent`, `Needs Check`, `Verify Closely`).                                                               |
| `search`       | `string`  | `null`  | Case-insensitive substring match against `display_handle`, `creator_id`, or `niche`.                                                       |
| `limit`        | `integer` |  `50`   | Maximum items returned (clamped between `1` and `250`).                                                                                    |

**Example:**

```bash
curl -s "http://localhost:8000/api/v1/creators?niche=tech_gadgets&limit=5" | python3 -m json.tool
```

**Response (`200 OK`):**
Returns `total_matched`, `returned`, `valid_niches`, `pricing_disclosure`, and `creators[]` sorted descending by `pre_t0_median_views`. Every creator record includes `"is_price_simulated": true`.

---

### `GET /api/v1/creators/{creator_query}`

Returns a full 3-agent `CreatorSpotlight` for a single anonymized creator, looked up by `creator_id` (e.g., `CR_012`) or `display_handle` (e.g., `GlowLab_05`).

**Path & Query Parameters:**

- `creator_query` (`string`, path, required): Creator ID or display handle.
- `plan_id` (`string`, query, optional): Active plan ID so the response reports `is_in_current_plan`, `posts_in_current_plan`, and a contextual `comparison_verdict`.
- `goal_prompt` (`string`, query, optional): Custom goal text for live Campaign Auditor brand-fit scoring.

**Error Responses:**

- `404 Not Found`: Creator does not exist in `artifacts/catalog.db`.

---

## 4. Trend Scout & Validation Evidence Endpoints

### `GET /api/v1/trends`

Returns Trend Scout's 4-week Holt-Winters sub-topic forecasts anchored at `T0 = 2026-11-24`.

**Query Parameters:**

- `niche` (`string`, optional): Filter to one of the 6 valid niches (returns 4 sub-topics per niche, or all 24 if omitted).

**Error Responses:**

- `400 Bad Request`: Returned if `niche` is not in `VALID_NICHES`.

---

### `GET /api/v1/validation/summary`

Serves the consolidated Phase 3 4-Check validation report directly from `artifacts/reports/validation_report.json` so the frontend Validation Drawer displays real, un-hardcoded benchmarks.

**Response (`200 OK` — `ValidationMetricsResponse`):**

```json
{
  "as_of_cutoff_t0": "2026-11-24",
  "all_checks_passed": true,
  "report": {
    "check1_temporal_split": { "...": "..." },
    "check2_baselines": { "...": "..." },
    "check3_calibration": { "...": "..." },
    "check4_backtest": { "...": "..." },
    "failure_mode_diagnostics": { "...": "..." }
  }
}
```

**Error Responses:**

- `404 Not Found`: Returned if `artifacts/reports/validation_report.json` has not been generated yet.

---

## 5. Error Format & Status Codes

All FastAPI errors return standard JSON with a `detail` field:

| HTTP Status | Meaning               | Common Trigger                                                                                   |
| :---------: | :-------------------- | :----------------------------------------------------------------------------------------------- |
|    `400`    | Bad Request           | Invalid `niche` query parameter on `GET /api/v1/trends`.                                         |
|    `404`    | Not Found             | Unknown `plan_id`, unknown `creator_query`, or missing `validation_report.json`.                 |
|    `422`    | Unprocessable Entity  | Pydantic v2 validation error (missing required field or invalid constraint type/bounds).         |
|    `500`    | Internal Server Error | Unexpected runtime exception (logged with request latency via `log_request_latency` middleware). |
