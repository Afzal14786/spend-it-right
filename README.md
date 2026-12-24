# Spend It Right — AI Creator Campaign Budget Co-Pilot

**Spend It Right** is an end-to-end, multi-agent ML decision system that turns a plain-language marketing goal and INR budget into a risk-calibrated creator spending plan. Built on **197 anonymized YouTube creators** and **11,646 real posts** anchored at a strict temporal cutoff (`T0 = 2026-11-24`), it combines time-series topic forecasting, Split Conformalized Quantile Regression (80% CQR), engagement verification, deterministic conflict resolution, a **HiGHS Mixed-Integer Linear Program (MILP)** budget optimizer, and a **grounded Gemini Co-Pilot** for live conversational pushback.

- **Executive PDF Report:** [`artifacts/reports/Spend_It_Right_Report.pdf`](artifacts/reports/Spend_It_Right_Report.pdf) (5-page technical report generated directly from Phase 3 validation JSON and charts)
- **Technical Documentation (`docs/`):** [System Architecture](docs/architecture.md) · [ML Methodology & Validation](docs/ml-methodology.md) · [REST API Reference](docs/api-reference.md) · [Architecture Decisions (ADRs)](docs/decisions.md)
- **Frontend Workspace Docs:** [`frontend/README.md`](frontend/README.md)

---

## System Architecture

```text
Brand Manager Goal / Pushback
             │
             ▼
┌─────────────────────────────────────────────────────────────┐
│  Next.js 16.5 Interactive Workspace (Netlify)               │
│  Goal Bar • KPI & Live Diff Strip • 80% CQR Cards • Chat    │
└─────────────────────────────┬───────────────────────────────┘
                              │ REST (/api/v1)
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  FastAPI Backend + Grounded Co-Pilot (Render Docker)        │
│                                                             │
│  ┌──────────────┐  ┌──────────────────┐  ┌───────────────┐  │
│  │ Trend Scout  │  │ Influencer Intel │  │ Campaign      │  │
│  │ Holt-Winters │  │ LightGBM + 80%   │  │ Auditor       │  │
│  │ (24 topics)  │  │ Split CQR        │  │ IsoForest +   │  │
│  └──────┬───────┘  └────────┬─────────┘  │ TF-IDF Fit    │  │
│         └───────────────────┼────────────┴───────┬───────┘  │
│                             ▼                    │          │
│              Explicit Conflict Resolver ◄────────┘          │
│        (1-post / share caps & risk haircuts)                │
│                             │                               │
│                             ▼                               │
│          HiGHS MILP Budget Optimizer (SciPy)                │
│     (1–3 posts, diminishing reach, 35% max share)           │
│                             │                               │
│                             ▼                               │
│    Grounded Gemini Co-Pilot (Structured Intent + Fallback)  │
└─────────────────────────────────────────────────────────────┘
```

### Core Components

1. **Trend Scout (`ml/models/train_trend_scout.py` -> `backend/app/agents/trend_scout.py`):** Discovers 24 sub-topics (4 per niche via train-only TF-IDF + KMeans) and fits 4-week Holt-Winters forecasts to classify topics as `Rising`, `Stable`, `Peaking`, or `Declining`.
2. **Influencer Intel (`ml/models/train_influencer_intel.py` -> `backend/app/agents/influencer_intel.py`):** Predicts next-post log-residual reach quantiles (`alpha = 0.10, 0.50, 0.90`) using LightGBM on strictly causal pre-post features, then calibrates 80% prediction intervals via Split CQR.
3. **Campaign Auditor (`ml/models/train_campaign_auditor.py` -> `backend/app/agents/campaign_auditor.py`):** Runs peer-normalized Isolation Forest engagement consistency checks (`Verified Consistent`, `Needs Check`, `Verify Closely`) plus live TF-IDF semantic/tone brand-fit and avoid-list scoring.
4. **Conflict Resolver (`backend/app/agents/conflict_resolver.py`):** Surfaces explicit inter-agent disagreements (e.g., Rising topic vs. `Needs Check` audit, or high reach vs. `Peaking` trend) and enforces deterministic post/budget-share caps.
5. **HiGHS MILP Budget Optimizer (`backend/app/optimizer/budget_solver.py`):** Solves constrained binary allocation (1–3 posts per creator with diminishing returns, risk-profile downside penalty, locked/excluded creators), ranks top 5 runner-ups, computes live before-vs-after diffs, and renders an executive Markdown approval brief.
6. **Grounded Co-Pilot (`backend/app/copilot/`):** Uses Gemini structured outputs to parse goals and pushback turns (_"Why not Creator X?"_, _"Cut budget to ₹6L"_, _"Avoid flagged creators"_), with a full offline deterministic fallback so API spikes never break planning.

---

## Validated Performance (4 Mandatory Checks)

All benchmarks are strictly out-of-time (`T0 = 2026-11-24`), fully reproducible via `python3 -m ml.evaluation.evaluate_all`, and surfaced live inside the UI's **Validation Report** drawer.

| Check                                 | Scope                                              | Result                                                                                                                                          |  Status  |
| :------------------------------------ | :------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------- | :------: |
| **#1 Temporal Split & Causality**     | 197 creators, 11,646 posts across 6 niches         | Strict chronology (`train < 2026-10-25`, `calibration`, `test >= 2026-11-24`); all rates, TF-IDF, topic clusters & audits fit strictly pre-`T0` | **PASS** |
| **#2 Out-of-Time Baselines**          | Stratified unseen test slice (`n = 120`, 20/niche) | LightGBM Log-MAE **`0.6881`** beats Recent Median (`0.7176`) & Zero-Shot Gemini LLM (`0.7648`)                                                  | **PASS** |
| **#3 80% Interval Calibration**       | Unseen future test set (`Split CQR`)               | Empirical coverage lifted from **`73.35%`** (raw quantiles) to **`77.53%`** (target `80.00%`)                                                   | **PASS** |
| **#4 Future ₹10L Portfolio Backtest** | 6 niche campaigns vs. Most-Followed baseline       | **`5/6` niche wins**, **`+56.9%` aggregate realized views lift**, and verified causal sensitivity when forecasts are perturbed                  | **PASS** |

> **Honest Limitations:** Heavy-tailed viral YouTube Shorts remain inherently volatile—in `skincare_beauty`, a single breakout upload by a high-follower creator caused the Co-Pilot portfolio to trail the Most-Followed baseline. Full failure diagnostics are documented in [`artifacts/reports/validation_summary.md`](artifacts/reports/validation_summary.md) and Page 5 of [`artifacts/reports/Spend_It_Right_Report.pdf`](artifacts/reports/Spend_It_Right_Report.pdf).

---

## Repository Structure

```text
spend-it-right/
├── artifacts/
│   ├── catalog.db                          # Anonymized SQLite catalog (197 creators, 11,646 posts)
│   ├── models/                             # Trained joblib bundles (Trend Scout, Intel, Auditor)
│   └── reports/                            # Phase 3 validation JSON, PNG charts & 5-page PDF report
├── backend/
│   ├── app/
│   │   ├── agents/                         # Runtime Trend Scout, Influencer Intel, Auditor, Conflict Resolver
│   │   ├── api/routes.py                   # FastAPI /api/v1 REST endpoints
│   │   ├── copilot/                        # Grounded Gemini client + session orchestrator
│   │   ├── core/                           # Typed settings & structured logging
│   │   ├── optimizer/budget_solver.py      # HiGHS MILP allocator, runner-ups, live diffs, approval brief
│   │   ├── schemas/                        # Pydantic v2 request/response contracts
│   │   └── main.py                         # FastAPI app factory, CORS & lifespan pre-warming
│   ├── tests/test_api.py                   # Offline end-to-end FastAPI pytest suite
│   ├── Dockerfile                          # Production container image for Render
│   └── requirements.txt                    # Python runtime & ML dependencies
├── docs/
│   ├── api-reference.md                    # Complete /api/v1 REST endpoint and schema reference
│   ├── architecture.md                     # System topology, conflict matrix & HiGHS MILP formulation
│   ├── decisions.md                        # Architecture Decision Records (ADRs)
│   └── ml-methodology.md                   # Pre-T0 causality, Split CQR math, 4-check suite & failure modes
├── frontend/
│   ├── public/favicon.svg                  # Spend It Right brand SVG favicon
│   ├── src/
│   │   ├── app/                            # Next.js 16 App Router layout & primary workspace page
│   │   ├── components/                     # Goal bar, KPI/diff strip, CQR cards, pushback chat, modals, drawer
│   │   ├── lib/                            # Typed API client & Indian currency/reach formatters
│   │   └── types/api.ts                    # Strict TypeScript mirror of backend Pydantic schemas
│   ├── .env.example                        # Frontend environment variable template
│   └── package.json                        # Next.js, Tailwind CSS, Lucide icons
├── ml/
│   ├── config.py                           # Single source of truth for paths, T0 cutoff & MILP defaults
│   ├── data/                               # YouTube collector, anonymizer & pre-T0 pricing simulator
│   ├── features/build_features.py          # Strictly causal feature pipeline
│   ├── models/                             # Offline trainers for all 3 specialist agents
│   └── evaluation/                         # Baselines, ₹10L backtester & unified 4-check suite
├── scripts/generate_report.py              # Reproducible 5-page executive PDF generator
├── netlify.toml                            # Netlify frontend deployment config (Node 22)
├── render.yaml                             # Render Blueprint for Dockerized backend
├── .dockerignore                           # Container build context hygiene
└── pyproject.toml                          # Ruff & pytest configuration
```

---

## Complete Local Setup

### Prerequisites

- **Python:** 3.12+ (tested on Python 3.12 & 3.14)
- **Node.js:** 20+ (Node 22 recommended) and `npm`
- **Gemini API Key** _(optional — full deterministic offline fallback works without a key)_

### 1. Clone & Set Up Python Environment

```bash
git clone <your-repo-url> spend-it-right
cd spend-it-right

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r backend/requirements.txt
```

### 2. Configure Environment Variables

Create a root `.env` file for the backend (never commit `.env`):

```env
APP_ENV=development
LOG_LEVEL=INFO
CORS_ORIGINS=http://localhost:3000,[http://127.0.0.1:3000](http://127.0.0.1:3000)
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
LLM_TEMPERATURE=0.2
```

Configure the frontend environment:

```bash
cp frontend/.env.example frontend/.env.local
# Default inside frontend/.env.local:
# NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
```

### 3. Install Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

### 4. Run Backend & Frontend Locally

Open **two terminals** from the repository root:

**Terminal 1 — FastAPI Backend (`http://localhost:8000`):**

```bash
source .venv/bin/activate
uvicorn backend.app.main:app --reload --port 8000
```

- Swagger Docs: `http://localhost:8000/docs`
- Health Probe: `http://localhost:8000/health`

**Terminal 2 — Next.js Frontend (`http://localhost:3000`):**

```bash
cd frontend
npm run dev
```

- Open **`http://localhost:3000`** in your browser and confirm the top-right badge displays **`API Ready (197 creators)`**.

### 5. Run the Backend with Docker (Optional)

There is no root `docker-compose.yml` yet, so run the FastAPI + ML container directly from the repository root using `backend/Dockerfile` (which respects `.dockerignore` and excludes `data_raw/` and `.env`):

```bash
docker build -f backend/Dockerfile -t spend-it-right-api .
docker run --rm --env-file .env -p 8000:8000 spend-it-right-api
```

---

## Reproducing the Offline ML Pipeline & Executive Report

Trained model bundles (`artifacts/models/*.joblib`), the anonymized catalog (`artifacts/catalog.db`), and Phase 3 validation reports are already prebuilt so you can run the app immediately. To re-run training, evaluation, or PDF generation from scratch:

```bash
source .venv/bin/activate

# (Optional) Re-run anonymization & simulated pre-T0 pricing from data_raw/
python3 -m ml.data.anonymize
python3 -m ml.data.simulate_pricing

# Train all 3 specialist agents & causal feature pipeline
python3 -m ml.models.train_trend_scout
python3 -m ml.features.build_features
python3 -m ml.models.train_influencer_intel
python3 -m ml.models.train_campaign_auditor

# Run the full 4-Check validation suite & regenerate charts
python3 -m ml.evaluation.evaluate_all

# Regenerate the 5-page executive PDF report
python3 -m scripts.generate_report
```

---

## REST API Endpoints (`/api/v1`)

| Method | Endpoint                     | Purpose                                                                                |
| :----- | :--------------------------- | :------------------------------------------------------------------------------------- |
| `GET`  | `/health`, `/api/v1/health`  | Catalog, 3-agent bundle, and Gemini readiness probe                                    |
| `POST` | `/api/v1/plans/generate`     | Plain-language goal -> 3-agent scoring + HiGHS MILP spending plan                      |
| `GET`  | `/api/v1/plans/{plan_id}`    | Retrieve a cached spending plan from the active session store                          |
| `POST` | `/api/v1/plans/pushback`     | Conversational pushback, _"Why not Creator X?"_ spotlight, and live before/after diffs |
| `GET`  | `/api/v1/creators`           | Filter & browse the 197 anonymized creators with simulated rates and audit status      |
| `GET`  | `/api/v1/creators/{query}`   | 3-agent deep-dive spotlight by creator ID (`CR_012`) or handle (`GlowLab_05`)          |
| `GET`  | `/api/v1/trends`             | Trend Scout 4-week Holt-Winters forecasts across all 24 discovered sub-topics          |
| `GET`  | `/api/v1/validation/summary` | Live Phase 3 4-check validation report JSON                                            |

---

## Verification & Quality Gates

Run the complete test, lint, and production build suite before pushing:

```bash
source .venv/bin/activate

# 1. Python lint across ML, backend, and report scripts
ruff check ml backend scripts

# 2. Offline FastAPI integration tests (zero external LLM quota consumed)
pytest -v backend/tests/test_api.py

# 3. Frontend lint + TypeScript check + production build
cd frontend && npm run lint && npm run build && cd ..
```

---

## Cloud Deployment (Render + Netlify)

1. **Backend on Render (Docker Free Tier):**
   - Connect your GitHub repository using **`render.yaml`** (`backend/Dockerfile`, health check `/health`).
   - Set secret environment variables in the Render dashboard:
     - `GEMINI_API_KEY=<your_key>`
     - `CORS_ORIGINS=https://<your-site>.netlify.app,http://localhost:3000`
2. **Frontend on Netlify:**
   - Connect the same GitHub repository (`netlify.toml` sets `base = "frontend"`, `command = "npm run build"`, `NODE_VERSION = "22"`).
   - Set environment variable in Netlify Site Settings:
     - `NEXT_PUBLIC_API_BASE_URL=https://<your-render-service>.onrender.com`
