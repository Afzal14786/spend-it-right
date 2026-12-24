# Spend It Right — Frontend Workspace

Interactive decision workspace for **Spend It Right**, an AI-driven creator campaign budget planner. This Next.js frontend connects directly to the FastAPI multi-agent backend (`/api/v1`) so brand managers can move from a plain-language campaign goal to a risk-adjusted INR spending plan, inspect 3-agent evidence and conflict resolutions, push back conversationally with live before-vs-after diffs, and audit Phase 3 validation benchmarks.

## Tech Stack

- **Framework:** Next.js 16.5.3 (App Router, Turbopack)
- **Language:** TypeScript (strict typing mirrored from FastAPI Pydantic v2 schemas)
- **Styling:** Tailwind CSS
- **Icons:** `lucide-react`

## Architecture & Directory Layout

```text
frontend/
├── public/
│   └── favicon.svg         # Spend It Right brand SVG favicon
├── src/
│   ├── app/                # Next.js App Router layout, global styles, and primary workspace page
│   ├── components/         # Modular UI components (goal bar, KPI/diff strip, creator cards, modals, chat)
│   ├── lib/
│   │   ├── api.ts          # Typed REST client for FastAPI /api/v1 endpoints
│   │   └── format.ts       # Indian Rupee (₹ / Lakh / Crore), compact views, and niche formatters
│   └── types/
│       └── api.ts          # Strict TypeScript contracts mirroring backend Pydantic schemas
├── .env.example            # Environment variable template
├── next.config.ts          # Next.js configuration
└── package.json            # Dependencies and verification scripts
```

## Prerequisites

- **Node.js:** v20+ and `npm`
- **Backend API:** FastAPI service on `http://localhost:8000` via either local Python or Docker from the repository root:

  ```bash
  # Option A: Local Python (.venv active)
  uvicorn backend.app.main:app --reload --port 8000

  # Option B: Docker container (built from repository root)
  docker build -f backend/Dockerfile -t spend-it-right-api .
  docker run --rm --env-file .env -p 8000:8000 spend-it-right-api
  ```

## Environment Setup

Copy the example environment file and configure the backend API origin:

```bash
cp .env.example .env.local
```

| Variable                   | Default (Local)         | Description                                                         |
| :------------------------- | :---------------------- | :------------------------------------------------------------------ |
| `NEXT_PUBLIC_API_BASE_URL` | `http://localhost:8000` | Base URL of the Spend It Right FastAPI service (no trailing slash). |

## Local Development & Verification

Run all commands from inside the `frontend/` directory:

```bash
# Install dependencies
npm install

# Start development server (http://localhost:3000)
npm run dev

# Run ESLint checks
npm run lint

# Run TypeScript check and production build
npm run build
```

## Backend Endpoints Consumed

- `GET /api/v1/health` — Artifact, catalog, and model readiness probe
- `POST /api/v1/plans/generate` — Zero-form campaign goal to HiGHS MILP spending plan
- `POST /api/v1/plans/pushback` — Grounded conversational pushback, creator comparisons, and live plan diffs
- `GET /api/v1/creators` — Anonymized creator catalog browsing and filtering
- `GET /api/v1/creators/{creator_query}` — 3-agent spotlight card by creator ID or handle
- `GET /api/v1/trends` — Trend Scout 4-week Holt-Winters topic forecasts (`T0 = 2026-11-24`)
- `GET /api/v1/validation/summary` — Consolidated Phase 3 4-check validation report

## Transparency & Ethical Guardrails

- **Simulated Pricing Disclosure:** All displayed INR sponsorship rates and CPV figures are deterministically simulated from pre-cutoff (`2026-11-24`) median views and clearly labeled in the UI.
- **Anonymized Catalog:** Real channel identities are scrubbed; creators are surfaced strictly via anonymized handles and IDs.
- **Neutral Audit Framing:** Campaign Auditor flags (`Needs Check`, `Verify Closely`) represent statistical verification items for human review, not accusations of inauthentic behavior.

## Deployment (Netlify)

- **Base directory:** `frontend`
- **Build command:** `npm run build`
- **Environment variable:** Set `NEXT_PUBLIC_API_BASE_URL` to your deployed FastAPI backend URL (e.g., Render).
- Ensure the backend `CORS_ORIGINS` environment variable includes your deployed Netlify origin.
