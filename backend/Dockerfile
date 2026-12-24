# =============================================================================
# File Purpose:
#   Production container image for the Spend It Right FastAPI + Multi-Agent ML
#   backend deployed on Render.
#
# Layer:
#   Deployment & Container Build (Phase 4.5 / 6.4)
#
# Build Context:
#   Built from repository root (`.`) so ml/, backend/, and artifacts/ are all
#   accessible inside /app:
#     docker build -f backend/Dockerfile -t spend-it-right-api .
#     docker run --env-file .env -p 8000:8000 spend-it-right-api
# =============================================================================

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# libgomp1 is required by LightGBM on slim Debian images
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Path is relative to repository root (dockerContext: .)
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY ml ./ml
COPY backend ./backend
COPY artifacts ./artifacts

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]