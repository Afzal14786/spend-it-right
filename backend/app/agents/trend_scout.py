"""
Module Purpose:
    Runtime Trend Scout agent. Loads train-fitted topic models and 4-week
    Holt-Winters forecasts to match a campaign goal to relevant sub-topics
    and produce grounded TrendSignalView objects per creator.

Layer:
    Backend Runtime Agents — Trend Scout (Phase 4.2)

Inputs & Outputs:
    Inputs:
        - artifacts/models/trend_scout_bundle.joblib (Phase 2.1)
        - Campaign goal text, target niches, and creator pre-T0 topic stats
    Outputs:
        - Preferred topic mapping per niche
        - TrendSignalView schema objects with status, growth %, and rationale

Key Design Decisions / Guardrails:
    1. Strictly Pre-T0 Forecasts: Serves only forecasts generated prior to
       CUTOFF_DATE_T0 (2026-11-24) with zero future leakage.
    2. Transparent Peaking Warnings: Explicitly surfaces 'Peaking' saturation
       and 'Declining' signals so the Conflict Resolver can throttle over-spend.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from backend.app.core.logging import get_logger
from backend.app.schemas.campaign import TrendSignalView

logger = get_logger(__name__)

NON_ALNUM_PATTERN = re.compile(r"[^a-zA-Z0-9\s]+")
MIN_CREATOR_TOPIC_MATCH_POSTS: int = 2


class TrendScoutAgent:
    """Serves 4-week topic forecasts and campaign-to-topic matching at runtime."""

    def __init__(self, bundle_path: Path) -> None:
        if not bundle_path.exists():
            raise FileNotFoundError(
                f"Trend Scout bundle missing at {bundle_path}. "
                "Run `python3 -m ml.models.train_trend_scout` first."
            )
        bundle: dict[str, Any] = joblib.load(bundle_path)
        self.as_of_cutoff_t0: str = str(bundle["as_of_cutoff_t0"])
        self.niche_models: dict[str, dict[str, Any]] = bundle["niche_models"]
        self.topic_keywords: dict[str, list[str]] = bundle["topic_keywords"]
        self.topic_labels: dict[str, str] = bundle["topic_labels"]
        self.forecasts_by_id: dict[str, dict[str, Any]] = bundle["forecasts_by_id"]
        logger.info(
            "Loaded TrendScoutAgent (%d topics, cutoff=%s)",
            len(self.forecasts_by_id),
            self.as_of_cutoff_t0,
        )

    def match_goal_to_niche_topics(
        self,
        goal_text: str,
        target_niches: list[str] | None = None,
    ) -> dict[str, str]:
        """Find the best-matching discovered sub-topic in each niche for a goal."""
        clean_goal = NON_ALNUM_PATTERN.sub(" ", goal_text.lower()).strip()
        goal_tokens = set(clean_goal.split())
        niches = target_niches or list(self.niche_models.keys())

        matched: dict[str, str] = {}
        for niche in niches:
            niche_model = self.niche_models.get(niche)
            if not niche_model:
                continue

            vectorizer = niche_model["vectorizer"]
            kmeans = niche_model["kmeans"]
            cluster_map: dict[int, str] = niche_model["cluster_to_topic_id"]

            goal_vec = vectorizer.transform([clean_goal])
            if goal_vec.nnz > 0:
                # Cosine similarity against normalized cluster centroids
                centroids = kmeans.cluster_centers_
                raw_dots = np.asarray(goal_vec.dot(centroids.T)).ravel()
                norms = np.linalg.norm(centroids, axis=1)
                sims = raw_dots / np.maximum(norms, 1e-8)
                best_cluster = int(np.argmax(sims))
                matched[niche] = cluster_map[best_cluster]
                continue

            # Keyword overlap fallback, then highest-growth topic in niche
            niche_topics = [
                fc for fc in self.forecasts_by_id.values() if fc["niche"] == niche
            ]
            best_tid = ""
            best_score = -1.0
            for fc in niche_topics:
                kw_tokens = set(" ".join(fc.get("top_keywords", [])).lower().split())
                overlap = float(len(goal_tokens & kw_tokens))
                growth_tiebreak = float(fc.get("forecast_growth_pct", 0.0)) / 1000.0
                score = overlap + growth_tiebreak
                if score > best_score:
                    best_score = score
                    best_tid = str(fc["topic_id"])
            if best_tid:
                matched[niche] = best_tid

        return matched

    def build_rationale(self, fc: dict[str, Any]) -> str:
        """Produce a concise, data-backed rationale for a topic forecast."""
        status = str(fc.get("status", "Stable"))
        growth = float(fc.get("forecast_growth_pct", 0.0))
        vol_g = float(fc.get("volume_growth_pct", 0.0))
        vpp_g = float(fc.get("views_per_post_growth_pct", 0.0))
        mult = float(fc.get("trend_multiplier", 1.0))

        if status == "Rising":
            return (
                f"Rising demand (+{growth:.1f}% 4-week forecast) — "
                f"applies a {mult:.2f}x momentum tailwind."
            )
        if status == "Peaking":
            return (
                f"Peaking saturation (post supply {vol_g:+.1f}% while "
                f"views/post shift {vpp_g:+.1f}%) — applies {mult:.2f}x caution discount."
            )
        if status == "Declining":
            return (
                f"Cooling demand ({growth:+.1f}% 4-week forecast) — "
                f"applies {mult:.2f}x downside adjustment."
            )
        return f"Steady topic trajectory ({growth:+.1f}% 4-week forecast) — neutral {mult:.2f}x."

    def score_creator(
        self,
        niche: str,
        primary_topic_id: str,
        preferred_topic_by_niche: dict[str, str] | None = None,
        creator_topic_stats: dict[str, dict[str, float]] | None = None,
    ) -> TrendSignalView:
        """Return the Trend Scout signal for a creator under the current campaign."""
        chosen_topic = primary_topic_id
        preferred = (preferred_topic_by_niche or {}).get(niche)

        if preferred and creator_topic_stats:
            pref_count = float(creator_topic_stats.get(preferred, {}).get("count", 0.0))
            if pref_count >= MIN_CREATOR_TOPIC_MATCH_POSTS:
                chosen_topic = preferred

        fc = self.forecasts_by_id.get(chosen_topic) or self.forecasts_by_id.get(primary_topic_id)
        if not fc:
            return TrendSignalView(
                topic_id=primary_topic_id,
                topic_label=f"{niche.replace('_', ' ').title()}: General",
                status="Stable",
                forecast_growth_pct=0.0,
                trend_multiplier=1.0,
                rationale="Insufficient topic history — neutral 1.00x multiplier applied.",
            )

        return TrendSignalView(
            topic_id=str(fc["topic_id"]),
            topic_label=str(fc["topic_label"]),
            status=str(fc["status"]),
            forecast_growth_pct=round(float(fc["forecast_growth_pct"]), 1),
            trend_multiplier=round(float(fc["trend_multiplier"]), 3),
            rationale=self.build_rationale(fc),
        )

    def list_topics(self, niche: str | None = None) -> list[dict[str, Any]]:
        """Return serialized topic forecasts optionally filtered by niche."""
        items = list(self.forecasts_by_id.values())
        if niche:
            items = [item for item in items if item["niche"] == niche]
        return sorted(items, key=lambda x: float(x["forecast_growth_pct"]), reverse=True)
