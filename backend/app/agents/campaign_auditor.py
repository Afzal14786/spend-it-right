"""
Module Purpose:
    Runtime Campaign Auditor agent. Serves pre-T0 Isolation Forest engagement
    health profiles and computes live semantic + tone brand-suitability scores
    and avoid-list checks against the brand manager's campaign goal.

Layer:
    Backend Runtime Agents — Campaign Auditor (Phase 4.2)

Inputs & Outputs:
    Inputs:
        - artifacts/models/campaign_auditor_bundle.joblib (Phase 2.4)
        - Campaign goal prompt, audience notes, target niches, avoid keywords
    Outputs:
        - Dict[creator_id, tuple[AuditorSignalView, bool]] where the boolean
          flags whether the creator triggered an explicit manager avoid rule.

Key Design Decisions / Guardrails:
    1. Ethical Neutral Language: Preserves neutral verification language
       ("Needs Check" / "Verify Closely") without accusing creators of fraud.
    2. Fast Zero-GPU Semantic Matching: Uses the pre-fitted creator TF-IDF
       cosine similarity index combined with niche & tone-ratio alignment.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from backend.app.core.logging import get_logger
from backend.app.schemas.campaign import AuditorSignalView

logger = get_logger(__name__)

NON_ALNUM_PATTERN = re.compile(r"[^a-zA-Z0-9\s]+")

TONE_GOAL_CUES: dict[str, re.Pattern[str]] = {
    "budget_student": re.compile(
        r"\b(?:budget|affordable|student|college|hostel|cheap|under|value|gen[\s-]?z)\b",
        re.IGNORECASE,
    ),
    "educational_tutorial": re.compile(
        r"\b(?:tutorial|how[\s-]?to|educat|review|routine|dermatolog|guide|explain|tips)\b",
        re.IGNORECASE,
    ),
    "premium_luxury": re.compile(
        r"\b(?:luxury|premium|flagship|high[\s-]?end|prestige|exclusive)\b",
        re.IGNORECASE,
    ),
}

AVOID_PROMO_CUES = frozenset({"promotional", "salesy", "spammy", "coupon", "ad-heavy", "discount"})
AVOID_LUXURY_CUES = frozenset({"luxury", "expensive", "flashy", "high-end"})
AVOID_RISK_CUES = frozenset({"controversy", "drama", "risky", "unsafe", "gambling", "betting"})


class CampaignAuditorAgent:
    """Computes live brand suitability, avoid-list checks, and trust signals."""

    def __init__(self, bundle_path: Path) -> None:
        if not bundle_path.exists():
            raise FileNotFoundError(
                f"Campaign Auditor bundle missing at {bundle_path}. "
                "Run `python3 -m ml.models.train_campaign_auditor` first."
            )
        bundle: dict[str, Any] = joblib.load(bundle_path)
        self.as_of_cutoff_t0: str = str(bundle["as_of_cutoff_t0"])
        self.vectorizer = bundle["content_vectorizer"]
        self.creator_tfidf_matrix = bundle["creator_tfidf_matrix"]
        self.creator_ids_order: list[str] = list(bundle["creator_ids_order"])
        self.profiles_by_id: dict[str, dict[str, Any]] = dict(bundle["profiles_by_id"])
        logger.info(
            "Loaded CampaignAuditorAgent (%d creator profiles, cutoff=%s)",
            len(self.profiles_by_id),
            self.as_of_cutoff_t0,
        )

    def _check_avoid_rules(
        self,
        profile: dict[str, Any],
        avoid_keywords: list[str],
    ) -> tuple[bool, str | None]:
        """Check whether a creator conflicts with manager-specified avoid themes."""
        if not avoid_keywords:
            return False, None

        tone_scores: dict[str, float] = profile.get("tone_scores", {})
        style_tags = {t.lower() for t in profile.get("style_tags", [])}
        normalized_avoid = [kw.strip().lower() for kw in avoid_keywords if kw.strip()]

        for kw in normalized_avoid:
            if kw in AVOID_PROMO_CUES and tone_scores.get("promotional_heavy", 0.0) >= 0.25:
                return True, f"High promotional content share conflicts with avoid rule '{kw}'."
            if kw in AVOID_LUXURY_CUES and tone_scores.get("premium_luxury", 0.0) >= 0.15:
                return True, f"Premium/luxury leaning tone conflicts with avoid rule '{kw}'."
            if kw in AVOID_RISK_CUES and profile.get("brand_safety_status") != "Brand Safe":
                return True, f"Tone review flag conflicts with brand-safety rule '{kw}'."
            if any(kw in tag for tag in style_tags):
                return True, f"Creator style tag conflicts with avoid rule '{kw}'."

        return False, None

    def score_all_creators(
        self,
        goal_prompt: str,
        audience_notes: str = "",
        target_niches: list[str] | None = None,
        avoid_keywords: list[str] | None = None,
    ) -> dict[str, tuple[AuditorSignalView, bool]]:
        """Evaluate brand fit, tone match, and verification status for all creators."""
        query_raw = f"{goal_prompt} {audience_notes}".strip()
        clean_query = NON_ALNUM_PATTERN.sub(" ", query_raw.lower()).strip()

        q_vec = self.vectorizer.transform([clean_query])
        if q_vec.nnz > 0:
            sims = np.asarray(
                cosine_similarity(q_vec, self.creator_tfidf_matrix).ravel(),
                dtype=float,
            )
            max_sim = float(np.max(sims)) if len(sims) > 0 else 0.0
            norm_sims = sims / max(max_sim, 0.15) if max_sim > 0 else np.zeros_like(sims)
        else:
            norm_sims = np.full(len(self.creator_ids_order), 0.35, dtype=float)

        active_tone_cues = [
            tone_key
            for tone_key, pattern in TONE_GOAL_CUES.items()
            if pattern.search(query_raw)
        ]
        target_set = set(target_niches or [])
        avoid_list = avoid_keywords or []

        results: dict[str, tuple[AuditorSignalView, bool]] = {}
        for idx, cid in enumerate(self.creator_ids_order):
            prof = self.profiles_by_id[cid]
            niche = str(prof["niche"])
            tone_scores: dict[str, float] = prof.get("tone_scores", {})

            # Blend semantic similarity (45), niche match (30), and tone match (25)
            semantic_pts = float(np.clip(norm_sims[idx], 0.0, 1.0)) * 45.0
            niche_pts = 30.0 if (not target_set or niche in target_set) else 8.0

            if active_tone_cues:
                tone_match = float(
                    np.mean([min(1.0, tone_scores.get(k, 0.0) * 3.0) for k in active_tone_cues])
                )
                tone_pts = 10.0 + tone_match * 15.0
            else:
                tone_pts = 18.0

            safety_penalty = 15.0 if prof.get("brand_safety_status") != "Brand Safe" else 0.0
            avoid_hit, avoid_note = self._check_avoid_rules(prof, avoid_list)
            avoid_penalty = 25.0 if avoid_hit else 0.0

            brand_fit = round(
                float(
                    np.clip(
                        semantic_pts + niche_pts + tone_pts - safety_penalty - avoid_penalty,
                        10.0,
                        99.0,
                    )
                ),
                1,
            )

            notes = list(prof.get("verification_notes", []))
            if avoid_note:
                notes = [avoid_note, *notes][:3]

            signal = AuditorSignalView(
                audit_status=str(prof["audit_status"]),
                trust_score=round(float(prof["trust_score"]), 1),
                audit_haircut=round(float(prof["audit_haircut"]), 2),
                brand_fit_score=brand_fit,
                brand_safety_status=str(prof["brand_safety_status"]),
                style_tags=list(prof.get("style_tags", [])),
                verification_notes=notes,
            )
            results[cid] = (signal, avoid_hit)

        return results
