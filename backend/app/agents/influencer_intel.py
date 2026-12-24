"""
Module Purpose:
    Runtime Influencer Intel agent. Loads the trained LightGBM Quantile models
    (alpha = 0.10, 0.50, 0.90) and Split CQR offset to forecast next-post reach
    and calibrated 80% prediction intervals adapted to campaign format & topic.

Layer:
    Backend Runtime Agents — Influencer Intel (Phase 4.2)

Inputs & Outputs:
    Inputs:
        - artifacts/models/influencer_intel_bundle.joblib (Phase 2.3)
        - Candidate creator IDs, target topic IDs, preferred format & tutorial cue
    Outputs:
        - Dict[creator_id, IntelPredictionView] with calibrated low/med/high views,
          expected lift vs. usual baseline, and sample-backed uncertainty notes.

Key Design Decisions / Guardrails:
    1. Live Model Inference: Runs real LightGBM quantile predictions at request
       time (not static lookup tables) so changing format ('short' vs 'long_form')
       or topic context genuinely updates reach & uncertainty bounds.
    2. Calibrated 80% Intervals: Applies the exact Split CQR log-space offset
       learned on the untouched calibration window (Check #3).
    3. Honest Uncertainty Communication: Flags narrow vs. wide ranges with exact
       prior topic/format sample counts so managers see *why* confidence varies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from backend.app.core.logging import get_logger
from backend.app.schemas.campaign import ContentFormatPref, IntelPredictionView

logger = get_logger(__name__)

WIDE_INTERVAL_RATIO_THRESHOLD: float = 8.0
HIGH_CONFIDENCE_RATIO_THRESHOLD: float = 4.5
LOW_TOPIC_SAMPLE_THRESHOLD: int = 5
HIGH_CONFIDENCE_SAMPLE_THRESHOLD: int = 10


class InfluencerIntelAgent:
    """Runs calibrated LightGBM quantile reach forecasts for candidate creators."""

    def __init__(self, bundle_path: Path) -> None:
        if not bundle_path.exists():
            raise FileNotFoundError(
                f"Influencer Intel bundle missing at {bundle_path}. "
                "Run `python3 -m ml.models.train_influencer_intel` first."
            )
        bundle: dict[str, Any] = joblib.load(bundle_path)
        self.as_of_cutoff_t0: str = str(bundle["as_of_cutoff_t0"])
        self.models: dict[float, Any] = bundle["models"]
        self.cqr_offset: float = float(bundle["cqr_offset"])
        self.feature_columns: list[str] = list(bundle["feature_columns"])
        self.topic_to_code: dict[str, int] = dict(bundle["topic_to_code"])
        self.snapshots: dict[str, dict[str, Any]] = dict(bundle["creator_t0_snapshots"])
        logger.info(
            "Loaded InfluencerIntelAgent (%d creator snapshots, cqr_offset=+%.4f)",
            len(self.snapshots),
            self.cqr_offset,
        )

    def get_snapshot(self, creator_id: str) -> dict[str, Any] | None:
        """Return a creator's pre-T0 snapshot dictionary if available."""
        return self.snapshots.get(creator_id)

    def _adapt_features(
        self,
        snap: dict[str, Any],
        target_topic_id: str,
        preferred_format: ContentFormatPref,
        is_tutorial_goal: bool,
    ) -> tuple[dict[str, float], int, int]:
        """Customize a creator's pre-T0 feature vector for the requested campaign."""
        feats = dict(snap["base_features"])
        pre_total = max(1, int(snap["pre_t0_post_count"]))

        # 1. Adapt content format (Shorts vs Long-Form)
        if preferred_format == "short":
            fmt_count = int(snap["short_count"])
            feats["is_short"] = 1.0
            feats["creator_format_prior_count"] = float(fmt_count)
            feats["creator_format_share"] = float(fmt_count / pre_total)
            feats["creator_format_smoothed_lift"] = float(snap["short_smoothed_lift"])
            feats["duration_seconds_log"] = float(np.log1p(45.0))
        elif preferred_format == "long_form":
            fmt_count = int(snap["long_count"])
            feats["is_short"] = 0.0
            feats["creator_format_prior_count"] = float(fmt_count)
            feats["creator_format_share"] = float(fmt_count / pre_total)
            feats["creator_format_smoothed_lift"] = float(snap["long_smoothed_lift"])
            feats["duration_seconds_log"] = float(np.log1p(480.0))
        else:
            is_short_natural = int(round(feats.get("is_short", 0.0))) == 1
            fmt_count = int(snap["short_count"] if is_short_natural else snap["long_count"])

        # 2. Adapt topic affinity & sample count
        topic_stats: dict[str, dict[str, float]] = snap.get("topic_stats", {})
        t_info = topic_stats.get(target_topic_id)
        if t_info is not None:
            topic_count = int(round(float(t_info["count"])))
            topic_lift = float(t_info["smoothed_lift"])
        else:
            topic_count = 0
            topic_lift = 0.0

        if target_topic_id in self.topic_to_code:
            feats["topic_code"] = float(self.topic_to_code[target_topic_id])
        feats["creator_topic_prior_count"] = float(topic_count)
        feats["creator_topic_smoothed_lift"] = topic_lift

        # 3. Adapt tutorial/review style cue if requested by campaign goal
        if is_tutorial_goal:
            feats["is_tutorial_or_review"] = 1.0
            feats["creator_style_prior_count"] = float(snap["tutorial_count"])
            feats["creator_style_smoothed_lift"] = float(snap["tutorial_smoothed_lift"])

        return feats, topic_count, fmt_count

    def _classify_confidence(
        self,
        width_ratio: float,
        topic_count: int,
        format_count: int,
        preferred_format: ContentFormatPref,
    ) -> tuple[str, str]:
        """Map interval width and prior sample counts to a plain-language note."""
        if preferred_format != "any" and format_count < 4:
            fmt_name = "Shorts" if preferred_format == "short" else "long-form videos"
            return (
                "Wide Range",
                f"Wider 80% range ({width_ratio:.1f}x spread) — creator has only "
                f"{format_count} pre-T0 {fmt_name}.",
            )
        if topic_count < LOW_TOPIC_SAMPLE_THRESHOLD:
            return (
                "Wide Range",
                f"Less certain ({width_ratio:.1f}x 80% spread) — only {topic_count} "
                "prior posts in this exact sub-topic.",
            )
        if width_ratio >= WIDE_INTERVAL_RATIO_THRESHOLD:
            return (
                "Wide Range",
                f"High historical view volatility ({width_ratio:.1f}x 80% spread) "
                "from spike-driven uploads.",
            )
        if (
            width_ratio <= HIGH_CONFIDENCE_RATIO_THRESHOLD
            and topic_count >= HIGH_CONFIDENCE_SAMPLE_THRESHOLD
        ):
            return (
                "High",
                f"Tight calibrated 80% band ({width_ratio:.1f}x spread) backed by "
                f"{topic_count} prior posts in this topic.",
            )
        return (
            "Moderate",
            f"Calibrated 80% band ({width_ratio:.1f}x spread) based on "
            f"{topic_count} prior topic posts.",
        )

    def score_creators_batch(
        self,
        creator_topic_pairs: list[tuple[str, str]],
        preferred_format: ContentFormatPref = "any",
        is_tutorial_goal: bool = False,
    ) -> dict[str, IntelPredictionView]:
        """Predict calibrated low/median/high views for a batch of creators."""
        rows: list[dict[str, float]] = []
        meta_list: list[tuple[str, float, int, int]] = []

        for cid, target_topic_id in creator_topic_pairs:
            snap = self.snapshots.get(cid)
            if snap is None:
                continue
            feats, topic_cnt, fmt_cnt = self._adapt_features(
                snap=snap,
                target_topic_id=target_topic_id,
                preferred_format=preferred_format,
                is_tutorial_goal=is_tutorial_goal,
            )
            rows.append(feats)
            meta_list.append(
                (
                    cid,
                    float(snap["baseline_trailing_median_views"]),
                    topic_cnt,
                    fmt_cnt,
                )
            )

        if not rows:
            return {}

        x_df = pd.DataFrame(rows, columns=self.feature_columns)
        q10 = np.asarray(self.models[0.10].predict(x_df), dtype=float)
        q50 = np.asarray(self.models[0.50].predict(x_df), dtype=float)
        q90 = np.asarray(self.models[0.90].predict(x_df), dtype=float)
        ordered = np.sort(np.vstack([q10, q50, q90]), axis=0)
        q_low, q_med, q_high = ordered[0], ordered[1], ordered[2]

        results: dict[str, IntelPredictionView] = {}
        for idx, (cid, baseline_med, topic_cnt, fmt_cnt) in enumerate(meta_list):
            base_log = np.log1p(max(1.0, baseline_med))
            low_log = np.clip(base_log + q_low[idx] - self.cqr_offset, 0.0, 18.0)
            med_log = np.clip(base_log + q_med[idx], 0.0, 18.0)
            high_log = np.clip(base_log + q_high[idx] + self.cqr_offset, 0.0, 18.0)

            pred_low = float(np.maximum(1.0, np.expm1(low_log)))
            pred_med = float(np.maximum(1.0, np.expm1(med_log)))
            pred_high = float(np.maximum(pred_med, np.expm1(high_log)))
            pred_low = min(pred_low, pred_med)

            lift_pct = ((pred_med / max(baseline_med, 1.0)) - 1.0) * 100.0
            width_ratio = pred_high / max(pred_low, 1.0)
            conf_label, note = self._classify_confidence(
                width_ratio=width_ratio,
                topic_count=topic_cnt,
                format_count=fmt_cnt,
                preferred_format=preferred_format,
            )

            results[cid] = IntelPredictionView(
                baseline_median_views=round(baseline_med, 1),
                pred_views_low=round(pred_low, 1),
                pred_views_med=round(pred_med, 1),
                pred_views_high=round(pred_high, 1),
                expected_lift_vs_usual_pct=round(lift_pct, 1),
                interval_width_ratio=round(width_ratio, 2),
                topic_sample_count=topic_cnt,
                format_sample_count=fmt_cnt,
                confidence_label=conf_label,
                uncertainty_note=note,
            )

        return results
