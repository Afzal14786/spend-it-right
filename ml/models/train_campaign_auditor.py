"""
Module Purpose:
    Trains the Campaign Auditor agent: detects unusual engagement patterns via
    niche-normalized Isolation Forest anomaly scoring and builds pre-T0 creator
    content/brand-suitability profiles for runtime brand-fit matching.

Layer:
    ML Pipeline — Agent 3 Training: Campaign Auditor (Phase 2.4)

Inputs & Outputs:
    Inputs:
        - artifacts/catalog.db (anonymized creators and posts tables)
        - artifacts/models/post_topic_assignments.csv (from Phase 2.1)
        - ml/config.py (CATALOG_DB_PATH, CUTOFF_DATE_T0, MODELS_DIR, RANDOM_SEED)
    Outputs:
        - artifacts/models/campaign_auditor_bundle.joblib
        - artifacts/models/campaign_auditor_profiles.json

Key Design Decisions / Guardrails:
    1. Strict Pre-T0 Scope: All engagement ratios, anomaly models, and content
       profiles use ONLY posts with published_at < CUTOFF_DATE_T0 to prevent
       data leakage into the Phase 3 future portfolio backtest.
    2. Ethical Neutral Framing: Unusual patterns are surfaced as neutral
       verification checks ("Needs Check" / "Verify Closely") with specific
       metric triggers — never framed as fraud or bot accusations.
    3. Niche-Relative Normalization: Engagement ratios are standardized within
       each niche using robust median/IQR scaling so differences between Shorts
       and long-form niches do not create false positives.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import RobustScaler

from ml.config import CATALOG_DB_PATH, CUTOFF_DATE_T0, MODELS_DIR, RANDOM_SEED

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Anomaly detection hyperparameters (zero magic numbers)
ISOLATION_FOREST_TREES: int = 200
ISOLATION_CONTAMINATION: float = 0.14
SEVERE_ANOMALY_PERCENTILE: float = 5.0
ZSCORE_TRIGGER_THRESHOLD: float = 1.8

# Audit haircuts applied by the Conflict Resolver / Risk-Adjusted Scorer
AUDIT_HAIRCUT_BY_STATUS: dict[str, float] = {
    "Verified Consistent": 1.00,
    "Needs Check": 0.80,
    "Verify Closely": 0.65,
}

AUDIT_FEATURE_COLUMNS: list[str] = [
    "log_median_like_rate",
    "log_median_comment_rate",
    "log_comment_to_like_ratio",
    "like_rate_cv",
    "view_spike_ratio_log",
    "zero_comment_share",
    "log_views_iqr",
]

# Non-capturing patterns for deterministic tone & brand-safety classification
TONE_PATTERNS: dict[str, re.Pattern[str]] = {
    "budget_student": re.compile(
        r"\b(?:budget|affordable|under \d+|cheap|student|college|hostel|save|saving|free)\b",
        re.IGNORECASE,
    ),
    "educational_tutorial": re.compile(
        r"\b(?:how to|tutorial|guide|explained|review|routine|step|tips|beginner|science)\b",
        re.IGNORECASE,
    ),
    "premium_luxury": re.compile(
        r"\b(?:luxury|expensive|premium|flagship|pro max|designer|high end|haul)\b",
        re.IGNORECASE,
    ),
    "promotional_heavy": re.compile(
        r"\b(?:coupon|promo code|use code|discount|sponsored|affiliate|buy now|sale|link in)\b",
        re.IGNORECASE,
    ),
    "safety_caution": re.compile(
        r"\b(?:gambling|betting|casino|dream11|crypto pump|get rich quick|"
        r"steroid|extreme crash diet|drama|exposed|roast|controversy|scam)\b",
        re.IGNORECASE,
    ),
}

NON_ALNUM_PATTERN = re.compile(r"[^a-zA-Z0-9\s]+")


@dataclass(frozen=True)
class CreatorAuditProfile:
    """Structured Campaign Auditor assessment for a single anonymized creator."""

    creator_id: str
    display_handle: str
    niche: str
    audit_status: str  # 'Verified Consistent' | 'Needs Check' | 'Verify Closely'
    trust_score: float  # 0-100 interpretable consistency score
    audit_haircut: float  # Multiplier in [0.65, 1.00]
    anomaly_decision_score: float
    is_iso_outlier: bool
    median_like_rate_pct: float
    median_comment_rate_pct: float
    view_spike_ratio: float
    zero_comment_share_pct: float
    verification_notes: list[str]
    brand_safety_status: str  # 'Brand Safe' | 'Tone Review Recommended'
    tone_scores: dict[str, float]
    style_tags: list[str]


def load_pre_t0_catalog() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load creators and strictly pre-T0 posts merged with topic labels."""
    conn = sqlite3.connect(CATALOG_DB_PATH)
    try:
        creators_df = pd.read_sql_query(
            """
            SELECT creator_id, display_handle, niche, creator_tier,
                   dominant_format, pre_t0_post_count, pre_t0_median_views,
                   bio_summary_clean
            FROM creators
            ORDER BY creator_id ASC
            """,
            conn,
        )
        posts_df = pd.read_sql_query(
            """
            SELECT post_id, creator_id, niche, published_at, split,
                   title_clean, description_clean, tags_json,
                   is_short, view_count, like_count, comment_count
            FROM posts
            WHERE split IN ('train', 'calibration')
            ORDER BY creator_id ASC, published_at ASC
            """,
            conn,
        )
    finally:
        conn.close()

    posts_df["published_dt"] = pd.to_datetime(posts_df["published_at"], utc=True)
    t_cut = pd.Timestamp(CUTOFF_DATE_T0, tz="UTC")
    posts_df = posts_df[posts_df["published_dt"] < t_cut].copy()

    topics_path = MODELS_DIR / "post_topic_assignments.csv"
    if topics_path.exists():
        topics_df = pd.read_csv(topics_path)[["post_id", "topic_id", "topic_label"]]
        posts_df = posts_df.merge(topics_df, on="post_id", how="left")
    else:
        posts_df["topic_id"] = "unknown"
        posts_df["topic_label"] = "General"

    return creators_df, posts_df


def compute_creator_audit_metrics(
    creators_df: pd.DataFrame,
    posts_df: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate pre-T0 engagement health, tone ratios, and corpus text per creator."""
    records: list[dict[str, Any]] = []

    for creator in creators_df.itertuples(index=False):
        cid = str(creator.creator_id)
        grp = posts_df[posts_df["creator_id"] == cid]
        if len(grp) == 0:
            continue

        views = grp["view_count"].to_numpy(dtype=float)
        likes = grp["like_count"].to_numpy(dtype=float)
        comments = grp["comment_count"].to_numpy(dtype=float)
        safe_views = np.maximum(views, 1.0)

        like_rates = likes / safe_views
        comment_rates = comments / safe_views
        comment_to_like = comments / np.maximum(likes, 1.0)

        med_like_rate = float(np.median(like_rates))
        med_comment_rate = float(np.median(comment_rates))
        med_c2l = float(np.median(comment_to_like))

        mean_like_rate = float(np.mean(like_rates))
        like_rate_cv = (
            float(np.std(like_rates) / mean_like_rate) if mean_like_rate > 1e-6 else 0.0
        )

        med_views = float(np.median(views))
        p95_views = float(np.percentile(views, 95))
        view_spike_ratio = float(p95_views / max(med_views, 1.0))

        # Fraction of substantial-reach posts (>1,000 views) with zero comments
        reach_mask = views >= 1_000
        if np.any(reach_mask):
            zero_comment_share = float(np.mean(comments[reach_mask] == 0))
        else:
            zero_comment_share = float(np.mean(comments == 0))

        log_views = np.log1p(views)
        q75, q25 = np.percentile(log_views, [75, 25])
        log_views_iqr = float(q75 - q25)

        # Build creator content text & tone ratios from pre-T0 titles, tags, and bio
        titles = grp["title_clean"].fillna("").astype(str).tolist()
        descs = grp["description_clean"].fillna("").astype(str).tolist()
        tag_tokens: list[str] = []
        for raw_tags in grp["tags_json"].fillna("[]"):
            try:
                parsed = json.loads(str(raw_tags))
                if isinstance(parsed, list):
                    tag_tokens.extend(str(t) for t in parsed[:8])
            except json.JSONDecodeError:
                continue

        combined_posts = [f"{t} {d[:160]}" for t, d in zip(titles, descs, strict=False)]
        tone_ratios: dict[str, float] = {}
        for tone_name, pattern in TONE_PATTERNS.items():
            hits = sum(1 for txt in combined_posts if pattern.search(txt))
            tone_ratios[tone_name] = round(hits / max(len(combined_posts), 1), 3)

        corpus_raw = " ".join(
            [
                str(creator.niche).replace("_", " "),
                str(creator.bio_summary_clean or ""),
                " ".join(titles),
                " ".join(tag_tokens[:80]),
            ]
        ).lower()
        corpus_clean = NON_ALNUM_PATTERN.sub(" ", corpus_raw)

        short_share = float(grp["is_short"].mean())
        records.append(
            {
                "creator_id": cid,
                "display_handle": str(creator.display_handle),
                "niche": str(creator.niche),
                "dominant_format": str(creator.dominant_format),
                "short_share": short_share,
                "med_like_rate": med_like_rate,
                "med_comment_rate": med_comment_rate,
                "med_c2l": med_c2l,
                "view_spike_ratio": view_spike_ratio,
                "log_median_like_rate": float(np.log1p(med_like_rate * 1000.0)),
                "log_median_comment_rate": float(np.log1p(med_comment_rate * 1000.0)),
                "log_comment_to_like_ratio": float(np.log1p(med_c2l * 1000.0)),
                "like_rate_cv": float(np.clip(like_rate_cv, 0.0, 5.0)),
                "view_spike_ratio_log": float(np.log1p(view_spike_ratio)),
                "zero_comment_share": zero_comment_share,
                "log_views_iqr": log_views_iqr,
                "tone_ratios": tone_ratios,
                "corpus_clean": corpus_clean,
            }
        )

    return pd.DataFrame(records)


def compute_niche_relative_zscores(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Standardize engagement audit features within each niche using median/IQR."""
    z_df = pd.DataFrame(index=metrics_df.index)

    for col in AUDIT_FEATURE_COLUMNS:
        z_col = f"z_{col}"
        z_vals = np.zeros(len(metrics_df), dtype=float)

        for _, grp in metrics_df.groupby("niche", sort=False):
            vals = grp[col].to_numpy(dtype=float)
            med = float(np.median(vals))
            q75, q25 = np.percentile(vals, [75, 25])
            scale = float((q75 - q25) / 1.349)  # IQR-based robust std estimate
            if scale < 1e-4:
                scale = max(float(np.std(vals)), 1e-4)
            z_vals[grp.index.to_numpy()] = np.clip((vals - med) / scale, -5.0, 5.0)

        z_df[z_col] = z_vals

    return z_df


def build_verification_notes(row: pd.Series, z_row: pd.Series) -> list[str]:
    """Generate neutral, evidence-backed verification notes from robust Z-scores."""
    notes: list[str] = []

    if float(z_row["z_log_median_comment_rate"]) <= -ZSCORE_TRIGGER_THRESHOLD:
        notes.append(
            "Comment-to-view ratio is noticeably lower than niche peers — "
            "worth checking audience interaction quality."
        )
    if float(z_row["z_log_median_like_rate"]) <= -ZSCORE_TRIGGER_THRESHOLD:
        notes.append(
            "Like-to-view ratio trails niche peers — review recent posts to "
            "confirm active viewer engagement."
        )
    if float(z_row["z_log_median_like_rate"]) >= (ZSCORE_TRIGGER_THRESHOLD + 0.5):
        notes.append(
            "Unusually high like-to-view ratio relative to peers — verify "
            "whether engagement reflects organic community response."
        )
    if float(z_row["z_log_comment_to_like_ratio"]) <= -ZSCORE_TRIGGER_THRESHOLD:
        notes.append(
            "High likes relative to very few comments compared with niche norms "
            "— verify audience depth before larger spends."
        )
    if float(row["zero_comment_share"]) >= 0.25:
        pct = round(float(row["zero_comment_share"]) * 100.0)
        notes.append(
            f"{pct}% of pre-T0 posts with >1K views have zero comments "
            "(comments may be limited or audience mostly passive)."
        )
    if float(z_row["z_view_spike_ratio_log"]) >= ZSCORE_TRIGGER_THRESHOLD:
        notes.append(
            f"Reach is heavily spike-driven (95th-pct views are "
            f"{float(row['view_spike_ratio']):.1f}x median) — expect wider outcome swings."
        )
    if float(z_row["z_like_rate_cv"]) >= ZSCORE_TRIGGER_THRESHOLD:
        notes.append(
            "Engagement rate fluctuates sharply across uploads — review "
            "consistency across recent sponsored vs. organic posts."
        )

    if not notes:
        notes.append(
            "Engagement ratios, comment depth, and view stability align closely "
            "with niche peers across pre-T0 uploads."
        )

    return notes[:3]


def derive_style_tags(row: pd.Series, audit_status: str) -> list[str]:
    """Produce concise descriptive tags used by the Co-Pilot and UI cards."""
    tags: list[str] = []
    tone: dict[str, float] = row["tone_ratios"]

    if float(row["short_share"]) >= 0.70:
        tags.append("short_form_first")
    elif float(row["short_share"]) <= 0.30:
        tags.append("long_form_deep_dive")
    else:
        tags.append("mixed_format")

    if tone.get("educational_tutorial", 0.0) >= 0.25:
        tags.append("tutorial_review_focused")
    if tone.get("budget_student", 0.0) >= 0.15:
        tags.append("budget_student_friendly")
    if tone.get("premium_luxury", 0.0) >= 0.15:
        tags.append("premium_leaning")
    if tone.get("promotional_heavy", 0.0) >= 0.25:
        tags.append("frequent_promotions")
    if audit_status == "Verified Consistent" and float(row["log_views_iqr"]) <= 1.1:
        tags.append("steady_audience_reach")

    return tags


def fit_content_vectorizer(metrics_df: pd.DataFrame) -> tuple[TfidfVectorizer, Any]:
    """Fit a lightweight creator-level TF-IDF matrix for runtime brand-fit scoring."""
    vectorizer = TfidfVectorizer(
        stop_words=list(ENGLISH_STOP_WORDS),
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.85,
        max_features=2000,
        sublinear_tf=True,
    )
    corpus = metrics_df["corpus_clean"].tolist()
    creator_tfidf_matrix = vectorizer.fit_transform(corpus)
    return vectorizer, creator_tfidf_matrix


def main() -> None:
    """Train Campaign Auditor anomaly & brand-suitability models and save artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    creators_df, posts_df = load_pre_t0_catalog()
    logger.info(
        "Loaded %d creators and %d strictly pre-T0 posts for Campaign Auditor",
        len(creators_df),
        len(posts_df),
    )

    metrics_df = compute_creator_audit_metrics(creators_df, posts_df)
    z_df = compute_niche_relative_zscores(metrics_df)
    z_cols = list(z_df.columns)

    scaler = RobustScaler()
    x_scaled = scaler.fit_transform(z_df[z_cols].to_numpy(dtype=float))

    iso_forest = IsolationForest(
        n_estimators=ISOLATION_FOREST_TREES,
        contamination=ISOLATION_CONTAMINATION,
        random_state=RANDOM_SEED,
    )
    iso_forest.fit(x_scaled)

    decision_scores = np.asarray(iso_forest.decision_function(x_scaled), dtype=float)
    iso_preds = np.asarray(iso_forest.predict(x_scaled), dtype=int)  # -1 = outlier, 1 = inlier

    # Convert decision scores smoothly to a 0-100 interpretable consistency score
    min_s = float(np.min(decision_scores))
    max_s = float(np.max(decision_scores))
    norm_trust = (decision_scores - min_s) / max(max_s - min_s, 1e-6)
    severe_cutoff = float(np.percentile(decision_scores, SEVERE_ANOMALY_PERCENTILE))

    profiles: list[CreatorAuditProfile] = []
    for idx in range(len(metrics_df)):
        row = metrics_df.iloc[idx]
        z_row = z_df.iloc[idx]
        score_i = float(decision_scores[idx])
        is_outlier = bool(iso_preds[idx] == -1)

        notes = build_verification_notes(row, z_row)
        has_specific_flags = not notes[0].startswith("Engagement ratios, comment depth")

        if score_i <= severe_cutoff:
            audit_status = "Verify Closely"
        elif is_outlier or (len(notes) >= 2 and has_specific_flags):
            audit_status = "Needs Check"
        else:
            audit_status = "Verified Consistent"

        tone_scores: dict[str, float] = row["tone_ratios"]
        brand_safety_status = (
            "Tone Review Recommended"
            if tone_scores.get("safety_caution", 0.0) >= 0.08
            else "Brand Safe"
        )

        trust_score = round(float(np.clip(30.0 + norm_trust[idx] * 68.0, 25.0, 99.0)), 1)
        style_tags = derive_style_tags(row, audit_status)

        profiles.append(
            CreatorAuditProfile(
                creator_id=str(row["creator_id"]),
                display_handle=str(row["display_handle"]),
                niche=str(row["niche"]),
                audit_status=audit_status,
                trust_score=trust_score,
                audit_haircut=AUDIT_HAIRCUT_BY_STATUS[audit_status],
                anomaly_decision_score=round(score_i, 4),
                is_iso_outlier=is_outlier,
                median_like_rate_pct=round(float(row["med_like_rate"]) * 100.0, 2),
                median_comment_rate_pct=round(float(row["med_comment_rate"]) * 100.0, 3),
                view_spike_ratio=round(float(row["view_spike_ratio"]), 2),
                zero_comment_share_pct=round(float(row["zero_comment_share"]) * 100.0, 1),
                verification_notes=notes,
                brand_safety_status=brand_safety_status,
                tone_scores=tone_scores,
                style_tags=style_tags,
            )
        )

    # Fit creator-level TF-IDF matrix for fast runtime brand-goal similarity
    content_vectorizer, creator_tfidf_matrix = fit_content_vectorizer(metrics_df)
    creator_ids_order = metrics_df["creator_id"].tolist()

    # Save human-readable JSON profiles
    status_counts: dict[str, int] = {}
    safety_counts: dict[str, int] = {}
    for prof in profiles:
        status_counts[prof.audit_status] = status_counts.get(prof.audit_status, 0) + 1
        safety_counts[prof.brand_safety_status] = (
            safety_counts.get(prof.brand_safety_status, 0) + 1
        )

    profiles_payload = {
        "as_of_cutoff_t0": CUTOFF_DATE_T0,
        "num_creators": len(profiles),
        "audit_status_counts": status_counts,
        "brand_safety_counts": safety_counts,
        "ethical_framing_note": (
            "Flagged metrics indicate statistical patterns worth verifying before "
            "contracting and are not accusations of inauthentic behavior."
        ),
        "profiles": [asdict(p) for p in profiles],
    }
    profiles_json_path = MODELS_DIR / "campaign_auditor_profiles.json"
    with profiles_json_path.open("w", encoding="utf-8") as fh:
        json.dump(profiles_payload, fh, indent=2)

    # Save serialized bundle for backend runtime
    bundle_path = MODELS_DIR / "campaign_auditor_bundle.joblib"
    joblib.dump(
        {
            "as_of_cutoff_t0": CUTOFF_DATE_T0,
            "iso_forest": iso_forest,
            "scaler": scaler,
            "z_feature_columns": z_cols,
            "content_vectorizer": content_vectorizer,
            "creator_tfidf_matrix": creator_tfidf_matrix,
            "creator_ids_order": creator_ids_order,
            "profiles_by_id": {p.creator_id: asdict(p) for p in profiles},
        },
        bundle_path,
    )

    logger.info(
        "Campaign Auditor trained on %d creators | Audit mix: %s | Safety mix: %s",
        len(profiles),
        status_counts,
        safety_counts,
    )
    print("\n=== CAMPAIGN AUDITOR SUMMARY (PRE-T0 = 2026-11-24) ===")
    print(f"  Audit Status Mix : {status_counts}")
    print(f"  Brand Safety Mix : {safety_counts}")
    print("\n=== SAMPLE FLAGGED CREATORS (NEUTRAL VERIFICATION ITEMS) ===")
    flagged = [p for p in profiles if p.audit_status != "Verified Consistent"]
    for prof in sorted(flagged, key=lambda x: x.anomaly_decision_score)[:6]:
        print(
            f"  [{prof.audit_status:<14}] {prof.display_handle:<14} ({prof.niche:<20}) "
            f"| Trust: {prof.trust_score:4.1f} | Haircut: {prof.audit_haircut:.2f}x"
        )
        print(f"      -> {prof.verification_notes[0]}")


if __name__ == "__main__":
    main()
