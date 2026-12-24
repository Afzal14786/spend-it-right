"""
Module Purpose:
    Trains the Trend Scout agent: discovers interpretable sub-topics within each
    creator niche and forecasts 4-week topic growth from historical weekly time
    series strictly prior to simulated "Today" (CUTOFF_DATE_T0).

Layer:
    ML Pipeline — Agent 1 Training: Trend Scout (Phase 2.1)

Inputs & Outputs:
    Inputs:
        - artifacts/catalog.db (anonymized posts table)
        - ml/config.py (RANDOM_SEED, CUTOFF_DATE_T0, MODELS_DIR)
    Outputs:
        - artifacts/models/trend_scout_bundle.joblib
        - artifacts/models/trend_scout_forecasts.json
        - artifacts/models/post_topic_assignments.csv

Key Design Decisions / Guardrails:
    1. Zero Data Leakage: Per-niche TF-IDF vectorizers and KMeans topic clusters
       are fitted ONLY on split == 'train' posts (< TRAIN_END_DATE). Weekly
       forecasts use ONLY posts strictly before CUTOFF_DATE_T0.
    2. Creator-Name Privacy Filter: Vocabulary terms must appear across at least
       MIN_CREATORS_PER_TERM distinct creators so individual creator names or
       personal catchphrases cannot leak into topic labels.
    3. Peaking-Trend Detection: Explicitly separates "Rising" (growing demand)
       from "Peaking" (crowded post volume with declining views-per-post).
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import warnings
from dataclasses import asdict, dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from statsmodels.tsa.holtwinters import Holt

from ml.config import CATALOG_DB_PATH, CUTOFF_DATE_T0, MODELS_DIR, RANDOM_SEED

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Topic discovery and forecasting constants (zero magic numbers)
SUBTOPICS_PER_NICHE: int = 4
MIN_CREATORS_PER_TERM: int = 3
LOOKBACK_WEEKS: int = 26
FORECAST_HORIZON_WEEKS: int = 4
MIN_WEEKS_FOR_HOLT: int = 8

# Generic YouTube and Hindi/English boilerplate tokens excluded from topic labels
DOMAIN_STOP_WORDS: frozenset[str] = frozenset(
    ENGLISH_STOP_WORDS
    | {
        "short",
        "shorts",
        "shortsfeed",
        "youtubeshorts",
        "ytshorts",
        "video",
        "videos",
        "youtube",
        "subscribe",
        "channel",
        "creator",
        "viral",
        "trending",
        "india",
        "indian",
        "hindi",
        "english",
        "2024",
        "2025",
        "2026",
        "new",
        "best",
        "top",
        "tips",
        "part",
        "day",
        "days",
        "time",
        "make",
        "like",
        "watch",
        "use",
        "using",
        "know",
        "just",
        "really",
        "don",
        "did",
        "got",
        "let",
        "amp",
        "quot",
        "ep",
        "episode",
        "full",
        "free",
        "life",
        "real",
        "truth",
        "things",
        "ways",
        "hai",
        "kya",
        "kaise",
        "mein",
        "aur",
        "nahi",
        "karo",
        "kare",
        "se",
        "ke",
        "ka",
        "ki",
        "ko",
        "minivlog",
        "dr",
        "sir",
    }
)

NICHE_DISPLAY_NAMES: dict[str, str] = {
    "skincare_beauty": "Skincare",
    "tech_gadgets": "Tech",
    "fitness_nutrition": "Fitness",
    "personal_finance": "Finance",
    "food_lifestyle": "Food",
    "college_productivity": "College",
}

NON_ALNUM_PATTERN = re.compile(r"[^a-zA-Z0-9\s]+")


@dataclass(frozen=True)
class TopicForecast:
    """Structured 4-week Trend Scout forecast for a single discovered topic."""

    topic_id: str
    niche: str
    topic_label: str
    top_keywords: list[str]
    status: str  # 'Rising' | 'Peaking' | 'Stable' | 'Declining'
    forecast_growth_pct: float
    volume_growth_pct: float
    views_per_post_growth_pct: float
    trend_multiplier: float
    recent_4w_post_count: int
    recent_4w_median_views: float
    forecast_uncertainty: float
    forecast_method: str


def clean_for_topic_model(title: str, tags_json: str) -> str:
    """Combine cleaned post title and tags into normalized topic modeling text."""
    try:
        tags = json.loads(tags_json) if tags_json else []
    except json.JSONDecodeError:
        tags = []
    tags_text = " ".join(str(t) for t in tags[:8])
    combined = f"{title} {title} {tags_text}".lower()
    return NON_ALNUM_PATTERN.sub(" ", combined)


def build_topic_label(niche: str, keywords: list[str], cluster_idx: int) -> str:
    """Generate a concise, readable topic name from top TF-IDF centroid terms."""
    prefix = NICHE_DISPLAY_NAMES.get(niche, niche.title())
    selected: list[str] = []
    seen_tokens: set[str] = set()
    for kw in keywords:
        tokens = set(kw.split())
        if not tokens or (tokens & seen_tokens):
            continue
        selected.append(kw.title())
        seen_tokens.update(tokens)
        if len(selected) == 3:
            break
    if not selected:
        return f"{prefix}: Cluster {cluster_idx + 1}"
    return f"{prefix}: {' & '.join(selected)}"


def load_posts_from_catalog() -> pd.DataFrame:
    """Load anonymized posts from artifacts/catalog.db."""
    conn = sqlite3.connect(CATALOG_DB_PATH)
    try:
        df = pd.read_sql_query(
            """
            SELECT post_id, creator_id, niche, published_at, split,
                   title_clean, tags_json, view_count, like_count, comment_count
            FROM posts
            ORDER BY published_at ASC
            """,
            conn,
        )
    finally:
        conn.close()

    df["published_dt"] = pd.to_datetime(df["published_at"], utc=True)
    df["topic_text"] = [
        clean_for_topic_model(t, tg)
        for t, tg in zip(df["title_clean"], df["tags_json"], strict=False)
    ]
    return df


def build_cross_creator_vocabulary(
    train_texts: list[str],
    train_creators: np.ndarray,
    min_creators: int = MIN_CREATORS_PER_TERM,
) -> list[str]:
    """Return TF-IDF terms shared by at least `min_creators` distinct creators.

    Prevents any single creator's name, nickname, or recurring personal hashtag
    from leaking into public topic clusters or labels.
    """
    prelim_vec = TfidfVectorizer(
        stop_words=list(DOMAIN_STOP_WORDS),
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.80,
        max_features=1200,
        sublinear_tf=True,
    )
    x_prelim = prelim_vec.fit_transform(train_texts)
    prelim_features = prelim_vec.get_feature_names_out()

    unique_creators, creator_indices = np.unique(train_creators, return_inverse=True)
    creator_post_matrix = csr_matrix(
        (
            np.ones(len(train_creators), dtype=np.int32),
            (creator_indices, np.arange(len(train_creators))),
        ),
        shape=(len(unique_creators), len(train_creators)),
    )
    creator_term_presence = (creator_post_matrix @ (x_prelim > 0).astype(np.int32)) > 0
    creator_counts = np.asarray(creator_term_presence.sum(axis=0)).ravel()

    vocab = [
        str(term)
        for term, count in zip(prelim_features, creator_counts, strict=False)
        if count >= min_creators and len(str(term)) >= 3
    ]
    if len(vocab) < 20:
        # Relax slightly only if a niche is very sparse
        vocab = [
            str(term)
            for term, count in zip(prelim_features, creator_counts, strict=False)
            if count >= 2 and len(str(term)) >= 3
        ]
    return sorted(vocab)[:800]


def fit_niche_topic_models(
    posts_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, list[str]], dict[str, str]]:
    """Fit per-niche TF-IDF + KMeans strictly on train posts and assign all posts."""
    assigned_df = posts_df.copy()
    assigned_df["topic_id"] = ""
    assigned_df["topic_label"] = ""

    niche_models: dict[str, dict[str, Any]] = {}
    topic_keywords: dict[str, list[str]] = {}
    topic_labels: dict[str, str] = {}

    for niche, niche_df in assigned_df.groupby("niche", sort=True):
        train_df = niche_df[niche_df["split"] == "train"]
        train_texts = train_df["topic_text"].tolist()
        train_creators = train_df["creator_id"].to_numpy()

        shared_vocab = build_cross_creator_vocabulary(train_texts, train_creators)
        vectorizer = TfidfVectorizer(
            vocabulary=shared_vocab,
            stop_words=list(DOMAIN_STOP_WORDS),
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        x_train = vectorizer.fit_transform(train_texts)
        n_clusters = min(SUBTOPICS_PER_NICHE, max(2, x_train.shape[0] // 40))

        kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=RANDOM_SEED,
            n_init=20,
        )
        kmeans.fit(x_train)

        feature_names = np.array(vectorizer.get_feature_names_out())
        cluster_to_topic_id: dict[int, str] = {}

        for cluster_idx in range(n_clusters):
            topic_id = f"{niche}_t{cluster_idx + 1}"
            cluster_to_topic_id[cluster_idx] = topic_id
            centroid = kmeans.cluster_centers_[cluster_idx]
            top_indices = centroid.argsort()[::-1][:8]
            keywords = [str(feature_names[i]) for i in top_indices if centroid[i] > 0]
            label = build_topic_label(str(niche), keywords, cluster_idx)
            topic_keywords[topic_id] = keywords[:6]
            topic_labels[topic_id] = label

        x_all = vectorizer.transform(niche_df["topic_text"].tolist())
        preds = kmeans.predict(x_all)
        mapped_ids = [cluster_to_topic_id[int(c)] for c in preds]
        mapped_labels = [topic_labels[tid] for tid in mapped_ids]

        assigned_df.loc[niche_df.index, "topic_id"] = mapped_ids
        assigned_df.loc[niche_df.index, "topic_label"] = mapped_labels

        niche_models[str(niche)] = {
            "vectorizer": vectorizer,
            "kmeans": kmeans,
            "cluster_to_topic_id": cluster_to_topic_id,
        }

    return assigned_df, niche_models, topic_keywords, topic_labels


def forecast_series_damped_holt(values: np.ndarray, horizon: int) -> tuple[np.ndarray, float, str]:
    """Forecast a weekly non-negative series using Damped Holt Exponential Smoothing."""
    y = np.asarray(values, dtype=float)
    active_points = int(np.sum(y > 0))

    if len(y) >= MIN_WEEKS_FOR_HOLT and active_points >= 4 and np.std(y) > 1e-6:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = Holt(
                    y,
                    damped_trend=True,
                    initialization_method="estimated",
                )
                fit = model.fit(optimized=True)
                preds = np.maximum(0.0, np.asarray(fit.forecast(horizon), dtype=float))
                residuals = y - np.asarray(fit.fittedvalues, dtype=float)
                resid_std = float(np.std(residuals))
                if np.all(np.isfinite(preds)):
                    return preds, resid_std, "holt_damped"
        except Exception:
            pass

    x = np.arange(len(y), dtype=float)
    weights = np.exp(np.linspace(-1.5, 0.0, len(y)))
    slope, intercept = np.polyfit(x, y, deg=1, w=weights)
    damped_slope = slope * 0.5
    last_level = float(np.mean(y[-min(4, len(y)) :]))
    steps = np.arange(1, horizon + 1, dtype=float)
    preds = np.maximum(0.0, last_level + damped_slope * steps)
    fitted = intercept + slope * x
    resid_std = float(np.std(y - fitted))
    return preds, resid_std, "damped_linear_fallback"


def compute_pct_change(baseline: float, forecast: float, clip_limit: float = 65.0) -> float:
    """Compute a safely bounded percentage change avoiding division instability."""
    denom = max(baseline, 0.5)
    raw_pct = ((forecast - baseline) / denom) * 100.0
    return float(np.clip(raw_pct, -clip_limit, clip_limit))


def classify_topic_status(
    composite_growth_pct: float,
    volume_growth_pct: float,
    vpp_growth_pct: float,
) -> tuple[str, float]:
    """Classify topic trajectory and return (status_label, bounded_trend_multiplier)."""
    if volume_growth_pct >= 5.0 and vpp_growth_pct <= -5.0:
        return "Peaking", 0.94
    if composite_growth_pct >= 8.0:
        multiplier = float(np.clip(1.0 + (composite_growth_pct / 100.0) * 0.35, 1.03, 1.18))
        return "Rising", round(multiplier, 3)
    if composite_growth_pct <= -8.0:
        multiplier = float(np.clip(1.0 + (composite_growth_pct / 100.0) * 0.30, 0.85, 0.96))
        return "Declining", round(multiplier, 3)
    return "Stable", 1.00


def forecast_all_topics(
    assigned_df: pd.DataFrame,
    topic_keywords: dict[str, list[str]],
    topic_labels: dict[str, str],
) -> list[TopicForecast]:
    """Build weekly pre-T0 time series and generate 4-week forecasts per topic."""
    t_cut = pd.Timestamp(CUTOFF_DATE_T0, tz="UTC")
    pre_df = assigned_df[assigned_df["published_dt"] < t_cut].copy()

    pre_df["week_start"] = (
        pre_df["published_dt"]
        - pd.to_timedelta(pre_df["published_dt"].dt.day_of_week, unit="D")
    ).dt.normalize()

    last_complete_week = (
        t_cut - pd.to_timedelta(t_cut.day_of_week, unit="D")
    ).normalize() - pd.Timedelta(days=7)
    week_grid = pd.date_range(
        end=last_complete_week,
        periods=LOOKBACK_WEEKS,
        freq="7D",
        tz="UTC",
    )

    forecasts: list[TopicForecast] = []

    for topic_id in sorted(topic_labels.keys()):
        topic_df = pre_df[pre_df["topic_id"] == topic_id]
        niche = str(topic_df["niche"].iloc[0]) if len(topic_df) > 0 else topic_id.rsplit("_", 1)[0]

        weekly = (
            topic_df.groupby("week_start")
            .agg(
                post_count=("view_count", "size"),
                total_views=("view_count", "sum"),
                median_views=("view_count", "median"),
            )
            .reindex(week_grid, fill_value=0.0)
        )

        vol_series = weekly["post_count"].to_numpy(dtype=float)
        demand_series = np.log1p(weekly["total_views"].to_numpy(dtype=float))
        vpp_series = np.log1p(weekly["median_views"].to_numpy(dtype=float))

        vol_fc, _, _ = forecast_series_damped_holt(vol_series, FORECAST_HORIZON_WEEKS)
        demand_fc, demand_resid, method_name = forecast_series_damped_holt(
            demand_series, FORECAST_HORIZON_WEEKS
        )
        vpp_fc, _, _ = forecast_series_damped_holt(vpp_series, FORECAST_HORIZON_WEEKS)

        recent_vol = float(np.mean(vol_series[-4:]))
        recent_demand = float(np.mean(demand_series[-4:]))
        recent_vpp = float(np.mean(vpp_series[-4:]))

        vol_growth_pct = compute_pct_change(recent_vol, float(np.mean(vol_fc)))
        demand_growth_pct = float(
            np.clip((np.expm1(float(np.mean(demand_fc)) - recent_demand)) * 100.0, -60.0, 65.0)
        )
        vpp_growth_pct = float(
            np.clip((np.expm1(float(np.mean(vpp_fc)) - recent_vpp)) * 100.0, -60.0, 65.0)
        )

        composite_growth_pct = round(0.60 * demand_growth_pct + 0.40 * vpp_growth_pct, 1)
        status, multiplier = classify_topic_status(
            composite_growth_pct=composite_growth_pct,
            volume_growth_pct=vol_growth_pct,
            vpp_growth_pct=vpp_growth_pct,
        )

        recent_4w_mask = topic_df["week_start"] >= week_grid[-4]
        recent_4w_posts = topic_df[recent_4w_mask]
        recent_4w_count = int(len(recent_4w_posts))
        recent_4w_median = (
            float(recent_4w_posts["view_count"].median()) if recent_4w_count > 0 else 0.0
        )

        uncertainty = round(float(demand_resid / max(recent_demand, 1.0)), 3)

        forecasts.append(
            TopicForecast(
                topic_id=topic_id,
                niche=niche,
                topic_label=topic_labels[topic_id],
                top_keywords=topic_keywords[topic_id],
                status=status,
                forecast_growth_pct=composite_growth_pct,
                volume_growth_pct=round(vol_growth_pct, 1),
                views_per_post_growth_pct=round(vpp_growth_pct, 1),
                trend_multiplier=multiplier,
                recent_4w_post_count=recent_4w_count,
                recent_4w_median_views=round(recent_4w_median, 1),
                forecast_uncertainty=uncertainty,
                forecast_method=method_name,
            )
        )

    return forecasts


def main() -> None:
    """Train Trend Scout topic models, forecast 4-week trajectories, and save artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    posts_df = load_posts_from_catalog()
    logger.info("Loaded %d posts from %s", len(posts_df), CATALOG_DB_PATH)

    assigned_df, niche_models, topic_keywords, topic_labels = fit_niche_topic_models(posts_df)
    forecasts = forecast_all_topics(assigned_df, topic_keywords, topic_labels)

    assignments_path = MODELS_DIR / "post_topic_assignments.csv"
    assigned_df[["post_id", "creator_id", "niche", "topic_id", "topic_label"]].to_csv(
        assignments_path, index=False
    )

    forecasts_payload = {
        "as_of_cutoff_t0": CUTOFF_DATE_T0,
        "forecast_horizon_weeks": FORECAST_HORIZON_WEEKS,
        "lookback_weeks": LOOKBACK_WEEKS,
        "num_topics": len(forecasts),
        "topics": [asdict(f) for f in forecasts],
    }
    forecasts_json_path = MODELS_DIR / "trend_scout_forecasts.json"
    with forecasts_json_path.open("w", encoding="utf-8") as fh:
        json.dump(forecasts_payload, fh, indent=2)

    bundle_path = MODELS_DIR / "trend_scout_bundle.joblib"
    joblib.dump(
        {
            "as_of_cutoff_t0": CUTOFF_DATE_T0,
            "niche_models": niche_models,
            "topic_keywords": topic_keywords,
            "topic_labels": topic_labels,
            "forecasts_by_id": {f.topic_id: asdict(f) for f in forecasts},
        },
        bundle_path,
    )

    status_counts: dict[str, int] = {}
    for fc in forecasts:
        status_counts[fc.status] = status_counts.get(fc.status, 0) + 1

    logger.info("Trend Scout trained on %d topics | Status mix: %s", len(forecasts), status_counts)
    logger.info("Saved artifacts to %s", MODELS_DIR)
    print("\n=== TREND SCOUT 4-WEEK FORECASTS (AS OF T0 = 2026-11-24) ===")
    for fc in sorted(forecasts, key=lambda x: x.forecast_growth_pct, reverse=True):
        print(
            f"  [{fc.status:<9}] {fc.topic_id:<24} | Growth: {fc.forecast_growth_pct:+5.1f}% "
            f"| Mult: {fc.trend_multiplier:.2f}x | {fc.topic_label}"
        )


if __name__ == "__main__":
    main()
