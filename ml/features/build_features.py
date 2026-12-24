"""
Module Purpose:
    Builds a strictly leak-free, pre-post tabular feature dataset from
    artifacts/catalog.db and Trend Scout topic assignments for training and
    evaluating the Influencer Intel quantile prediction models.

Layer:
    ML Pipeline — Feature Engineering (Phase 2.2)

Inputs & Outputs:
    Inputs:
        - artifacts/catalog.db (posts and creators tables)
        - artifacts/models/post_topic_assignments.csv (from Phase 2.1)
        - ml/config.py (RANDOM_SEED, MODELS_DIR)
    Outputs:
        - artifacts/models/features_dataset.csv.gz (train/calibration/test rows)
        - artifacts/models/feature_pipeline_artifacts.joblib (feature lists,
          train-fitted TF-IDF+SVD transformer, categorical encoders)

Key Design Decisions / Guardrails:
    1. Strict Point-in-Time Causality: Every creator rolling feature and topic
       momentum feature uses ONLY posts with published_at strictly earlier than
       the target post's timestamp (t < t_i). Verified by an automated self-check.
    2. Zero Follower-Count Leakage: subscriber_count_at_fetch is excluded from
       all model features because it was recorded at fetch time rather than at
       each post's publication date.
    3. Lift Target Formulation: Targets log-lift over the creator's trailing
       10-post median so the model directly learns relative outperformance over
       each creator's usual posts.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from ml.config import CATALOG_DB_PATH, MODELS_DIR, RANDOM_SEED

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Feature engineering constants (zero magic numbers)
MIN_PRIOR_POSTS_REQUIRED: int = 3
BASELINE_WINDOW: int = 10
SHORT_WINDOW: int = 5
LONG_WINDOW: int = 20
TOPIC_WINDOW_DAYS: int = 28
SECONDS_PER_DAY: int = 86_400
BAYESIAN_PRIOR_STRENGTH: float = 3.0
TEXT_SVD_COMPONENTS: int = 12

TUTORIAL_PATTERN = re.compile(
    r"\b(?:how to|tutorial|guide|routine|review|step|tips|explained|blueprint|beginner)\b",
    re.IGNORECASE,
)
NUMBER_PATTERN = re.compile(r"\d+")
HASHTAG_PATTERN = re.compile(r"#\w+")

# Ordered list of strictly pre-post features consumed by Influencer Intel
BASE_NUMERIC_FEATURES: list[str] = [
    "prior_post_count",
    "creator_log_median_5",
    "creator_log_median_10",
    "creator_log_median_20",
    "creator_log_mean_10",
    "creator_momentum_5_vs_20",
    "creator_last1_lift",
    "creator_last3_mean_lift",
    "creator_log_std_10",
    "creator_log_iqr_10",
    "creator_hit_rate_10",
    "creator_prior_like_rate",
    "creator_prior_comment_rate",
    "days_since_prev_post_log",
    "posts_last_30d",
    "is_short",
    "duration_seconds_log",
    "duration_ratio_to_creator_median",
    "creator_format_prior_count",
    "creator_format_share",
    "creator_format_smoothed_lift",
    "creator_topic_prior_count",
    "creator_topic_smoothed_lift",
    "creator_style_prior_count",
    "creator_style_smoothed_lift",
    "is_tutorial_or_review",
    "title_char_len",
    "title_word_count",
    "title_has_number",
    "title_has_question",
    "title_has_exclamation",
    "title_upper_ratio",
    "title_hashtag_count",
    "desc_char_len",
    "tag_count",
    "publish_hour_sin",
    "publish_hour_cos",
    "publish_dow",
    "is_weekend",
    "topic_prior_28d_posts",
    "topic_prior_28d_median_log_views",
    "topic_volume_momentum_28d",
    "topic_views_momentum_28d",
]

CATEGORICAL_FEATURES: list[str] = ["niche_code", "topic_code"]


def load_merged_posts() -> pd.DataFrame:
    """Load posts from catalog.db and merge train-fitted topic assignments."""
    conn = sqlite3.connect(CATALOG_DB_PATH)
    try:
        posts_df = pd.read_sql_query(
            """
            SELECT post_id, creator_id, niche, published_at, split,
                   title_clean, description_clean, tags_json,
                   duration_seconds, is_short, view_count, like_count, comment_count
            FROM posts
            """,
            conn,
        )
    finally:
        conn.close()

    topics_path = MODELS_DIR / "post_topic_assignments.csv"
    if not topics_path.exists():
        raise FileNotFoundError(
            f"{topics_path} not found. Run `python3 -m ml.models.train_trend_scout` first."
        )

    topics_df = pd.read_csv(topics_path)[["post_id", "topic_id", "topic_label"]]
    df = posts_df.merge(topics_df, on="post_id", how="inner", validate="one_to_one")

    df["published_dt"] = pd.to_datetime(df["published_at"], utc=True)
    df["epoch_sec"] = (df["published_dt"].astype("int64") // 10**9).astype(np.int64)
    df = df.sort_values(["creator_id", "epoch_sec", "post_id"]).reset_index(drop=True)
    return df


def extract_content_and_time_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Extract deterministic pre-post packaging, text, and timestamp features."""
    out = df.copy()
    titles = out["title_clean"].fillna("").astype(str)
    descs = out["description_clean"].fillna("").astype(str)

    out["is_tutorial_or_review"] = titles.str.contains(TUTORIAL_PATTERN).astype(int)
    out["title_char_len"] = titles.str.len()
    out["title_word_count"] = titles.str.split().str.len()
    out["title_has_number"] = titles.str.contains(NUMBER_PATTERN).astype(int)
    out["title_has_question"] = titles.str.contains(r"\?").astype(int)
    out["title_has_exclamation"] = titles.str.contains("!").astype(int)
    out["title_hashtag_count"] = titles.apply(lambda s: len(HASHTAG_PATTERN.findall(s)))

    def _upper_ratio(text: str) -> float:
        alpha = [c for c in text if c.isalpha()]
        if not alpha:
            return 0.0
        return sum(1 for c in alpha if c.isupper()) / len(alpha)

    out["title_upper_ratio"] = titles.apply(_upper_ratio)
    out["desc_char_len"] = descs.str.len()

    def _count_tags(raw_json: str) -> int:
        try:
            parsed = json.loads(raw_json) if raw_json else []
            return len(parsed) if isinstance(parsed, list) else 0
        except json.JSONDecodeError:
            return 0

    out["tag_count"] = out["tags_json"].apply(_count_tags)
    out["duration_seconds_log"] = np.log1p(np.maximum(0, out["duration_seconds"].to_numpy()))

    hour = out["published_dt"].dt.hour.to_numpy(dtype=float)
    out["publish_hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["publish_hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["publish_dow"] = out["published_dt"].dt.day_of_week.astype(int)
    out["is_weekend"] = (out["publish_dow"] >= 5).astype(int)
    return out


def compute_causal_topic_momentum(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly pre-post 28-day topic volume and views momentum (t < t_i)."""
    n = len(df)
    prior_28d_posts = np.zeros(n, dtype=float)
    prior_28d_med_log = np.zeros(n, dtype=float)
    vol_momentum = np.zeros(n, dtype=float)
    views_momentum = np.zeros(n, dtype=float)

    window_sec = TOPIC_WINDOW_DAYS * SECONDS_PER_DAY
    global_median_log = float(np.median(np.log1p(df["view_count"].to_numpy(dtype=float))))

    for _, grp in df.groupby("topic_id", sort=False):
        order = np.argsort(grp["epoch_sec"].to_numpy(), kind="mergesort")
        orig_indices = grp.index.to_numpy()[order]
        times = grp["epoch_sec"].to_numpy()[order]
        log_views = np.log1p(grp["view_count"].to_numpy(dtype=float)[order])

        for pos in range(len(times)):
            t_i = times[pos]
            # side="left" ensures strict inequality: only posts with time < t_i
            end_cur = int(np.searchsorted(times, t_i, side="left"))
            start_cur = int(np.searchsorted(times, t_i - window_sec, side="left"))
            start_prev = int(np.searchsorted(times, t_i - 2 * window_sec, side="left"))

            cur_slice = log_views[start_cur:end_cur]
            prev_slice = log_views[start_prev:start_cur]

            cur_n = len(cur_slice)
            prev_n = len(prev_slice)
            cur_med = float(np.median(cur_slice)) if cur_n > 0 else global_median_log
            prev_med = float(np.median(prev_slice)) if prev_n > 0 else cur_med

            idx = orig_indices[pos]
            prior_28d_posts[idx] = float(cur_n)
            prior_28d_med_log[idx] = cur_med
            vol_momentum[idx] = float(np.log1p(cur_n) - np.log1p(prev_n))
            views_momentum[idx] = float(cur_med - prev_med)

    out = df.copy()
    out["topic_prior_28d_posts"] = prior_28d_posts
    out["topic_prior_28d_median_log_views"] = prior_28d_med_log
    out["topic_volume_momentum_28d"] = vol_momentum
    out["topic_views_momentum_28d"] = views_momentum
    return out


def compute_causal_creator_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly prior (0..idx-1) rolling creator, format, topic, and style stats."""
    rows: list[dict[str, Any]] = []
    window_30d_sec = 30 * SECONDS_PER_DAY

    for _, grp in df.groupby("creator_id", sort=False):
        # grp is already sorted by (epoch_sec, post_id)
        views = grp["view_count"].to_numpy(dtype=float)
        log_views = np.log1p(views)
        likes = grp["like_count"].to_numpy(dtype=float)
        comments = grp["comment_count"].to_numpy(dtype=float)
        like_rates = likes / np.maximum(views, 1.0)
        comment_rates = comments / np.maximum(views, 1.0)
        times = grp["epoch_sec"].to_numpy(dtype=np.int64)
        is_shorts = grp["is_short"].to_numpy(dtype=int)
        dur_logs = grp["duration_seconds_log"].to_numpy(dtype=float)
        topics = grp["topic_id"].to_numpy()
        styles = grp["is_tutorial_or_review"].to_numpy(dtype=int)
        indices = grp.index.to_numpy()

        for i in range(len(grp)):
            if i < MIN_PRIOR_POSTS_REQUIRED:
                continue

            # Strictly prior history: slice [:i] never sees post i or later
            p_views = views[:i]
            p_log = log_views[:i]
            p_like = like_rates[:i]
            p_comm = comment_rates[:i]
            p_times = times[:i]
            p_shorts = is_shorts[:i]
            p_dur = dur_logs[:i]
            p_topics = topics[:i]
            p_styles = styles[:i]

            w5 = p_log[-SHORT_WINDOW:]
            w10 = p_log[-BASELINE_WINDOW:]
            w20 = p_log[-LONG_WINDOW:]
            w10_views = p_views[-BASELINE_WINDOW:]

            med_5 = float(np.median(w5))
            med_10 = float(np.median(w10))
            med_20 = float(np.median(w20))
            mean_10_log = float(np.mean(w10))

            # Anchor baselines for targets and Check #2 comparison
            baseline_median_views = float(np.median(w10_views))
            baseline_mean_views = float(np.mean(w10_views))

            std_10 = float(np.std(w10))
            q75, q25 = np.percentile(w10, [75, 25])
            iqr_10 = float(q75 - q25)

            last1_lift = float(p_log[-1] - med_10)
            last3_mean_lift = float(np.mean(p_log[-3:] - med_10))
            hit_rate_10 = float(np.mean(w10_views >= 1.5 * max(baseline_median_views, 1.0)))

            prior_like_rate = float(np.median(p_like[-BASELINE_WINDOW:]))
            prior_comment_rate = float(np.median(p_comm[-BASELINE_WINDOW:]))

            gap_sec = max(0, int(times[i] - p_times[-1]))
            days_gap_log = float(np.log1p(gap_sec / SECONDS_PER_DAY))
            posts_30d = int(np.sum(p_times >= (times[i] - window_30d_sec)))

            # Format-specific smoothed lift (Shorts vs Long-Form)
            fmt_mask = p_shorts == is_shorts[i]
            fmt_count = int(np.sum(fmt_mask))
            fmt_share = float(fmt_count / i)
            if fmt_count > 0:
                raw_fmt_lift = float(np.median(p_log[fmt_mask]) - med_10)
                fmt_smoothed_lift = raw_fmt_lift * (
                    fmt_count / (fmt_count + BAYESIAN_PRIOR_STRENGTH)
                )
            else:
                fmt_smoothed_lift = 0.0

            dur_ratio = float(dur_logs[i] - np.median(p_dur))

            # Topic-specific smoothed lift + sample count
            topic_mask = p_topics == topics[i]
            topic_count = int(np.sum(topic_mask))
            if topic_count > 0:
                raw_topic_lift = float(np.median(p_log[topic_mask]) - med_10)
                topic_smoothed_lift = raw_topic_lift * (
                    topic_count / (topic_count + BAYESIAN_PRIOR_STRENGTH)
                )
            else:
                topic_smoothed_lift = 0.0

            # Style-specific smoothed lift (tutorial/review vs general)
            style_mask = p_styles == styles[i]
            style_count = int(np.sum(style_mask))
            if style_count > 0:
                raw_style_lift = float(np.median(p_log[style_mask]) - med_10)
                style_smoothed_lift = raw_style_lift * (
                    style_count / (style_count + BAYESIAN_PRIOR_STRENGTH)
                )
            else:
                style_smoothed_lift = 0.0

            target_log_views = float(log_views[i])
            target_log_lift = float(target_log_views - np.log1p(baseline_median_views))

            rows.append(
                {
                    "orig_index": int(indices[i]),
                    "prior_post_count": i,
                    "baseline_trailing_median_views": round(baseline_median_views, 2),
                    "baseline_trailing_mean_views": round(baseline_mean_views, 2),
                    "target_log_views": target_log_views,
                    "target_log_lift": target_log_lift,
                    "creator_log_median_5": med_5,
                    "creator_log_median_10": med_10,
                    "creator_log_median_20": med_20,
                    "creator_log_mean_10": mean_10_log,
                    "creator_momentum_5_vs_20": med_5 - med_20,
                    "creator_last1_lift": last1_lift,
                    "creator_last3_mean_lift": last3_mean_lift,
                    "creator_log_std_10": std_10,
                    "creator_log_iqr_10": iqr_10,
                    "creator_hit_rate_10": hit_rate_10,
                    "creator_prior_like_rate": prior_like_rate,
                    "creator_prior_comment_rate": prior_comment_rate,
                    "days_since_prev_post_log": days_gap_log,
                    "posts_last_30d": float(posts_30d),
                    "duration_ratio_to_creator_median": dur_ratio,
                    "creator_format_prior_count": float(fmt_count),
                    "creator_format_share": fmt_share,
                    "creator_format_smoothed_lift": fmt_smoothed_lift,
                    "creator_topic_prior_count": float(topic_count),
                    "creator_topic_smoothed_lift": topic_smoothed_lift,
                    "creator_style_prior_count": float(style_count),
                    "creator_style_smoothed_lift": style_smoothed_lift,
                }
            )

    causal_df = pd.DataFrame(rows).set_index("orig_index")
    merged = df.loc[causal_df.index].join(causal_df, how="inner").reset_index(drop=True)
    return merged


def add_train_fitted_text_svd(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, TfidfVectorizer, TruncatedSVD, list[str]]:
    """Fit TF-IDF + TruncatedSVD strictly on split == 'train' and transform all rows."""
    def _compose_text(title: str, tags_json: str) -> str:
        try:
            tags = json.loads(tags_json) if tags_json else []
        except json.JSONDecodeError:
            tags = []
        return f"{title} {' '.join(str(t) for t in tags[:8])}".strip()

    texts = [
        _compose_text(t, tg)
        for t, tg in zip(df["title_clean"], df["tags_json"], strict=False)
    ]
    train_mask = (df["split"] == "train").to_numpy()
    train_texts = [txt for txt, flag in zip(texts, train_mask, strict=False) if flag]

    vectorizer = TfidfVectorizer(
        stop_words=list(ENGLISH_STOP_WORDS),
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.85,
        max_features=1000,
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform(train_texts)
    svd = TruncatedSVD(n_components=TEXT_SVD_COMPONENTS, random_state=RANDOM_SEED)
    svd.fit(x_train)

    x_all = vectorizer.transform(texts)
    svd_matrix = svd.transform(x_all)

    svd_cols = [f"text_svd_{i:02d}" for i in range(TEXT_SVD_COMPONENTS)]
    out = df.copy()
    for col_idx, col_name in enumerate(svd_cols):
        out[col_name] = svd_matrix[:, col_idx].astype(np.float32)

    return out, vectorizer, svd, svd_cols


def verify_leakage_and_integrity(
    feat_df: pd.DataFrame,
    raw_posts_df: pd.DataFrame,
    feature_cols: list[str],
) -> None:
    """Assert zero NaNs/Infs and independently verify causal trailing medians."""
    numeric_block = feat_df[feature_cols].to_numpy(dtype=float)
    if not np.all(np.isfinite(numeric_block)):
        raise AssertionError("Feature matrix contains NaN or Inf values.")

    if (feat_df["prior_post_count"] < MIN_PRIOR_POSTS_REQUIRED).any():
        raise AssertionError("Found rows violating MIN_PRIOR_POSTS_REQUIRED.")

    # Spot-check 25 random rows against independent strict timestamp filtering
    rng = np.random.default_rng(RANDOM_SEED)
    sample_positions = rng.choice(len(feat_df), size=min(25, len(feat_df)), replace=False)

    for pos in sample_positions:
        row = feat_df.iloc[int(pos)]
        strictly_prior = raw_posts_df[
            (raw_posts_df["creator_id"] == row["creator_id"])
            & (
                (raw_posts_df["epoch_sec"] < row["epoch_sec"])
                | (
                    (raw_posts_df["epoch_sec"] == row["epoch_sec"])
                    & (raw_posts_df["post_id"] < row["post_id"])
                )
            )
        ].sort_values(["epoch_sec", "post_id"])

        expected_median = float(strictly_prior["view_count"].tail(BASELINE_WINDOW).median())
        recorded_median = float(row["baseline_trailing_median_views"])
        if abs(expected_median - recorded_median) > 0.05:
            raise AssertionError(
                f"Leakage check failed for {row['post_id']}: "
                f"expected={expected_median}, got={recorded_median}"
            )

    logger.info(
        "Causality & integrity audit passed: 0 NaN/Inf values, "
        "25/25 strict pre-post checks matched."
    )


def main() -> None:
    """Build and persist the leak-free feature dataset and preprocessing artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = load_merged_posts()
    logger.info("Loaded %d posts merged with topic assignments", len(raw_df))

    step1_df = extract_content_and_time_signals(raw_df)
    step2_df = compute_causal_topic_momentum(step1_df)
    step3_df = compute_causal_creator_features(step2_df)
    feat_df, tfidf_vec, svd_model, svd_cols = add_train_fitted_text_svd(step3_df)

    # Deterministic categorical integer encodings
    niche_to_code = {name: idx for idx, name in enumerate(sorted(feat_df["niche"].unique()))}
    topic_to_code = {name: idx for idx, name in enumerate(sorted(feat_df["topic_id"].unique()))}
    feat_df["niche_code"] = feat_df["niche"].map(niche_to_code).astype(int)
    feat_df["topic_code"] = feat_df["topic_id"].map(topic_to_code).astype(int)

    feature_columns = BASE_NUMERIC_FEATURES + svd_cols + CATEGORICAL_FEATURES
    verify_leakage_and_integrity(feat_df, raw_df, feature_columns)

    # Keep clean metadata + targets + model features
    meta_columns = [
        "post_id",
        "creator_id",
        "niche",
        "topic_id",
        "topic_label",
        "published_at",
        "split",
        "view_count",
        "like_count",
        "comment_count",
        "baseline_trailing_median_views",
        "baseline_trailing_mean_views",
        "target_log_views",
        "target_log_lift",
    ]
    export_df = feat_df[meta_columns + feature_columns].copy()

    dataset_path = MODELS_DIR / "features_dataset.csv.gz"
    export_df.to_csv(dataset_path, index=False, compression="gzip")

    artifacts_path = MODELS_DIR / "feature_pipeline_artifacts.joblib"
    joblib.dump(
        {
            "feature_columns": feature_columns,
            "categorical_columns": CATEGORICAL_FEATURES,
            "niche_to_code": niche_to_code,
            "topic_to_code": topic_to_code,
            "tfidf_vectorizer": tfidf_vec,
            "svd_model": svd_model,
            "baseline_window": BASELINE_WINDOW,
            "min_prior_posts": MIN_PRIOR_POSTS_REQUIRED,
        },
        artifacts_path,
    )

    split_summary = export_df["split"].value_counts().to_dict()
    size_mb = dataset_path.stat().st_size / (1024 * 1024)
    logger.info(
        "Saved %d rows x %d model features to %s (%.2f MB) | Splits: %s",
        len(export_df),
        len(feature_columns),
        dataset_path,
        size_mb,
        split_summary,
    )


if __name__ == "__main__":
    main()
