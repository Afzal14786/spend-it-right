"""
Module Purpose:
    Executes Check #2 of the mandatory validation suite: benchmarks the trained
    Influencer Intel model against two required baselines on unseen future posts
    (>= CUTOFF_DATE_T0):
      1. Creator's own recent trailing average / median baseline
      2. Zero-shot LLM (Gemini) asked to predict views from identical pre-post info

Layer:
    ML Pipeline — Evaluation & Baselines (Phase 3.1)

Inputs & Outputs:
    Inputs:
        - artifacts/models/influencer_intel_test_predictions.csv (Phase 2.3)
        - artifacts/models/features_dataset.csv.gz (Phase 2.2)
        - artifacts/catalog.db (cleaned post titles for LLM prompt context)
        - GEMINI_API_KEY & GEMINI_CHAT_MODEL from .env
    Outputs:
        - artifacts/reports/llm_baseline_predictions.csv (cached reproducible slice)
        - artifacts/reports/baselines_comparison.json (full + stratified metrics)

Key Design Decisions / Guardrails:
    1. Fair Apples-to-Apples Prompting: The LLM receives the exact same pre-post
       signals available to LightGBM (rolling medians, format/topic lift, duration,
       and scrubbed post title) — zero future data, zero raw creator identities.
    2. Quota-Efficient Batching: Evaluates a deterministic stratified sample of
       120 test posts (20 per niche, seed=42) in batches of 10 (12 API calls).
    3. Reproducible Caching: Cached CSV predictions ensure judges and downstream
       report scripts reproduce exact metrics without re-calling external APIs.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import time
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel
from scipy.stats import spearmanr

from ml.config import CATALOG_DB_PATH, CUTOFF_DATE_T0, MODELS_DIR, RANDOM_SEED, REPORTS_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Deterministic stratified evaluation settings (zero magic numbers)
LLM_SAMPLE_PER_NICHE: int = 20  # 20 x 6 niches = 120 test posts
LLM_BATCH_SIZE: int = 10  # 12 API calls total
LLM_MAX_RETRIES: int = 3
LLM_RETRY_BACKOFF_SEC: float = 2.0


class SinglePostPrediction(BaseModel):
    """Structured single-post view count guess returned by Gemini."""

    post_id: str
    predicted_views: float


class BatchPostPredictions(BaseModel):
    """Structured batch response for zero-shot LLM view forecasting."""

    predictions: list[SinglePostPrediction]


def compute_metrics(actual_views: np.ndarray, pred_views: np.ndarray) -> dict[str, float]:
    """Compute Log-MAE, Log-RMSE, MdAPE (%), and Spearman rank correlation."""
    actual = np.asarray(actual_views, dtype=float)
    pred = np.maximum(1.0, np.asarray(pred_views, dtype=float))

    actual_log = np.log1p(actual)
    pred_log = np.log1p(pred)

    log_mae = float(np.mean(np.abs(actual_log - pred_log)))
    log_rmse = float(np.sqrt(np.mean((actual_log - pred_log) ** 2)))
    mdape = float(np.median(np.abs(actual - pred) / np.maximum(actual, 1.0)) * 100.0)
    spearman_r = float(spearmanr(actual, pred).statistic)

    return {
        "log_mae": round(log_mae, 4),
        "log_rmse": round(log_rmse, 4),
        "mdape_pct": round(mdape, 2),
        "spearman_r": round(spearman_r, 4),
    }


def load_test_evaluation_frame() -> pd.DataFrame:
    """Merge test predictions, strictly pre-post features, and scrubbed titles."""
    preds_path = MODELS_DIR / "influencer_intel_test_predictions.csv"
    feats_path = MODELS_DIR / "features_dataset.csv.gz"
    if not preds_path.exists() or not feats_path.exists():
        raise FileNotFoundError(
            "Missing Phase 2.2/2.3 outputs. Run build_features and train_influencer_intel first."
        )

    preds_df = pd.read_csv(preds_path)
    feat_cols = [
        "post_id",
        "topic_label",
        "prior_post_count",
        "creator_log_median_5",
        "creator_log_median_20",
        "creator_format_smoothed_lift",
        "creator_topic_smoothed_lift",
        "duration_seconds_log",
        "is_tutorial_or_review",
        "topic_views_momentum_28d",
    ]
    feats_df = pd.read_csv(feats_path, usecols=feat_cols)

    conn = sqlite3.connect(CATALOG_DB_PATH)
    try:
        titles_df = pd.read_sql_query(
            "SELECT post_id, title_clean, duration_seconds FROM posts WHERE split = 'test'",
            conn,
        )
    finally:
        conn.close()

    merged = (
        preds_df.merge(feats_df, on="post_id", how="inner", validate="one_to_one")
        .merge(titles_df, on="post_id", how="inner", validate="one_to_one")
        .sort_values(["published_at", "post_id"])
        .reset_index(drop=True)
    )
    return merged


def build_stratified_sample(test_df: pd.DataFrame, per_niche: int) -> pd.DataFrame:
    """Select a deterministic, niche-balanced slice of unseen test posts."""
    parts: list[pd.DataFrame] = []
    for _, grp in test_df.groupby("niche", sort=True):
        take = min(per_niche, len(grp))
        parts.append(grp.sample(n=take, random_state=RANDOM_SEED))
    sample_df = pd.concat(parts, ignore_index=True)
    return sample_df.sort_values(["niche", "post_id"]).reset_index(drop=True)


def build_llm_batch_prompt(batch_df: pd.DataFrame) -> str:
    """Format strictly pre-post signals for a batch of posts into a zero-shot prompt."""
    items: list[dict[str, Any]] = []
    for row in batch_df.itertuples(index=False):
        recent_5_med = int(round(np.expm1(float(row.creator_log_median_5))))
        recent_20_med = int(round(np.expm1(float(row.creator_log_median_20))))
        med_10_views = int(round(float(row.baseline_trailing_median_views)))
        mean_10_views = int(round(float(row.baseline_trailing_mean_views)))
        fmt_lift_pct = round(float(np.expm1(float(row.creator_format_smoothed_lift))) * 100.0, 1)
        topic_lift_pct = round(float(np.expm1(float(row.creator_topic_smoothed_lift))) * 100.0, 1)
        topic_mom_pct = round(float(np.expm1(float(row.topic_views_momentum_28d))) * 100.0, 1)

        items.append(
            {
                "post_id": str(row.post_id),
                "niche": str(row.niche),
                "topic": str(row.topic_label),
                "format": "YouTube Short" if int(row.is_short) == 1 else "Long-form Video",
                "duration_seconds": int(row.duration_seconds),
                "is_tutorial_or_review": bool(int(row.is_tutorial_or_review)),
                "title": str(row.title_clean)[:120],
                "prior_post_count": int(row.prior_post_count),
                "creator_last_5_median_views": recent_5_med,
                "creator_last_10_median_views": med_10_views,
                "creator_last_10_mean_views": mean_10_views,
                "creator_last_20_median_views": recent_20_med,
                "creator_format_lift_vs_usual_pct": fmt_lift_pct,
                "creator_topic_lift_vs_usual_pct": topic_lift_pct,
                "topic_28d_views_momentum_pct": topic_mom_pct,
            }
        )

    payload_json = json.dumps(items, ensure_ascii=False, indent=2)
    return (
        "You are an experienced social media analyst. For each upcoming YouTube post below, "
        "predict its expected total view count using ONLY the provided pre-publish history "
        "and post metadata. Return a single realistic numeric estimate (predicted_views > 0) "
        "for every post_id in the exact JSON schema.\n\n"
        f"Upcoming posts:\n{payload_json}"
    )


def query_llm_batch(
    client: genai.Client,
    model_name: str,
    batch_df: pd.DataFrame,
) -> dict[str, float]:
    """Call Gemini with structured JSON output and retry logic for one batch."""
    prompt = build_llm_batch_prompt(batch_df)
    last_err: Exception | None = None

    for attempt in range(1, LLM_MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=BatchPostPredictions,
                ),
            )
            raw_text = (response.text or "").strip()
            parsed = BatchPostPredictions.model_validate_json(raw_text)
            return {
                item.post_id: max(1.0, float(item.predicted_views))
                for item in parsed.predictions
            }
        except Exception as exc:
            last_err = exc
            wait_sec = LLM_RETRY_BACKOFF_SEC * attempt
            logger.warning(
                "LLM batch attempt %d/%d failed (%s); retrying in %.1fs...",
                attempt,
                LLM_MAX_RETRIES,
                exc,
                wait_sec,
            )
            time.sleep(wait_sec)

    raise RuntimeError(f"LLM baseline batch failed after {LLM_MAX_RETRIES} retries: {last_err}")


def run_or_load_llm_baseline(
    sample_df: pd.DataFrame,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load cached LLM baseline predictions or run batched Gemini inference."""
    cache_path = REPORTS_DIR / "llm_baseline_predictions.csv"
    if cache_path.exists() and not refresh:
        cached = pd.read_csv(cache_path)
        expected_ids = set(sample_df["post_id"].tolist())
        cached_ids = set(cached["post_id"].tolist())
        if expected_ids == cached_ids and not cached["llm_pred_views"].isna().any():
            logger.info("Loaded cached LLM zero-shot predictions from %s", cache_path)
            return cached

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError("GEMINI_API_KEY is missing or unset in .env")

    client = genai.Client(api_key=api_key)
    predictions_map: dict[str, float] = {}
    total_batches = int(np.ceil(len(sample_df) / LLM_BATCH_SIZE))

    logger.info(
        "Running zero-shot LLM baseline (%s) on %d stratified test posts (%d batches)...",
        model_name,
        len(sample_df),
        total_batches,
    )

    for batch_idx in range(total_batches):
        start = batch_idx * LLM_BATCH_SIZE
        end = min(start + LLM_BATCH_SIZE, len(sample_df))
        batch_df = sample_df.iloc[start:end]

        batch_preds = query_llm_batch(client, model_name, batch_df)
        predictions_map.update(batch_preds)
        logger.info(
            "  Completed batch %d/%d (%d/%d posts predicted)",
            batch_idx + 1,
            total_batches,
            len(predictions_map),
            len(sample_df),
        )
        time.sleep(0.5)

    out_df = sample_df[
        [
            "post_id",
            "creator_id",
            "niche",
            "published_at",
            "view_count",
            "baseline_trailing_median_views",
            "baseline_trailing_mean_views",
            "pred_views_med",
        ]
    ].copy()

    # Fallback to trailing median only if a single post_id was omitted by the LLM
    missing_count = 0
    llm_values: list[float] = []
    for row in out_df.itertuples(index=False):
        pid = str(row.post_id)
        if pid in predictions_map:
            llm_values.append(round(predictions_map[pid], 1))
        else:
            missing_count += 1
            llm_values.append(round(float(row.baseline_trailing_median_views), 1))

    if missing_count > 0:
        logger.warning("%d post(s) missing from LLM response; filled with median.", missing_count)

    out_df["llm_pred_views"] = llm_values
    out_df["llm_model"] = model_name
    out_df.to_csv(cache_path, index=False)
    logger.info("Saved cached LLM baseline predictions to %s", cache_path)
    return out_df


def run_baselines_comparison(refresh_llm: bool = False) -> dict[str, Any]:
    """Execute full and stratified baseline benchmarks and save JSON report."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    test_df = load_test_evaluation_frame()

    # 1. Full unseen test set comparison (all 2,724 future posts)
    actual_full = test_df["view_count"].to_numpy(dtype=float)
    full_metrics = {
        "n_posts": int(len(test_df)),
        "influencer_intel_lgbm": compute_metrics(
            actual_full, test_df["pred_views_med"].to_numpy(dtype=float)
        ),
        "baseline_recent_median": compute_metrics(
            actual_full, test_df["baseline_trailing_median_views"].to_numpy(dtype=float)
        ),
        "baseline_recent_mean": compute_metrics(
            actual_full, test_df["baseline_trailing_mean_views"].to_numpy(dtype=float)
        ),
    }

    # 2. Stratified 120-post apples-to-apples comparison including Gemini Zero-Shot
    sample_df = build_stratified_sample(test_df, LLM_SAMPLE_PER_NICHE)
    llm_df = run_or_load_llm_baseline(sample_df, refresh=refresh_llm)

    actual_slice = llm_df["view_count"].to_numpy(dtype=float)
    stratified_metrics = {
        "n_posts": int(len(llm_df)),
        "llm_model": str(llm_df["llm_model"].iloc[0]),
        "influencer_intel_lgbm": compute_metrics(
            actual_slice, llm_df["pred_views_med"].to_numpy(dtype=float)
        ),
        "baseline_recent_median": compute_metrics(
            actual_slice, llm_df["baseline_trailing_median_views"].to_numpy(dtype=float)
        ),
        "baseline_recent_mean": compute_metrics(
            actual_slice, llm_df["baseline_trailing_mean_views"].to_numpy(dtype=float)
        ),
        "baseline_llm_zero_shot": compute_metrics(
            actual_slice, llm_df["llm_pred_views"].to_numpy(dtype=float)
        ),
    }

    # Quantify pairwise win rate of Influencer Intel vs LLM Zero-Shot (smaller log error)
    lgbm_err = np.abs(
        np.log1p(actual_slice) - np.log1p(llm_df["pred_views_med"].to_numpy(dtype=float))
    )
    llm_err = np.abs(
        np.log1p(actual_slice) - np.log1p(llm_df["llm_pred_views"].to_numpy(dtype=float))
    )
    med_err = np.abs(
        np.log1p(actual_slice)
        - np.log1p(llm_df["baseline_trailing_median_views"].to_numpy(dtype=float))
    )
    stratified_metrics["lgbm_win_rate_vs_llm_pct"] = round(
        float(np.mean(lgbm_err < llm_err) * 100.0), 1
    )
    stratified_metrics["lgbm_win_rate_vs_recent_median_pct"] = round(
        float(np.mean(lgbm_err < med_err) * 100.0), 1
    )

    payload = {
        "as_of_cutoff_t0": CUTOFF_DATE_T0,
        "full_test_set": full_metrics,
        "stratified_llm_slice": stratified_metrics,
    }
    report_path = REPORTS_DIR / "baselines_comparison.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return payload


def main() -> None:
    """CLI entry point for Check #2 baseline comparison."""
    parser = argparse.ArgumentParser(description="Run Check #2 baseline benchmarks.")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-query Gemini zero-shot baseline instead of using cached CSV.",
    )
    args = parser.parse_args()

    results = run_baselines_comparison(refresh_llm=args.refresh)
    full = results["full_test_set"]
    sl = results["stratified_llm_slice"]

    print(
        f"\n=== CHECK #2A: FULL UNSEEN TEST SET "
        f"({full['n_posts']} POSTS >= {CUTOFF_DATE_T0}) ==="
    )
    for label, key in (
        ("Influencer Intel (LGBM)", "influencer_intel_lgbm"),
        ("Baseline: Recent Median", "baseline_recent_median"),
        ("Baseline: Recent Mean  ", "baseline_recent_mean"),
    ):
        m = full[key]
        print(
            f"  {label} | Log-MAE: {m['log_mae']:.4f} | Log-RMSE: {m['log_rmse']:.4f} | "
            f"MdAPE: {m['mdape_pct']:6.2f}% | Spearman: {m['spearman_r']:.4f}"
        )

    print(
        f"\n=== CHECK #2B: STRATIFIED SLICE ({sl['n_posts']} POSTS, "
        f"LLM = {sl['llm_model']}) ==="
    )
    for label, key in (
        ("Influencer Intel (LGBM)", "influencer_intel_lgbm"),
        ("Baseline: Recent Median", "baseline_recent_median"),
        ("Baseline: Recent Mean  ", "baseline_recent_mean"),
        ("Baseline: LLM Zero-Shot", "baseline_llm_zero_shot"),
    ):
        m = sl[key]
        print(
            f"  {label} | Log-MAE: {m['log_mae']:.4f} | Log-RMSE: {m['log_rmse']:.4f} | "
            f"MdAPE: {m['mdape_pct']:6.2f}% | Spearman: {m['spearman_r']:.4f}"
        )

    print(
        f"\n  Pairwise Log-Error Win Rate -> LGBM vs LLM: "
        f"{sl['lgbm_win_rate_vs_llm_pct']:.1f}% | "
        f"LGBM vs Recent Median: {sl['lgbm_win_rate_vs_recent_median_pct']:.1f}%"
    )


if __name__ == "__main__":
    main()
