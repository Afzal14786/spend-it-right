"""
Module Purpose:
    Trains the Influencer Intel agent: three regularized LightGBM Quantile
    models (alpha = 0.10, 0.50, 0.90) predicting next-post log-lift over each
    creator's trailing baseline, calibrated with Split Conformalized Quantile
    Regression (CQR) to achieve reliable 80% prediction intervals.

Layer:
    ML Pipeline — Agent 2 Training: Influencer Intel (Phase 2.3)

Inputs & Outputs:
    Inputs:
        - artifacts/models/features_dataset.csv.gz (from Phase 2.2)
        - artifacts/models/feature_pipeline_artifacts.joblib (from Phase 2.2)
        - ml/config.py (QUANTILE_ALPHAS, TARGET_COVERAGE_LEVEL, RANDOM_SEED)
    Outputs:
        - artifacts/models/influencer_intel_bundle.joblib
        - artifacts/models/influencer_intel_test_predictions.csv
        - artifacts/models/influencer_intel_summary.json

Key Design Decisions / Guardrails:
    1. Untouched Calibration Split: Early stopping uses a chronological 15% tail
       inside split == 'train' so split == 'calibration' remains strictly unseen
       for unbiased Split Conformal Calibration (CQR).
    2. Monotonic Quantiles: Enforces q_low <= q_med <= q_high before calibration
       and exponentiation back to view counts.
    3. Zero Post-Hoc Leakage: Trained purely on strictly causal pre-post features
       (no subscriber_count_at_fetch, no future timestamps).
"""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ml.config import (
    CUTOFF_DATE_T0,
    MODELS_DIR,
    QUANTILE_ALPHAS,
    RANDOM_SEED,
    TARGET_COVERAGE_LEVEL,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Training hyperparameters tuned to resist overfitting on noisy lift targets
INTERNAL_VAL_FRACTION: float = 0.15
MAX_BOOSTING_ROUNDS: int = 800
EARLY_STOPPING_ROUNDS: int = 40

BASE_LGBM_PARAMS: dict[str, Any] = {
    "boosting_type": "gbdt",
    "learning_rate": 0.03,
    "num_leaves": 15,
    "max_depth": 5,
    "min_child_samples": 45,
    "subsample": 0.80,
    "subsample_freq": 1,
    "colsample_bytree": 0.75,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "verbose": -1,
}


def load_features_and_metadata() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the leak-free feature dataset and feature metadata artifacts."""
    dataset_path = MODELS_DIR / "features_dataset.csv.gz"
    meta_path = MODELS_DIR / "feature_pipeline_artifacts.joblib"
    if not dataset_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            "Feature artifacts missing. Run `python3 -m ml.features.build_features` first."
        )
    df = pd.read_csv(dataset_path)
    df["published_dt"] = pd.to_datetime(df["published_at"], utc=True)
    meta: dict[str, Any] = joblib.load(meta_path)
    return df, meta


def train_quantile_model(
    alpha: float,
    x_fit: pd.DataFrame,
    y_fit: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    categorical_cols: list[str],
) -> lgb.LGBMRegressor:
    """Train a single LightGBM quantile regressor with chronological early stopping."""
    params = {
        **BASE_LGBM_PARAMS,
        "objective": "quantile",
        "alpha": alpha,
        "n_estimators": MAX_BOOSTING_ROUNDS,
    }
    model = lgb.LGBMRegressor(**params)
    model.fit(
        x_fit,
        y_fit,
        eval_set=[(x_val, y_val)],
        categorical_feature=categorical_cols,
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    return model


def predict_ordered_quantiles(
    models: dict[float, lgb.LGBMRegressor],
    x_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict (q10, q50, q90) log-lift quantiles and enforce monotonic ordering."""
    q_low = np.asarray(models[0.10].predict(x_df), dtype=float)
    q_med = np.asarray(models[0.50].predict(x_df), dtype=float)
    q_high = np.asarray(models[0.90].predict(x_df), dtype=float)

    ordered = np.sort(np.vstack([q_low, q_med, q_high]), axis=0)
    return ordered[0], ordered[1], ordered[2]


def calibrate_cqr_offset(
    y_cal: np.ndarray,
    q_low_cal: np.ndarray,
    q_high_cal: np.ndarray,
    coverage_level: float = TARGET_COVERAGE_LEVEL,
) -> float:
    """Compute finite-sample Split Conformalized Quantile Regression offset.

    Nonconformity score: E_i = max(q_low_i - y_i, y_i - q_high_i).
    Adjusting intervals to [q_low - q_hat, q_high + q_hat] guarantees
    approximately `coverage_level` empirical coverage on exchangeable future data.
    """
    scores = np.maximum(q_low_cal - y_cal, y_cal - q_high_cal)
    n_cal = len(scores)
    quantile_level = min(1.0, np.ceil((n_cal + 1) * coverage_level) / n_cal)
    q_hat = float(np.quantile(scores, quantile_level, method="higher"))
    return q_hat


def convert_log_lift_to_views(
    baseline_median_views: np.ndarray,
    q_low: np.ndarray,
    q_med: np.ndarray,
    q_high: np.ndarray,
    cqr_offset: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert calibrated log-lift quantiles back into positive predicted views."""
    base_log = np.log1p(np.maximum(1.0, baseline_median_views))
    low_log = np.clip(base_log + q_low - cqr_offset, 0.0, 18.0)
    med_log = np.clip(base_log + q_med, 0.0, 18.0)
    high_log = np.clip(base_log + q_high + cqr_offset, 0.0, 18.0)

    pred_low = np.maximum(1.0, np.expm1(low_log))
    pred_med = np.maximum(1.0, np.expm1(med_log))
    pred_high = np.maximum(pred_med, np.expm1(high_log))
    pred_low = np.minimum(pred_low, pred_med)
    return pred_low, pred_med, pred_high


def compute_regression_metrics(
    actual_views: np.ndarray,
    pred_views: np.ndarray,
) -> dict[str, float]:
    """Compute standard log-space and relative accuracy metrics on view counts."""
    actual_log = np.log1p(actual_views)
    pred_log = np.log1p(np.maximum(1.0, pred_views))
    log_mae = float(np.mean(np.abs(actual_log - pred_log)))
    log_rmse = float(np.sqrt(np.mean((actual_log - pred_log) ** 2)))

    ape = np.abs(actual_views - pred_views) / np.maximum(actual_views, 1.0)
    mdape = float(np.median(ape) * 100.0)
    spearman_corr = float(spearmanr(actual_views, pred_views).statistic)

    return {
        "log_mae": round(log_mae, 4),
        "log_rmse": round(log_rmse, 4),
        "mdape_pct": round(mdape, 2),
        "spearman_r": round(spearman_corr, 4),
    }


def compute_pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    """Compute mean quantile (pinball) loss in log-lift space."""
    diff = y_true - y_pred
    loss = np.maximum(alpha * diff, (alpha - 1.0) * diff)
    return float(np.mean(loss))


def build_creator_t0_snapshots(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> dict[str, dict[str, Any]]:
    """Capture each creator's latest pre-T0 feature state for fast runtime scoring.

    Uses strictly posts with split in ('train', 'calibration') (published_at < T0).
    """
    pre_t0 = df[df["split"].isin(["train", "calibration"])].sort_values(
        ["creator_id", "published_dt", "post_id"]
    )
    snapshots: dict[str, dict[str, Any]] = {}

    for creator_id, grp in pre_t0.groupby("creator_id", sort=True):
        last_row = grp.iloc[-1]
        views_arr = grp["view_count"].to_numpy(dtype=float)
        log_views = np.log1p(views_arr)
        w10_views = views_arr[-10:]
        w10_log = log_views[-10:]
        w5_log = log_views[-5:]
        w20_log = log_views[-20:]

        # Pre-T0 format breakdown for Shorts vs Long-Form scenario scoring
        short_mask = grp["is_short"].to_numpy(dtype=int) == 1
        long_mask = ~short_mask
        med_10_log = float(np.median(w10_log))

        def _smoothed_lift(
            mask: np.ndarray,
            series: np.ndarray = log_views,
            baseline_log: float = med_10_log,
        ) -> tuple[int, float]:
            cnt = int(np.sum(mask))
            if cnt == 0:
                return 0, 0.0
            raw = float(np.median(series[mask]) - baseline_log)
            return cnt, raw * (cnt / (cnt + 3.0))

        short_cnt, short_lift = _smoothed_lift(short_mask)
        long_cnt, long_lift = _smoothed_lift(long_mask)

        # Pre-T0 topic breakdown so Influencer Intel knows exact sample counts
        topic_stats: dict[str, dict[str, float]] = {}
        for tid, tgrp in grp.groupby("topic_id"):
            t_cnt = int(len(tgrp))
            t_log = np.log1p(tgrp["view_count"].to_numpy(dtype=float))
            t_raw = float(np.median(t_log) - med_10_log)
            t_smoothed = t_raw * (t_cnt / (t_cnt + 3.0))
            topic_stats[str(tid)] = {
                "count": float(t_cnt),
                "smoothed_lift": round(t_smoothed, 4),
            }

        # Pre-T0 tutorial/review style breakdown
        tut_mask = grp["is_tutorial_or_review"].to_numpy(dtype=int) == 1
        tut_cnt, tut_lift = _smoothed_lift(tut_mask)
        gen_cnt, gen_lift = _smoothed_lift(~tut_mask)

        base_features = {col: float(last_row[col]) for col in feature_cols}
        # Refresh rolling summary values to include the creator's final pre-T0 post
        base_features["prior_post_count"] = float(len(grp))
        base_features["creator_log_median_5"] = float(np.median(w5_log))
        base_features["creator_log_median_10"] = med_10_log
        base_features["creator_log_median_20"] = float(np.median(w20_log))
        base_features["creator_log_mean_10"] = float(np.mean(w10_log))
        base_features["creator_momentum_5_vs_20"] = float(
            np.median(w5_log) - np.median(w20_log)
        )
        base_features["creator_log_std_10"] = float(np.std(w10_log))
        q75, q25 = np.percentile(w10_log, [75, 25])
        base_features["creator_log_iqr_10"] = float(q75 - q25)

        snapshots[str(creator_id)] = {
            "niche": str(last_row["niche"]),
            "primary_topic_id": str(grp["topic_id"].mode().iloc[0]),
            "baseline_trailing_median_views": round(float(np.median(w10_views)), 2),
            "baseline_trailing_mean_views": round(float(np.mean(w10_views)), 2),
            "pre_t0_post_count": int(len(grp)),
            "short_count": short_cnt,
            "short_smoothed_lift": round(short_lift, 4),
            "long_count": long_cnt,
            "long_smoothed_lift": round(long_lift, 4),
            "tutorial_count": tut_cnt,
            "tutorial_smoothed_lift": round(tut_lift, 4),
            "general_count": gen_cnt,
            "general_smoothed_lift": round(gen_lift, 4),
            "topic_stats": topic_stats,
            "base_features": base_features,
        }

    return snapshots


def main() -> None:
    """Train LightGBM quantile models, calibrate via CQR, evaluate, and save."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df, meta = load_features_and_metadata()
    feature_cols: list[str] = meta["feature_columns"]
    cat_cols: list[str] = meta["categorical_columns"]

    train_df = df[df["split"] == "train"].sort_values("published_dt").reset_index(drop=True)
    cal_df = df[df["split"] == "calibration"].sort_values("published_dt").reset_index(drop=True)
    test_df = df[df["split"] == "test"].sort_values("published_dt").reset_index(drop=True)

    # Chronological split inside train for early stopping (calibration stays 100% unseen)
    split_idx = int(len(train_df) * (1.0 - INTERNAL_VAL_FRACTION))
    fit_df = train_df.iloc[:split_idx]
    val_df = train_df.iloc[split_idx:]

    logger.info(
        "Splits -> fit: %d | internal_val: %d | calibration (untouched): %d | test: %d",
        len(fit_df),
        len(val_df),
        len(cal_df),
        len(test_df),
    )

    models: dict[float, lgb.LGBMRegressor] = {}
    best_iters: dict[str, int] = {}
    for alpha in QUANTILE_ALPHAS:
        model = train_quantile_model(
            alpha=alpha,
            x_fit=fit_df[feature_cols],
            y_fit=fit_df["target_log_lift"].to_numpy(dtype=float),
            x_val=val_df[feature_cols],
            y_val=val_df["target_log_lift"].to_numpy(dtype=float),
            categorical_cols=cat_cols,
        )
        models[alpha] = model
        iter_key = f"q{int(alpha * 100)}"
        best_iters[iter_key] = int(model.best_iteration_ or MAX_BOOSTING_ROUNDS)
        logger.info("Trained alpha=%.2f model (best_iteration=%d)", alpha, best_iters[iter_key])

    # Calibrate 80% prediction interval strictly on untouched calibration split
    q10_cal, q50_cal, q90_cal = predict_ordered_quantiles(models, cal_df[feature_cols])
    y_cal = cal_df["target_log_lift"].to_numpy(dtype=float)
    raw_cal_cov = float(np.mean((y_cal >= q10_cal) & (y_cal <= q90_cal)))
    cqr_offset = calibrate_cqr_offset(y_cal, q10_cal, q90_cal, TARGET_COVERAGE_LEVEL)
    cal_cqr_cov = float(
        np.mean((y_cal >= (q10_cal - cqr_offset)) & (y_cal <= (q90_cal + cqr_offset)))
    )

    # Evaluate strictly out-of-time on unseen future test posts (>= T0)
    q10_te, q50_te, q90_te = predict_ordered_quantiles(models, test_df[feature_cols])
    y_te = test_df["target_log_lift"].to_numpy(dtype=float)
    actual_views_te = test_df["view_count"].to_numpy(dtype=float)
    base_med_te = test_df["baseline_trailing_median_views"].to_numpy(dtype=float)
    base_mean_te = test_df["baseline_trailing_mean_views"].to_numpy(dtype=float)

    raw_low_te, pred_med_te, raw_high_te = convert_log_lift_to_views(
        base_med_te, q10_te, q50_te, q90_te, cqr_offset=0.0
    )
    cal_low_te, _, cal_high_te = convert_log_lift_to_views(
        base_med_te, q10_te, q50_te, q90_te, cqr_offset=cqr_offset
    )

    raw_in_interval = (actual_views_te >= raw_low_te) & (actual_views_te <= raw_high_te)
    cal_in_interval = (actual_views_te >= cal_low_te) & (actual_views_te <= cal_high_te)

    model_metrics = compute_regression_metrics(actual_views_te, pred_med_te)
    median_base_metrics = compute_regression_metrics(actual_views_te, base_med_te)
    mean_base_metrics = compute_regression_metrics(actual_views_te, base_mean_te)

    pinball_summary = {
        "q10_raw": round(compute_pinball_loss(y_te, q10_te, 0.10), 4),
        "q50": round(compute_pinball_loss(y_te, q50_te, 0.50), 4),
        "q90_raw": round(compute_pinball_loss(y_te, q90_te, 0.90), 4),
        "q10_cqr": round(compute_pinball_loss(y_te, q10_te - cqr_offset, 0.10), 4),
        "q90_cqr": round(compute_pinball_loss(y_te, q90_te + cqr_offset, 0.90), 4),
    }

    # Feature importance ranking from median (q50) model
    importances = models[0.50].feature_importances_
    top_features = sorted(
        [
            {"feature": col, "split_importance": int(imp)}
            for col, imp in zip(feature_cols, importances, strict=False)
        ],
        key=lambda x: x["split_importance"],
        reverse=True,
    )[:15]

    # Build runtime T0 snapshots for every creator
    creator_snapshots = build_creator_t0_snapshots(df, feature_cols)

    # Save test predictions CSV for Phase 3 validation suite
    preds_df = test_df[
        [
            "post_id",
            "creator_id",
            "niche",
            "topic_id",
            "published_at",
            "is_short",
            "view_count",
            "baseline_trailing_median_views",
            "baseline_trailing_mean_views",
            "target_log_lift",
        ]
    ].copy()
    preds_df["pred_log_lift_q10_cqr"] = q10_te - cqr_offset
    preds_df["pred_log_lift_q50"] = q50_te
    preds_df["pred_log_lift_q90_cqr"] = q90_te + cqr_offset
    preds_df["pred_views_low_raw"] = np.round(raw_low_te, 1)
    preds_df["pred_views_high_raw"] = np.round(raw_high_te, 1)
    preds_df["pred_views_low"] = np.round(cal_low_te, 1)
    preds_df["pred_views_med"] = np.round(pred_med_te, 1)
    preds_df["pred_views_high"] = np.round(cal_high_te, 1)
    preds_df["raw_in_80_interval"] = raw_in_interval.astype(int)
    preds_df["calibrated_in_80_interval"] = cal_in_interval.astype(int)

    preds_path = MODELS_DIR / "influencer_intel_test_predictions.csv"
    preds_df.to_csv(preds_path, index=False)

    # Save summary JSON
    summary_payload = {
        "as_of_cutoff_t0": CUTOFF_DATE_T0,
        "target_coverage_level": TARGET_COVERAGE_LEVEL,
        "cqr_offset_log_space": round(cqr_offset, 4),
        "best_iterations": best_iters,
        "calibration_split_coverage": {
            "raw_80_coverage_pct": round(raw_cal_cov * 100.0, 2),
            "calibrated_80_coverage_pct": round(cal_cqr_cov * 100.0, 2),
        },
        "test_split_metrics": {
            "influencer_intel_lgbm": model_metrics,
            "baseline_recent_median": median_base_metrics,
            "baseline_recent_mean": mean_base_metrics,
            "raw_80_coverage_pct": round(float(np.mean(raw_in_interval)) * 100.0, 2),
            "calibrated_80_coverage_pct": round(float(np.mean(cal_in_interval)) * 100.0, 2),
            "median_interval_width_ratio": round(
                float(np.median(cal_high_te / np.maximum(cal_low_te, 1.0))), 2
            ),
            "pinball_loss": pinball_summary,
        },
        "top_15_features": top_features,
    }
    summary_path = MODELS_DIR / "influencer_intel_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2)

    # Save serialized model bundle for backend runtime
    bundle_path = MODELS_DIR / "influencer_intel_bundle.joblib"
    joblib.dump(
        {
            "as_of_cutoff_t0": CUTOFF_DATE_T0,
            "models": models,
            "cqr_offset": cqr_offset,
            "feature_columns": feature_cols,
            "categorical_columns": cat_cols,
            "niche_to_code": meta["niche_to_code"],
            "topic_to_code": meta["topic_to_code"],
            "top_features": top_features,
            "creator_t0_snapshots": creator_snapshots,
        },
        bundle_path,
    )

    print("\n=== INFLUENCER INTEL OUT-OF-TIME TEST RESULTS (POSTS >= 2026-11-24) ===")
    print(
        f"  Influencer Intel (LGBM) | Log-MAE: {model_metrics['log_mae']:.4f} | "
        f"MdAPE: {model_metrics['mdape_pct']:5.2f}% | Spearman: {model_metrics['spearman_r']:.4f}"
    )
    print(
        f"  Baseline: Recent Median | Log-MAE: {median_base_metrics['log_mae']:.4f} | "
        f"MdAPE: {median_base_metrics['mdape_pct']:5.2f}% | "
        f"Spearman: {median_base_metrics['spearman_r']:.4f}"
    )
    print(
        f"  Baseline: Recent Mean   | Log-MAE: {mean_base_metrics['log_mae']:.4f} | "
        f"MdAPE: {mean_base_metrics['mdape_pct']:5.2f}% | "
        f"Spearman: {mean_base_metrics['spearman_r']:.4f}"
    )
    print("\n=== 80% PREDICTION INTERVAL CALIBRATION (SPLIT CQR) ===")
    raw_cov = summary_payload["test_split_metrics"]["raw_80_coverage_pct"]
    cal_cov = summary_payload["test_split_metrics"]["calibrated_80_coverage_pct"]
    print(
        f"  CQR Offset (log space): {cqr_offset:+.4f}\n"
        f"  Raw Test Coverage     : {raw_cov:.2f}%\n"
        f"  CQR Test Coverage     : {cal_cov:.2f}% (Target: 80.00%)"
    )
    print("\n=== TOP 8 DRIVING FEATURES (Q50 MODEL) ===")
    for item in top_features[:8]:
        print(f"  {item['feature']:<35} : {item['split_importance']} splits")


if __name__ == "__main__":
    main()
