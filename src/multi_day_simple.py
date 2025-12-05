"""
Multi-day forecasting stage with classical models (classification + regression).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .utils import (
    DEFAULT_FEATURE_PATH,
    as_relative_path,
    evaluate_classification_model,
    evaluate_prevday_baseline,
    evaluate_regression_model,
    get_classification_model,
    get_selected_feature_columns,
    get_regression_model,
    PREDICTIONS_DIR,
    horizon_target,
    load_features,
    pretty_print,
    save_stage_results,
    scale_datasets,
    split_by_date,
)

DEFAULT_TRAIN_END = "2015-12-31"
DEFAULT_VAL_END = "2016-12-31"


def run_multi_day_simple(
    horizon: int = 10,
    features_path: Path = DEFAULT_FEATURE_PATH,
    train_end: str = DEFAULT_TRAIN_END,
    val_end: str = DEFAULT_VAL_END,
    test_end: str | None = None,
    feature_cols: list[str] | None = None,
) -> None:
    """
    Evaluate lightweight baselines for multi-day horizons.

    The routine:
        1. Loads engineered features and slices them into train/val/test windows.
        2. Standardises the feature columns so linear models stay well-conditioned.
        3. Trains logistic/SVM classifiers for directional prediction, logging metrics.
        4. Trains ridge/lasso/elastic net/GBRT regressors (plus a historical-mean proxy)
           for numeric returns, optionally using z-scored targets.
        5. Persists a JSON summary via `save_stage_results` for downstream comparison.
    """
    if horizon < 1:
        raise ValueError("Horizon must be >= 1")

    df = load_features(features_path)
    feature_cols = feature_cols or get_selected_feature_columns()
    target_cls = horizon_target(horizon, task="classification")
    target_reg = horizon_target(horizon, task="regression")
    target_z = horizon_target(horizon, task="regression", use_z=True)

    train_df, val_df, test_df = split_by_date(df, train_end, val_end, test_end)
    train_s, val_s, test_s, _ = scale_datasets(train_df, val_df, test_df, feature_cols)

    classification_records: list[dict] = []
    regression_records: list[dict] = []
    regression_pred_frames: list[pd.DataFrame] = []

    print(f"\n### Classification: Multi-day simple models (horizon={horizon}) ###")
    baseline_metrics = evaluate_prevday_baseline(val_df, test_df, target_cls)
    for split, values in baseline_metrics.items():
        pretty_print(f"PrevDayDirection - {split.title()}", values)
    classification_records.append({"model": "PrevDayDirection", "metrics": baseline_metrics})

    classification_factories = [
        ("LogisticRegression", lambda: get_classification_model("logistic")),
        ("LinearSVM", lambda: get_classification_model("svm")),
        ("LinearSVMBalanced", lambda: get_classification_model("svm_balanced")),
    ]
    for name, factory in classification_factories:
        model = factory()
        metrics = evaluate_classification_model(
            model,
            train_s,
            val_s,
            test_s,
            feature_cols,
            target_cls,
        )
        for split, values in metrics.items():
            pretty_print(f"{name} - {split.title()}", values)
        classification_records.append({"model": name, "metrics": metrics})

    print(f"\n### Regression: Multi-day simple models (horizon={horizon}) ###")
    regression_factories = [
        ("Ridge", lambda: get_regression_model("ridge")),
        ("Ridge_z", lambda: get_regression_model("ridge")),
        ("Lasso", lambda: get_regression_model("lasso")),
        ("ElasticNet", lambda: get_regression_model("elasticnet")),
        ("GradientBoosting", lambda: get_regression_model("gradientboosting")),
        ("HistoricalMean", lambda: get_regression_model("historicalmean")),
    ]
    for name, factory in regression_factories:
        model = factory()
        use_z = name.endswith("_z") and target_z in train_s.columns
        tgt_col = target_z if use_z else target_reg
        metrics, pred_frames = evaluate_regression_model(
            model,
            train_s,
            val_s,
            test_s,
            feature_cols,
            tgt_col,
            return_predictions=True,
            model_name=name,
            stage="multi_day_simple",
            horizon=horizon,
            train_end=train_end,
            val_end=val_end,
            test_end=test_end,
            include_train_metrics=True,
        )
        for split, values in metrics.items():
            pretty_print(f"{name} - {split.title()}", values)
        regression_records.append({"model": name, "metrics": metrics, "target": tgt_col})
        regression_pred_frames.extend(pred_frames)

    result_payload = {
        "stage": "multi_day_simple",
        "target_horizon": horizon,
        "features_path": as_relative_path(features_path),
        "train_end": train_end,
        "val_end": val_end,
        "test_end": test_end,
        "classification": classification_records,
        "regression": regression_records,
    }
    save_stage_results("multi_day_simple", result_payload, suffix=f"_h{horizon}")
    if regression_pred_frames:
        preds_out = pd.concat(regression_pred_frames, ignore_index=True)
        out_path = PREDICTIONS_DIR / f"multi_day_simple_regression_h{horizon}.csv"
        preds_out.to_csv(out_path, index=False)
        print(f"Saved regression predictions to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-day classical baselines (classification + regression).")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURE_PATH)
    parser.add_argument("--train-end", type=str, default=DEFAULT_TRAIN_END)
    parser.add_argument("--val-end", type=str, default=DEFAULT_VAL_END)
    parser.add_argument("--test-end", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_multi_day_simple(
        horizon=args.horizon,
        features_path=args.features,
        train_end=args.train_end,
        val_end=args.val_end,
        test_end=args.test_end,
    )
