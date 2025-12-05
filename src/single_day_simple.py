"""
Single-day forecasting stage with classical models (classification + regression).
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
    horizon_target,
    load_features,
    PREDICTIONS_DIR,
    pretty_print,
    save_stage_results,
    scale_datasets,
    split_by_date,
)

DEFAULT_TRAIN_END = "2015-12-31"
DEFAULT_VAL_END = "2016-12-31"


def run_single_day_simple(
    features_path: Path = DEFAULT_FEATURE_PATH,
    train_end: str = DEFAULT_TRAIN_END,
    val_end: str = DEFAULT_VAL_END,
    test_end: str | None = None,
    feature_cols: list[str] | None = None,
) -> None:
    df = load_features(features_path)
    feature_cols = feature_cols or get_selected_feature_columns()
    target_cls = horizon_target(1, task="classification")
    target_reg = horizon_target(1, task="regression")

    train_df, val_df, test_df = split_by_date(df, train_end, val_end, test_end)
    train_scaled, val_scaled, test_scaled, _ = scale_datasets(train_df, val_df, test_df, feature_cols)

    classification_records: list[dict] = []
    regression_records: list[dict] = []
    regression_pred_frames: list[pd.DataFrame] = []

    print("\n### Classification: Single-day simple models ###")
    classification_factories = [
        ("PrevDayDirection", None),
        ("LogisticRegression", lambda: get_classification_model("logistic")),
        ("LinearSVM", lambda: get_classification_model("svm")),
    ]
    for name, factory in classification_factories:
        if factory is None:
            metrics = evaluate_prevday_baseline(val_df, test_df, target_cls)
        else:
            model = factory()
            metrics = evaluate_classification_model(
                model,
                train_scaled,
                val_scaled,
                test_scaled,
                feature_cols,
                target_cls,
            )
        for split, values in metrics.items():
            pretty_print(f"{name} - {split.title()}", values)
        classification_records.append({"model": name, "metrics": metrics})

    print("\n### Regression: Single-day simple models ###")
    regression_factories = [
        ("LinearRegression", lambda: get_regression_model("linear")),
        ("Ridge", lambda: get_regression_model("ridge")),
        ("Lasso", lambda: get_regression_model("lasso")),
        ("ElasticNet", lambda: get_regression_model("elasticnet")),
        ("GradientBoosting", lambda: get_regression_model("gradientboosting")),
        ("HistoricalMean", lambda: get_regression_model("historicalmean")),
    ]
    for name, factory in regression_factories:
        model = factory()
        metrics, pred_frames = evaluate_regression_model(
            model,
            train_scaled,
            val_scaled,
            test_scaled,
            feature_cols,
            target_reg,
            return_predictions=True,
            model_name=name,
            stage="single_day_simple",
            horizon=1,
            train_end=train_end,
            val_end=val_end,
            test_end=test_end,
            include_train_metrics=True,
        )
        for split, values in metrics.items():
            pretty_print(f"{name} - {split.title()}", values)
        regression_records.append({"model": name, "metrics": metrics})
        regression_pred_frames.extend(pred_frames)

    result_payload = {
        "stage": "single_day_simple",
        "target_horizon": 1,
        "features_path": as_relative_path(features_path),
        "train_end": train_end,
        "val_end": val_end,
        "test_end": test_end,
        "classification": classification_records,
        "regression": regression_records,
    }
    save_stage_results("single_day_simple", result_payload)
    if regression_pred_frames:
        preds_out = pd.concat(regression_pred_frames, ignore_index=True)
        out_path = PREDICTIONS_DIR / "single_day_simple_regression.csv"
        preds_out.to_csv(out_path, index=False)
        print(f"Saved regression predictions to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-day classical baselines (classification + regression).")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURE_PATH)
    parser.add_argument("--train-end", type=str, default=DEFAULT_TRAIN_END)
    parser.add_argument("--val-end", type=str, default=DEFAULT_VAL_END)
    parser.add_argument("--test-end", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_single_day_simple(
        features_path=args.features,
        train_end=args.train_end,
        val_end=args.val_end,
        test_end=args.test_end,
    )
