"""
Single-day classical baselines evaluated with walk-forward schemes (expanding or fixed window).

Sample usage:
    # Expanding window (default)
    python -m src.single_day_simple_walkforward

    # Fixed 1-year window (approx. 252 trading days)
    python -m src.single_day_simple_walkforward --window-type fixed --window-size 252
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .utils import (
    DEFAULT_FEATURE_PATH,
    PREDICTIONS_DIR,
    as_relative_path,
    classification_metrics,
    evaluate_prevday_baseline,
    get_classification_model,
    get_default_feature_columns,
    get_regression_model,
    horizon_target,
    load_features,
    pretty_print,
    regression_metrics,
    save_stage_results,
    split_by_date,
)

DEFAULT_TRAIN_END = "2015-12-31"
DEFAULT_VAL_END = "2016-12-31"

ClassifierFactory = Callable[[], object]
RegressorFactory = Callable[[], object]


def _prepare_training_data(history: pd.DataFrame, feature_cols: list[str], target_col: str) -> tuple[np.ndarray, np.ndarray, MinMaxScaler]:
    """Return scaled features/targets for the current training history."""
    history_clean = history.dropna(subset=[target_col])
    if history_clean.empty:
        raise ValueError("Walk-forward history has no labelled rows; cannot fit model.")
    scaler = MinMaxScaler()
    feature_frame = history_clean.loc[:, feature_cols].astype(float)
    scaler.fit(feature_frame)
    X_train = scaler.transform(feature_frame)
    y_train = history_clean[target_col].values.astype(float)
    return X_train, y_train, scaler


def _walkforward_classification(
    factory: ClassifierFactory,
    history: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    *,
    window_type: str,
    window_size: int | None,
) -> tuple[dict, pd.DataFrame]:
    """Train a classifier on a walk-forward window and score each evaluation row."""
    if eval_df.empty:
        return {}, history

    y_true: list[float] = []
    y_pred: list[int] = []
    y_proba: list[float] = []

    for _, row in eval_df.iterrows():
        if pd.isna(row[target_col]):
            continue
        X_train, y_train, scaler = _prepare_training_data(history, feature_cols, target_col)
        model = factory()
        model.fit(X_train, y_train)
        row_features = pd.DataFrame([row[feature_cols].astype(float).values], columns=feature_cols)
        x_eval = scaler.transform(row_features)
        if not hasattr(model, "predict_proba"):
            raise AttributeError(f"Walk-forward classification requires probability estimates (model={model}).")
        proba = model.predict_proba(x_eval)[:, 1]
        pred = (proba > 0.5).astype(int)
        y_true.append(float(row[target_col]))
        y_pred.append(int(pred[0]))
        y_proba.append(float(proba[0]))
        history = pd.concat([history, row.to_frame().T])
        if window_type == "fixed" and window_size:
            history = history.tail(window_size)

    if not y_true:
        return {}, history
    metrics = classification_metrics(np.array(y_true), np.array(y_pred), np.array(y_proba))
    return metrics, history


def _walkforward_regression(
    factory: RegressorFactory,
    history: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    *,
    window_type: str,
    window_size: int | None,
    model_name: str,
    monthly_retrain_for_gb: bool = True,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Train a regressor on a walk-forward window and score each evaluation row."""
    if eval_df.empty:
        return {}, history, pd.DataFrame()

    y_true: list[float] = []
    y_pred: list[float] = []
    dates: list[pd.Timestamp] = []
    splits: list[str] = []

    split_label = eval_df.attrs.get("split_label", "unknown")
    cached_model = None
    cached_scaler = None
    current_month = None

    for _, row in eval_df.iterrows():
        if pd.isna(row[target_col]):
            continue
        needs_retrain = True
        if monthly_retrain_for_gb and "gradientboosting" in model_name.lower():
            month = row.name.month
            if current_month is None or month != current_month:
                current_month = month
                needs_retrain = True
            else:
                needs_retrain = cached_model is None
        if needs_retrain:
            X_train, y_train, scaler = _prepare_training_data(history, feature_cols, target_col)
            model = factory()
            model.fit(X_train, y_train)
            cached_model = model
            cached_scaler = scaler
        model = cached_model if cached_model is not None else factory()
        scaler = cached_scaler
        row_features = pd.DataFrame([row[feature_cols].astype(float).values], columns=feature_cols)
        x_eval = scaler.transform(row_features)
        pred = model.predict(x_eval)
        y_true.append(float(row[target_col]))
        y_pred.append(float(pred[0]))
        dates.append(row.name)
        splits.append(split_label)
        history = pd.concat([history, row.to_frame().T])
        if window_type == "fixed" and window_size:
            history = history.tail(window_size)

    if not y_true:
        return {}, history, pd.DataFrame()
    metrics = regression_metrics(np.array(y_true), np.array(y_pred))
    preds_df = pd.DataFrame(
        {"Date": dates, "target": y_true, "prediction": y_pred, "split": splits}
    )
    return metrics, history, preds_df


def run_single_day_simple_walkforward(
    features_path: Path = DEFAULT_FEATURE_PATH,
    train_end: str = DEFAULT_TRAIN_END,
    val_end: str = DEFAULT_VAL_END,
    test_end: str | None = None,
    feature_cols: list[str] | None = None,
    window_type: str = "expanding",
    window_size: int | None = 252,
) -> None:
    """
    Evaluate single-day classical models under a walk-forward regime.

    window_type: "expanding" grows history each step; "fixed" keeps only the latest `window_size` rows.
    """
    df = load_features(features_path)
    feature_cols = feature_cols or get_default_feature_columns()
    target_cls = horizon_target(1, task="classification")
    target_reg = horizon_target(1, task="regression")

    train_df, val_df, test_df = split_by_date(df, train_end, val_end, test_end)
    train_df.attrs["split_label"] = "train"
    val_df.attrs["split_label"] = "validation"
    test_df.attrs["split_label"] = "test"

    classification_records: list[dict] = []
    regression_records: list[dict] = []
    regression_pred_frames: list[pd.DataFrame] = []

    print("\n### PrevDayDirection baseline (walk-forward comparison) ###")
    baseline_metrics = evaluate_prevday_baseline(val_df, test_df, target_cls)
    for split, values in baseline_metrics.items():
        pretty_print(f"PrevDayDirection - {split.title()}", values)
    classification_records.append({"model": "PrevDayDirection", "metrics": baseline_metrics})

    classification_factories: list[tuple[str, ClassifierFactory]] = [
        ("LogisticRegression", lambda: get_classification_model("logistic")),
        ("LinearSVM", lambda: get_classification_model("svm")),
    ]

    for name, factory in classification_factories:
        print(f"\n[WalkForward] Starting classifier: {name} ({window_type})")
        history = train_df.copy()
        metrics: dict[str, dict] = {}
        val_metrics, history = _walkforward_classification(
            factory, history, val_df, feature_cols, target_cls, window_type=window_type, window_size=window_size
        )
        if val_metrics:
            pretty_print(f"{name} WalkForward - Validation", val_metrics)
            metrics["validation"] = val_metrics
        test_metrics, history = _walkforward_classification(
            factory, history, test_df, feature_cols, target_cls, window_type=window_type, window_size=window_size
        )
        if test_metrics:
            pretty_print(f"{name} WalkForward - Test", test_metrics)
            metrics["test"] = test_metrics
        classification_records.append({"model": f"{name}_WalkForward", "metrics": metrics})

    regression_factories: list[tuple[str, RegressorFactory]] = [
        ("LinearRegression", lambda: get_regression_model("linear")),
        ("Ridge", lambda: get_regression_model("ridge")),
        ("Lasso", lambda: get_regression_model("lasso")),
        ("ElasticNet", lambda: get_regression_model("elasticnet")),
        ("GradientBoosting", lambda: get_regression_model("gradientboosting")),
    ]

    for name, factory in regression_factories:
        print(f"\n[WalkForward] Starting regressor: {name} ({window_type})")
        history = train_df.copy()
        metrics: dict[str, dict] = {}
        val_metrics, history, val_preds = _walkforward_regression(
            factory,
            history,
            val_df,
            feature_cols,
            target_reg,
            window_type=window_type,
            window_size=window_size,
            model_name=name,
        )
        if val_metrics:
            pretty_print(f"{name} WalkForward - Validation", val_metrics)
            metrics["validation"] = val_metrics
        if not val_preds.empty:
            val_preds["model"] = name
            val_preds["horizon"] = 1
            regression_pred_frames.append(val_preds)
        test_metrics, history, test_preds = _walkforward_regression(
            factory,
            history,
            test_df,
            feature_cols,
            target_reg,
            window_type=window_type,
            window_size=window_size,
            model_name=name,
        )
        if test_metrics:
            pretty_print(f"{name} WalkForward - Test", test_metrics)
            metrics["test"] = test_metrics
        if not test_preds.empty:
            test_preds["model"] = name
            test_preds["horizon"] = 1
            regression_pred_frames.append(test_preds)
        regression_records.append({"model": f"{name}_WalkForward", "metrics": metrics})

    result_payload = {
        "stage": "single_day_simple_walkforward",
        "target_horizon": 1,
        "features_path": as_relative_path(features_path),
        "train_end": train_end,
        "val_end": val_end,
        "test_end": test_end,
        "classification": classification_records,
        "regression": regression_records,
        "window_type": window_type,
        "window_size": window_size,
    }
    save_stage_results("single_day_simple_walkforward", result_payload)
    if regression_pred_frames:
        preds_out = pd.concat(regression_pred_frames, ignore_index=True)
        preds_out["stage"] = "single_day_simple_walkforward"
        preds_out["train_end"] = train_end
        preds_out["val_end"] = val_end
        preds_out["test_end"] = test_end
        preds_out["window_type"] = window_type
        preds_out["window_size"] = window_size
        out_path = PREDICTIONS_DIR / "single_day_simple_walkforward_regression.csv"
        preds_out.to_csv(out_path, index=False)
        print(f"Saved regression predictions to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-day classical walk-forward experiments.")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURE_PATH)
    parser.add_argument("--train-end", type=str, default=DEFAULT_TRAIN_END)
    parser.add_argument("--val-end", type=str, default=DEFAULT_VAL_END)
    parser.add_argument("--test-end", type=str, default=None)
    parser.add_argument(
        "--window-type",
        choices=["expanding", "fixed"],
        default="expanding",
        help="expanding = grow history; fixed = slide a fixed-size window",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=252,
        help="Size of the fixed window (rows); used only when --window-type fixed.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_single_day_simple_walkforward(
        features_path=args.features,
        train_end=args.train_end,
        val_end=args.val_end,
        test_end=args.test_end,
        window_type=args.window_type,
        window_size=args.window_size,
    )
