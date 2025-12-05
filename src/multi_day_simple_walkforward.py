"""
Multi-day classical baselines evaluated with walk-forward schemes (expanding or fixed window).

Sample usage:
    # Expanding window (default)
    python -m src.multi_day_simple_walkforward --horizon 10

    # Fixed 1-year window (approx. 252 trading days)
    python -m src.multi_day_simple_walkforward --horizon 10 --window-type fixed --window-size 252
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
    evaluate_classification_model,
    evaluate_prevday_baseline,
    get_classification_model,
    get_default_feature_columns,
    get_regression_model,
    horizon_target,
    load_features,
    pretty_print,
    regression_metrics,
    save_stage_results,
    scale_datasets,
    split_by_date,
)

DEFAULT_TRAIN_END = "2015-12-31"
DEFAULT_VAL_END = "2016-12-31"

ClassifierFactory = Callable[[], object]
RegressorFactory = Callable[[], object]
PROGRESS_EVERY = 25


def _prepare_training_data(history: pd.DataFrame, feature_cols: list[str], target_col: str) -> tuple[np.ndarray, np.ndarray, MinMaxScaler]:
    """Return scaled features/targets from the accumulated walk-forward history."""
    history_clean = history.dropna(subset=[target_col])
    if history_clean.empty:
        raise ValueError("Walk-forward history has no labelled rows; cannot fit model.")
    scaler = MinMaxScaler()
    feature_frame = history_clean.loc[:, feature_cols].astype(float)
    scaler.fit(feature_frame)
    X_train = scaler.transform(feature_frame)
    y_train = history_clean[target_col].values.astype(float)
    return X_train, y_train, scaler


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
    progress_every: int = PROGRESS_EVERY,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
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

    processed = 0
    total_rows = len(eval_df)
    for _, row in eval_df.iterrows():
        if pd.isna(row[target_col]):
            continue
        processed += 1
        needs_retrain = True
        if "gradientboosting" in model_name.lower():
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
        if processed % progress_every == 0 or processed == total_rows:
            print(f"[WalkForward][{split_label}] processed {processed}/{total_rows} rows")

    if not y_true:
        return {}, history, pd.DataFrame()
    metrics = regression_metrics(np.array(y_true), np.array(y_pred))
    preds_df = pd.DataFrame(
        {
            "Date": dates,
            "target": y_true,
            "prediction": y_pred,
            "split": splits,
        }
    )
    return metrics, history, preds_df


def run_multi_day_simple_walkforward(
    horizon: int = 10,
    features_path: Path = DEFAULT_FEATURE_PATH,
    train_end: str = DEFAULT_TRAIN_END,
    val_end: str = DEFAULT_VAL_END,
    test_end: str | None = None,
    feature_cols: list[str] | None = None,
    window_type: str = "expanding",
    window_size: int | None = 252,
) -> None:
    if horizon < 1:
        raise ValueError("Horizon must be >= 1")

    df = load_features(features_path)
    feature_cols = feature_cols or get_default_feature_columns()
    target_cls = horizon_target(horizon, task="classification")
    target_reg = horizon_target(horizon, task="regression")
    target_z = horizon_target(horizon, task="regression", use_z=True)

    train_df, val_df, test_df = split_by_date(df, train_end, val_end, test_end)
    train_df.attrs["split_label"] = "train"
    val_df.attrs["split_label"] = "validation"
    test_df.attrs["split_label"] = "test"

    classification_records: list[dict] = []
    regression_records: list[dict] = []
    regression_pred_frames: list[pd.DataFrame] = []

    print(f"\n### PrevDayDirection - Multi-day classification (h={horizon}) ###")
    baseline_metrics = evaluate_prevday_baseline(val_df, test_df, target_cls)
    for split, values in baseline_metrics.items():
        pretty_print(f"PrevDayDirection - {split.title()} (h={horizon})", values)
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
            train_df,
            val_df,
            test_df,
            feature_cols,
            target_cls,
        )
        for split, values in metrics.items():
            pretty_print(f"{name} - {split.title()} (h={horizon}, {window_type})", values)
        classification_records.append({"model": f"{name}_WalkForward", "metrics": metrics})

    regression_factories = [
        ("Ridge", lambda: get_regression_model("ridge")),
        ("Ridge_z", lambda: get_regression_model("ridge")),
        ("Lasso", lambda: get_regression_model("lasso")),
        ("ElasticNet", lambda: get_regression_model("elasticnet")),
        ("GradientBoosting", lambda: get_regression_model("gradientboosting")),
        ("HistoricalMean", lambda: get_regression_model("historicalmean")),
    ]
    for name, factory in regression_factories:
        print(f"\n[WalkForward][h={horizon}] Starting regressor: {name} ({window_type})")
        history = train_df.copy()
        metrics: dict[str, dict] = {}
        tgt_col = target_z if name.endswith("_z") and target_z in df.columns else target_reg
        val_metrics, history, val_preds = _walkforward_regression(
            factory,
            history,
            val_df,
            feature_cols,
            tgt_col,
            window_type=window_type,
            window_size=window_size,
            model_name=name,
        )
        if val_metrics:
            pretty_print(f"{name} WalkForward - Validation (h={horizon})", val_metrics)
            metrics["validation"] = val_metrics
        if not val_preds.empty:
            val_preds["model"] = name
            val_preds["horizon"] = horizon
            regression_pred_frames.append(val_preds)
        test_metrics, history, test_preds = _walkforward_regression(
            factory,
            history,
            test_df,
            feature_cols,
            tgt_col,
            window_type=window_type,
            window_size=window_size,
            model_name=name,
        )
        if test_metrics:
            pretty_print(f"{name} WalkForward - Test (h={horizon})", test_metrics)
            metrics["test"] = test_metrics
        if not test_preds.empty:
            test_preds["model"] = name
            test_preds["horizon"] = horizon
            regression_pred_frames.append(test_preds)
        regression_records.append({"model": f"{name}_WalkForward", "metrics": metrics, "target": tgt_col})

    result_payload = {
        "stage": "multi_day_simple_walkforward",
        "target_horizon": horizon,
        "features_path": as_relative_path(features_path),
        "train_end": train_end,
        "val_end": val_end,
        "test_end": test_end,
        "classification": classification_records,
        "regression": regression_records,
        "window_type": window_type,
        "window_size": window_size,
    }
    save_stage_results("multi_day_simple_walkforward", result_payload, suffix=f"_h{horizon}")
    if regression_pred_frames:
        preds_out = pd.concat(regression_pred_frames, ignore_index=True)
        preds_out["stage"] = "multi_day_simple_walkforward"
        preds_out["horizon"] = horizon
        preds_out["train_end"] = train_end
        preds_out["val_end"] = val_end
        preds_out["test_end"] = test_end
        preds_out["window_type"] = window_type
        preds_out["window_size"] = window_size
        out_path = PREDICTIONS_DIR / f"multi_day_simple_walkforward_regression_h{horizon}.csv"
        preds_out.to_csv(out_path, index=False)
        print(f"Saved regression predictions to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-day classical walk-forward experiments.")
    parser.add_argument("--horizon", type=int, default=10)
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
    run_multi_day_simple_walkforward(
        horizon=args.horizon,
        features_path=args.features,
        train_end=args.train_end,
        val_end=args.val_end,
        test_end=args.test_end,
        window_type=args.window_type,
        window_size=args.window_size,
    )
