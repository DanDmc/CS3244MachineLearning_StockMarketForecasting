"""
Single-day sequence models (LSTM/GRU/Transformer) with walk-forward evaluation (expanding or fixed window).

Sample usage:
    # Expanding window (default retrain each quarter)
    python -m src.single_day_complex_walkforward --lookback 60 --epochs 10

    # Fixed 1-year window (approx. 252 trading days)
    python -m src.single_day_complex_walkforward --window-type fixed --window-size 252 --lookback 60 --epochs 10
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
    build_sequence_model,
    classification_metrics,
    get_selected_feature_columns,
    horizon_target,
    load_features,
    pretty_print,
    regression_metrics,
    save_stage_results,
    split_by_date,
)

DEFAULT_TRAIN_END = "2015-12-31"
DEFAULT_VAL_END = "2016-12-31"
DEFAULT_MODELS = ("LSTM", "GRU", "Transformer")
PROGRESS_EVERY = 25


def _fit_sequence_model(
    model_type: str,
    history: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    lookback: int,
    task: str,
    epochs: int,
    batch_size: int,
    units: int,
) -> tuple[object, MinMaxScaler, pd.DataFrame]:
    """Scale history, build sequences, and fit a sequence model."""
    scaler = MinMaxScaler()
    history_scaled = history.copy()
    history_scaled.loc[:, feature_cols] = scaler.fit_transform(history_scaled[feature_cols].astype(float))
    X_hist, y_hist = _build_sequences(history_scaled, feature_cols, target_col, lookback)
    if len(X_hist) == 0:
        raise ValueError("Not enough history for sequence modelling; reduce lookback.")
    model = build_sequence_model(model_type, (X_hist.shape[1], X_hist.shape[2]), task=task, units=units)
    model.fit(X_hist, y_hist, epochs=epochs, batch_size=batch_size, verbose=0)
    return model, scaler, history_scaled


def _build_sequences(df_scaled: pd.DataFrame, feature_cols: list[str], target_col: str, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    feats = df_scaled[feature_cols].values
    targets = df_scaled[target_col].values
    for i in range(len(df_scaled) - lookback):
        X.append(feats[i : i + lookback])
        y.append(targets[i + lookback])
    return np.asarray(X), np.asarray(y)


def _walkforward_sequence(
    model_type: str,
    history: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    lookback: int,
    epochs: int,
    batch_size: int,
    units: int,
    task: str,
    window_type: str,
    window_size: int | None,
    progress_every: int = PROGRESS_EVERY,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Quarterly-retrain walk-forward for sequence models."""
    if eval_df.empty:
        return {}, history, pd.DataFrame()

    metrics: dict[str, dict] = {}
    rows: list[dict] = []

    cached_model = None
    cached_scaler = None
    history_scaled = None
    current_quarter = None
    split_label = eval_df.attrs.get("split_label", "unknown")

    def maybe_retrain(row_date: pd.Timestamp):
        nonlocal cached_model, cached_scaler, history_scaled, current_quarter
        quarter = (row_date.year, row_date.quarter)
        needs_retrain = cached_model is None or quarter != current_quarter
        if needs_retrain:
            current_quarter = quarter
            cached_model, cached_scaler, history_scaled = _fit_sequence_model(
                model_type,
                history,
                feature_cols,
                target_col,
                lookback,
                task,
                epochs,
                batch_size,
                units,
            )

    processed = 0
    total_rows = len(eval_df)

    for _, row in eval_df.iterrows():
        if pd.isna(row[target_col]):
            continue
        maybe_retrain(row.name)

        # scale current row features
        row_features = pd.DataFrame([row[feature_cols].astype(float).values], columns=feature_cols)
        scaled_row = cached_scaler.transform(row_features)

        # append scaled row to history_scaled for windowing
        history_scaled = pd.concat(
            [history_scaled, pd.DataFrame(scaled_row, index=[row.name], columns=feature_cols)]
        )
        if window_type == "fixed" and window_size:
            history_scaled = history_scaled.tail(window_size)
            history = history.tail(window_size)

        # build last lookback window
        if len(history_scaled) <= lookback:
            continue
        window_feats = history_scaled[feature_cols].values[-lookback:]
        X_window = np.expand_dims(window_feats, axis=0)
        pred_scaled = cached_model.predict(X_window, verbose=0).flatten()[0]
        rows.append(
            {
                "Date": row.name,
                "split": split_label,
                "target": row[target_col],
                "prediction": pred_scaled,
                "model": model_type,
            }
        )
        # update raw history with true row (unscaled) for next retrain
        history = pd.concat([history, row.to_frame().T])

        processed += 1
        if processed % progress_every == 0 or processed == total_rows:
            print(f"[WalkForward][{split_label}][{model_type}] processed {processed}/{total_rows}")

    if rows:
        df_preds = pd.DataFrame(rows)
        # compute metrics on this split
        y_true = df_preds["target"].values
        y_pred = df_preds["prediction"].values
        if task == "regression":
            metrics = regression_metrics(y_true, y_pred)
        else:
            preds_bin = (y_pred > 0.5).astype(int)
            metrics = classification_metrics(y_true, preds_bin, y_pred)
        return {"metrics": metrics}, history, df_preds
    return {}, history, pd.DataFrame()


def run_single_day_complex_walkforward(
    features_path: Path = DEFAULT_FEATURE_PATH,
    train_end: str = DEFAULT_TRAIN_END,
    val_end: str = DEFAULT_VAL_END,
    test_end: str | None = None,
    feature_cols: list[str] | None = None,
    lookback: int = 60,
    epochs: int = 10,
    batch_size: int = 32,
    units: int = 64,
    models: tuple[str, ...] = DEFAULT_MODELS,
    window_type: str = "expanding",
    window_size: int | None = 252,
) -> None:
    df = load_features(features_path)
    feature_cols = feature_cols or get_selected_feature_columns()
    target_reg = horizon_target(1, task="regression")

    train_df, val_df, test_df = split_by_date(df, train_end, val_end, test_end)
    train_df.attrs["split_label"] = "train"
    val_df.attrs["split_label"] = "validation"
    test_df.attrs["split_label"] = "test"

    regression_records: list[dict] = []
    pred_frames: list[pd.DataFrame] = []

    for model_type in models:
        print(f"\n[WalkForward] {model_type} (window={window_type}, size={window_size})")
        history = train_df.copy()
        metrics_all: dict[str, dict] = {}

        val_metrics, history, val_preds = _walkforward_sequence(
            model_type,
            history,
            val_df,
            feature_cols,
            target_reg,
            lookback,
            epochs,
            batch_size,
            units,
            task="regression",
            window_type=window_type,
            window_size=window_size,
        )
        if val_metrics:
            metrics_all["validation"] = val_metrics["metrics"]
            pretty_print(f"{model_type} WalkForward - Validation", val_metrics["metrics"])
        if not val_preds.empty:
            pred_frames.append(val_preds)

        test_metrics, history, test_preds = _walkforward_sequence(
            model_type,
            history,
            test_df,
            feature_cols,
            target_reg,
            lookback,
            epochs,
            batch_size,
            units,
            task="regression",
            window_type=window_type,
            window_size=window_size,
        )
        if test_metrics:
            metrics_all["test"] = test_metrics["metrics"]
            pretty_print(f"{model_type} WalkForward - Test", test_metrics["metrics"])
        if not test_preds.empty:
            pred_frames.append(test_preds)

        regression_records.append({"model": f"{model_type}_WalkForward", "metrics": metrics_all})

    result_payload = {
        "stage": "single_day_complex_walkforward",
        "target_horizon": 1,
        "features_path": as_relative_path(features_path),
        "train_end": train_end,
        "val_end": val_end,
        "test_end": test_end,
        "lookback": lookback,
        "epochs": epochs,
        "batch_size": batch_size,
        "units": units,
        "window_type": window_type,
        "window_size": window_size,
        "models_run": list(models),
        "regression": regression_records,
    }
    save_stage_results("single_day_complex_walkforward", result_payload)
    if pred_frames:
        preds_out = pd.concat(pred_frames, ignore_index=True)
        preds_out["stage"] = "single_day_complex_walkforward"
        preds_out["horizon"] = 1
        preds_out["train_end"] = train_end
        preds_out["val_end"] = val_end
        preds_out["test_end"] = test_end
        preds_out["window_type"] = window_type
        preds_out["window_size"] = window_size
        out_path = PREDICTIONS_DIR / "single_day_complex_walkforward_regression.csv"
        preds_out.to_csv(out_path, index=False)
        print(f"Saved regression predictions to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-day sequence walk-forward experiments.")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURE_PATH)
    parser.add_argument("--train-end", type=str, default=DEFAULT_TRAIN_END)
    parser.add_argument("--val-end", type=str, default=DEFAULT_VAL_END)
    parser.add_argument("--test-end", type=str, default=None)
    parser.add_argument("--lookback", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--units", type=int, default=64)
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Sequence model types to run (LSTM, GRU, Transformer).",
    )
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
    run_single_day_complex_walkforward(
        features_path=args.features,
        train_end=args.train_end,
        val_end=args.val_end,
        test_end=args.test_end,
        feature_cols=None,
        lookback=args.lookback,
        epochs=args.epochs,
        batch_size=args.batch_size,
        units=args.units,
        models=tuple(args.models),
        window_type=args.window_type,
        window_size=args.window_size,
    )
