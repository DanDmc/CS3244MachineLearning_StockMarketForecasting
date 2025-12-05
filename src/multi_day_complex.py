"""
Multi-day forecasting stage with sequence models (LSTM, GRU, Transformer).

Target horizons are configurable (default 10 days) and supported for both
classification (directional move) and regression (cumulative return or z-score).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .utils import (
    DEFAULT_FEATURE_PATH,
    as_relative_path,
    build_sequence_model,
    classification_metrics,
    create_sequences,
    evaluate_prevday_baseline,
    get_selected_feature_columns,
    horizon_target,
    load_features,
    PREDICTIONS_DIR,
    pretty_print,
    regression_metrics,
    save_stage_results,
    scale_datasets,
    split_by_date,
)

DEFAULT_TRAIN_END = "2015-12-31"
DEFAULT_VAL_END = "2016-12-31"
DEFAULT_MODELS = ("LSTM", "GRU", "Transformer")


def _evaluate_sequence_classification(
    model_type: str,
    train_s,
    val_s,
    test_s,
    feature_cols,
    target_col,
    lookback,
    epochs,
    batch_size,
    units,
    horizon: int,
) -> dict:
    """Train/evaluate a sequence classifier for the requested horizon."""
    X_train, y_train = create_sequences(train_s, feature_cols, target_col, lookback)
    X_val, y_val = create_sequences(val_s, feature_cols, target_col, lookback)
    X_test, y_test = create_sequences(test_s, feature_cols, target_col, lookback)

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Not enough data for sequence modelling; reduce lookback or adjust splits.")

    model = build_sequence_model(model_type, (X_train.shape[1], X_train.shape[2]), task="classification", units=units)
    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val) if len(X_val) > 0 else None,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
    )

    results: dict[str, dict] = {}
    for split_name, X, y in (
        ("validation", X_val, y_val),
        ("test", X_test, y_test),
    ):
        if len(X) == 0:
            continue
        proba = model.predict(X, verbose=0).flatten()
        preds = (proba > 0.5).astype(int)
        metrics = classification_metrics(y, preds, proba)
        pretty_print(f"{model_type} Classification - {split_name.title()} (h={horizon})", metrics)
        results[split_name] = metrics
    return results


def _evaluate_sequence_regression(
    model_type: str,
    train_s,
    val_s,
    test_s,
    feature_cols,
    target_col,
    lookback,
    epochs,
    batch_size,
    units,
    horizon: int,
) -> tuple[dict, list[pd.DataFrame]]:
    """Train/evaluate a sequence regressor for the requested horizon."""
    X_train, y_train = create_sequences(train_s, feature_cols, target_col, lookback)
    X_val, y_val = create_sequences(val_s, feature_cols, target_col, lookback)
    X_test, y_test = create_sequences(test_s, feature_cols, target_col, lookback)

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Not enough data for sequence modelling; reduce lookback or adjust splits.")

    model = build_sequence_model(model_type, (X_train.shape[1], X_train.shape[2]), task="regression", units=units)
    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val) if len(X_val) > 0 else None,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
    )

    results: dict[str, dict] = {}
    pred_frames: list[pd.DataFrame] = []
    for split_name, X, y, src_df in (
        ("train", X_train, y_train, train_s),
        ("validation", X_val, y_val, val_s),
        ("test", X_test, y_test, test_s),
    ):
        if len(X) == 0:
            continue
        preds = model.predict(X, verbose=0).flatten()
        metrics = regression_metrics(y, preds)
        pretty_print(f"{model_type} Regression - {split_name.title()} (h={horizon})", metrics)
        results[split_name] = metrics
        dates = src_df.index[lookback:]
        frame = pd.DataFrame(
            {
                "Date": dates,
                "target": src_df[target_col].values[lookback:],
                "prediction": preds,
                "split": split_name,
                "model": model_type,
            }
        )
        pred_frames.append(frame)
    return results, pred_frames


def run_multi_day_complex(
    horizon: int = 10,
    features_path: Path = DEFAULT_FEATURE_PATH,
    train_end: str = DEFAULT_TRAIN_END,
    val_end: str = DEFAULT_VAL_END,
    test_end: str | None = None,
    feature_cols: list[str] | None = None,
    lookback: int = 60,
    epochs: int = 25,
    batch_size: int = 32,
    units: int = 64,
    models: tuple[str, ...] = DEFAULT_MODELS,
) -> None:
    """
    Run LSTM/GRU/Transformer experiments for both classification and regression.

    Each model type is trained twice per horizon:
        - Directional classification using the `horizon_target(..., task="classification")`.
        - Return regression using the analogous regression target.
    The helper utilities handle scaling, sequence creation, metric logging, and the
    final JSON summary to ensure parity with the classical baselines.
    """
    if horizon < 1:
        raise ValueError("Horizon must be >= 1")

    df = load_features(features_path)
    feature_cols = feature_cols or get_selected_feature_columns()
    target_cls = horizon_target(horizon, task="classification")
    target_reg = horizon_target(horizon, task="regression")

    train_df, val_df, test_df = split_by_date(df, train_end, val_end, test_end)
    train_s, val_s, test_s, _ = scale_datasets(train_df, val_df, test_df, feature_cols)

    classification_records: list[dict] = []
    regression_records: list[dict] = []
    regression_pred_frames: list[pd.DataFrame] = []

    print(f"\n### PrevDayDirection - Multi-day classification (h={horizon}) ###")
    baseline_metrics = evaluate_prevday_baseline(val_df, test_df, target_cls)
    for split, values in baseline_metrics.items():
        pretty_print(f"PrevDayDirection - {split.title()} (h={horizon})", values)
    classification_records.append({"model": "PrevDayDirection", "metrics": baseline_metrics})

    for model_type in models:
        print(f"\n### {model_type} - Multi-day classification (h={horizon}) ###")
        cls_metrics = _evaluate_sequence_classification(
            model_type,
            train_s,
            val_s,
            test_s,
            feature_cols,
            target_cls,
            lookback,
            epochs,
            batch_size,
            units,
            horizon,
        )
        classification_records.append({"model": model_type, "metrics": cls_metrics})

        print(f"\n### {model_type} - Multi-day regression (h={horizon}) ###")
        reg_metrics, reg_preds = _evaluate_sequence_regression(
            model_type,
            train_s,
            val_s,
            test_s,
            feature_cols,
            target_reg,
            lookback,
            epochs,
            batch_size,
            units,
            horizon,
        )
        regression_records.append({"model": model_type, "metrics": reg_metrics})
        regression_pred_frames.extend(reg_preds)

    result_payload = {
        "stage": "multi_day_complex",
        "target_horizon": horizon,
        "features_path": as_relative_path(features_path),
        "train_end": train_end,
        "val_end": val_end,
        "test_end": test_end,
        "lookback": lookback,
        "epochs": epochs,
        "batch_size": batch_size,
        "units": units,
        "models_run": list(models),
        "classification": classification_records,
        "regression": regression_records,
    }
    save_stage_results("multi_day_complex", result_payload, suffix=f"_h{horizon}")
    if regression_pred_frames:
        preds_out = pd.concat(regression_pred_frames, ignore_index=True)
        preds_out["stage"] = "multi_day_complex"
        preds_out["horizon"] = horizon
        preds_out["train_end"] = train_end
        preds_out["val_end"] = val_end
        preds_out["test_end"] = test_end
        out_path = PREDICTIONS_DIR / f"multi_day_complex_regression_h{horizon}.csv"
        preds_out.to_csv(out_path, index=False)
        print(f"Saved regression predictions to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-day sequence models (classification + regression).")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURE_PATH)
    parser.add_argument("--train-end", type=str, default=DEFAULT_TRAIN_END)
    parser.add_argument("--val-end", type=str, default=DEFAULT_VAL_END)
    parser.add_argument("--test-end", type=str, default=None)
    parser.add_argument("--lookback", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--units", type=int, default=64)
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Sequence model types to run (LSTM, GRU, Transformer).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_multi_day_complex(
        horizon=args.horizon,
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
    )
