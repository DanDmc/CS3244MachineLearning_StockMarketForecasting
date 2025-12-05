"""
utilities
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.dummy import DummyRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MASTER_PATH = PROJECT_ROOT / "data" / "processed" / "master_data.csv"
DEFAULT_FEATURE_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
SELECTED_FEATURES_PATH = RESULTS_DIR / "feature_selection" / "selected_features.json"
SELECTED_RESULTS_DIR = RESULTS_DIR / "selected_features_results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
SELECTED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Loading data
# ---------------------------------------------------------------------------


def ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure the DataFrame index is a DatetimeIndex."""
    if not isinstance(df.index, pd.DatetimeIndex):
        if "Date" in df.columns:
            df = df.set_index(pd.to_datetime(df["Date"]))
            df.drop(columns=["Date"], inplace=True)
        else:
            df.index = pd.to_datetime(df.index)
    return df


def load_master(path: Path | str = DEFAULT_MASTER_PATH) -> pd.DataFrame:
    """Load the processed OHLCV + macro dataset."""
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    return ensure_datetime_index(df)


def load_features(path: Path | str = DEFAULT_FEATURE_PATH) -> pd.DataFrame:
    """Load engineered features with forward targets."""
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    return ensure_datetime_index(df)


# ---------------------------------------------------------------------------
# Dataset splitting & scaling
# ---------------------------------------------------------------------------


def split_by_date(
    df: pd.DataFrame,
    train_end: str,
    val_end: str,
    test_end: str | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split a time-ordered dataframe into train / validation / test segments.
    """
    df = ensure_datetime_index(df.sort_index())
    train = df.loc[:train_end]
    val = df.loc[train_end:val_end].iloc[1:]
    if test_end:
        test = df.loc[val_end:test_end].iloc[1:]
    else:
        test = df.loc[val_end:].iloc[1:]
    return train, val, test


def scale_datasets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Iterable[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, MinMaxScaler]:
    """
    Apply Min-Max scaling on the feature columns using train statistics.
    Returns scaled copies plus the fitted scaler.
    """
    scaler = MinMaxScaler()
    train_scaled = train_df.copy()
    val_scaled = val_df.copy()
    test_scaled = test_df.copy()

    for df_scaled in (train_scaled, val_scaled, test_scaled):
        df_scaled.loc[:, feature_cols] = df_scaled.loc[:, feature_cols].astype(float)

    train_features = train_df.loc[:, feature_cols].to_numpy(dtype=float)
    val_features = val_df.loc[:, feature_cols].to_numpy(dtype=float)
    test_features = test_df.loc[:, feature_cols].to_numpy(dtype=float)

    train_scaled.loc[:, feature_cols] = scaler.fit_transform(train_features)
    val_scaled.loc[:, feature_cols] = scaler.transform(val_features)
    test_scaled.loc[:, feature_cols] = scaler.transform(test_features)
    return train_scaled, val_scaled, test_scaled, scaler


# ---------------------------------------------------------------------------
# Sequence construction
# ---------------------------------------------------------------------------


def create_sequences(
    df: pd.DataFrame,
    feature_cols: Iterable[str],
    target_col: str,
    lookback: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a tabular dataset into overlapping sequences for deep models."""
    features = df.loc[:, feature_cols].values
    target = df.loc[:, target_col].values
    X, y = [], []
    for idx in range(len(df) - lookback):
        X.append(features[idx : idx + lookback])
        y.append(target[idx + lookback])
    return np.asarray(X), np.asarray(y)


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict:
    """Compute a collection of classification metrics."""
    metrics: dict[str, Any] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_proba is not None and len(np.unique(y_true)) > 1:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        except ValueError:
            metrics["roc_auc"] = None
        try:
            metrics["pr_auc"] = average_precision_score(y_true, y_proba)
        except ValueError:
            metrics["pr_auc"] = None
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()
    return metrics


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute standard regression metrics plus directional accuracy."""
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else 0.0
    dir_acc = float(np.mean(np.sign(y_true) == np.sign(y_pred)))
    return {
        "mse": mse,
        "mae": mae,
        "r2": r2,
        "directional_accuracy": dir_acc,
    }


def pretty_print(title: str, payload: dict) -> None:
    """Nicely print a dictionary as indented JSON for readability."""
    print(f"\n=== {title} ===")
    print(json.dumps(payload, indent=2, default=_json_default))


# ---------------------------------------------------------------------------
# Model building
# ---------------------------------------------------------------------------


def get_default_feature_columns() -> list[str]:
    """
    Shared baseline feature set used across experiments.
    Must come from feature_selection (selected_features.json).
    """
    if not SELECTED_FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Selected feature list not found at {SELECTED_FEATURES_PATH}. "
            "Run `python -m src.feature_selection` first."
        )
    with open(SELECTED_FEATURES_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    features = data.get("features") or data.get("selected_features")
    if not features:
        raise ValueError(
            f"No features found in {SELECTED_FEATURES_PATH}; regenerate selection via `python -m src.feature_selection`."
        )
    return list(features)

def get_selected_feature_columns() -> list[str]:
    """get feature subset selected by the feature selection pipeline."""
    if not SELECTED_FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Selected feature file not found: {SELECTED_FEATURES_PATH}"
        )
    
    with open(SELECTED_FEATURES_PATH, "r") as f:
        data = json.load(f)
    
    return data["features"]


def horizon_target(
    horizon: int,
    task: str = "classification",
    use_z: bool = False,
) -> str:
    """Resolve target column name for the requested horizon and task."""
    prefix = "direction" if task == "classification" else "return"
    if task == "regression" and use_z:
        prefix = "zreturn"
    suffix = "next"
    return f"{prefix}_{suffix}_{horizon}d" if horizon > 1 else f"{prefix}_{suffix}_1d"


def get_classification_model(name: str):
    """Instantiate a scikit-learn classification model by name."""
    lower = name.lower()
    if lower in {"logistic", "logistic_regression"}:
        return LogisticRegression(max_iter=1000, random_state=42)
    if lower == "svm":
        base = LinearSVC(random_state=42)
        return CalibratedClassifierCV(base, cv=5)
    if lower in {"svm_balanced", "svm-balanced"}:
        base = LinearSVC(random_state=42, class_weight="balanced")
        return CalibratedClassifierCV(base, cv=5)
    raise ValueError(f"Unsupported classification model: {name}")


def get_regression_model(name: str):
    """Instantiate a regression model by name."""
    lower = name.lower()
    if lower in {"linear", "linearregression"}:
        return LinearRegression()
    if lower == "ridge":
        return Ridge(alpha=1.0, random_state=42)
    if lower == "lasso":
        return Lasso(alpha=0.001, random_state=42, max_iter=10000)
    if lower == "elasticnet":
        return ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000, random_state=42)
    if lower == "gradientboosting":
        return GradientBoostingRegressor(
            random_state=42,
            n_estimators=500,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            loss="squared_error",
        )
    if lower in {"historicalmean", "dummy"}:
        return DummyRegressor(strategy="mean")
    raise ValueError(f"Unsupported regression model: {name}")


def evaluate_classification_model(
    model,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Iterable[str],
    target_col: str,
    threshold: float = 0.5,
) -> dict:
    """Fit the classifier and compute validation/test metrics."""
    model.fit(train_df[feature_cols], train_df[target_col])

    results: dict[str, dict] = {}

    def _eval(split_df: pd.DataFrame, split_name: str):
        if split_df.empty:
            return
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(split_df[feature_cols])[:, 1]
        else:
            raise AttributeError(f"Model {model} does not support probability predictions.")
        preds = (proba > threshold).astype(int)
        results[split_name] = classification_metrics(split_df[target_col].values, preds, proba)

    _eval(val_df, "validation")
    _eval(test_df, "test")
    return results


def evaluate_regression_model(
    model,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Iterable[str],
    target_col: str,
    return_predictions: bool = False,
    model_name: str | None = None,
    stage: str | None = None,
    horizon: int | None = None,
    train_end: str | None = None,
    val_end: str | None = None,
    test_end: str | None = None,
    include_train_metrics: bool = False,
) -> tuple[dict, list[pd.DataFrame]] | dict:
    """
    Fit the regressor and compute validation/test metrics.

    If `return_predictions` is True, also return a list of DataFrames capturing
    per-instance predictions with split labels.
    """
    model.fit(train_df[feature_cols], train_df[target_col])

    results: dict[str, dict] = {}
    pred_frames: list[pd.DataFrame] = []

    def _eval(split_df: pd.DataFrame, split_name: str, collect_metrics: bool = True):
        if split_df.empty:
            return
        preds = model.predict(split_df[feature_cols])
        if collect_metrics:
            results[split_name] = regression_metrics(split_df[target_col].values, preds)
        if return_predictions:
            frame = pd.DataFrame(
                {
                    "Date": split_df.index,
                    "target": split_df[target_col].values,
                    "prediction": preds,
                    "split": split_name,
                    "model": model_name,
                    "stage": stage,
                    "horizon": horizon,
                    "train_end": train_end,
                    "val_end": val_end,
                    "test_end": test_end,
                    "target_col": target_col,
                }
            )
            pred_frames.append(frame)

    _eval(train_df, "train", collect_metrics=include_train_metrics)
    _eval(val_df, "validation")
    _eval(test_df, "test")

    if return_predictions:
        return results, pred_frames
    return results


def evaluate_prevday_baseline(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    return_col: str = "return",
) -> dict:
    """Evaluate the PrevDayDirection heuristic on validation and test sets."""
    results: dict[str, dict] = {}

    def _eval(split_df: pd.DataFrame, split_name: str):
        if split_df.empty or return_col not in split_df.columns:
            return
        proba = (split_df[return_col] > 0).astype(float).values
        preds = proba.astype(int)
        results[split_name] = classification_metrics(split_df[target_col].values, preds, proba)

    _eval(val_df, "validation")
    _eval(test_df, "test")
    return results


def build_sequence_model(
    model_type: str,
    input_shape: tuple[int, int],
    task: str,
    units: int = 64,
    dropout: float = 0.2,
    dense_units: int = 32,
    transformer_heads: int = 4,
    transformer_ff_dim: int = 128,
    transformer_layers: int = 2,
):
    """Construct a sequence model (LSTM/GRU/Transformer) for the specified task."""
    task = task.lower()
    model_type_lower = model_type.lower()

    if model_type_lower == "lstm":
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout

        model = Sequential()
        model.add(LSTM(units, return_sequences=True, input_shape=input_shape))
        model.add(Dropout(dropout))
        model.add(LSTM(max(units // 2, 16), return_sequences=False))
        model.add(Dropout(dropout))
        model.add(Dense(dense_units, activation="relu"))
        model.add(Dropout(dropout))
        activation = "sigmoid" if task == "classification" else "linear"
        loss = "binary_crossentropy" if task == "classification" else "mean_squared_error"
        model.add(Dense(1, activation=activation))
        model.compile(optimizer="adam", loss=loss, metrics=["accuracy"] if task == "classification" else None)
        return model

    if model_type_lower == "gru":
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import GRU, Dense, Dropout

        model = Sequential()
        model.add(GRU(units, return_sequences=True, input_shape=input_shape))
        model.add(Dropout(dropout))
        model.add(GRU(max(units // 2, 16), return_sequences=False))
        model.add(Dropout(dropout))
        model.add(Dense(dense_units, activation="relu"))
        model.add(Dropout(dropout))
        activation = "sigmoid" if task == "classification" else "linear"
        loss = "binary_crossentropy" if task == "classification" else "mean_squared_error"
        model.add(Dense(1, activation=activation))
        model.compile(optimizer="adam", loss=loss, metrics=["accuracy"] if task == "classification" else None)
        return model

    if model_type_lower == "transformer":
        from tensorflow.keras import Model, Input
        from tensorflow.keras.layers import (
            Dense,
            Dropout,
            GlobalAveragePooling1D,
            LayerNormalization,
            MultiHeadAttention,
        )

        inputs = Input(shape=input_shape)
        x = Dense(units)(inputs)
        for _ in range(transformer_layers):
            attn_output = MultiHeadAttention(num_heads=transformer_heads, key_dim=units)(x, x)
            x = LayerNormalization(epsilon=1e-6)(x + attn_output)
            ff = Dense(transformer_ff_dim, activation="relu")(x)
            ff = Dropout(dropout)(ff)
            ff = Dense(units)(ff)
            x = LayerNormalization(epsilon=1e-6)(x + ff)
        x = GlobalAveragePooling1D()(x)
        x = Dropout(dropout)(x)
        activation = "sigmoid" if task == "classification" else "linear"
        loss = "binary_crossentropy" if task == "classification" else "mean_squared_error"
        output = Dense(1, activation=activation)(x)
        model = Model(inputs=inputs, outputs=output)
        model.compile(optimizer="adam", loss=loss, metrics=["accuracy"] if task == "classification" else None)
        return model

    raise ValueError(f"Unsupported sequence model: {model_type}")


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------


def _json_default(obj: Any):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serialisable")


def save_stage_results(stage: str, payload: dict, suffix: str | None = None) -> Path:
    """
    Persist stage metrics to results/<stage><suffix>.json.

    Args:
        stage: logical stage name (e.g., 'single_day_simple').
        payload: Dictionary to serialise.
        suffix: Optional suffix appended to filename (e.g., '_h10').
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"{stage}{suffix or ''}.json"
    path = RESULTS_DIR / filename
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=_json_default)
    print(f"\nSaved results to {path}")
    return path


__all__ = [
    "PROJECT_ROOT",
    "DEFAULT_MASTER_PATH",
    "DEFAULT_FEATURE_PATH",
    "RESULTS_DIR",
    "as_relative_path",
    "ensure_datetime_index",
    "load_master",
    "load_features",
    "split_by_date",
    "scale_datasets",
    "create_sequences",
    "classification_metrics",
    "regression_metrics",
    "pretty_print",
    "get_default_feature_columns",
    "horizon_target",
    "get_classification_model",
    "get_regression_model",
    "evaluate_classification_model",
    "evaluate_regression_model",
    "evaluate_prevday_baseline",
    "build_sequence_model",
    "save_stage_results",
]
def as_relative_path(path: Path | str) -> str:
    """Return path relative to project root when possible."""
    p = Path(path)
    try:
        return str(p.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)

