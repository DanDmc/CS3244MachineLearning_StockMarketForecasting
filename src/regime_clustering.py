"""
Hidden Markov Model based regime clustering with visualisation and JSON summary.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn import hmm
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

from .utils import (
    DEFAULT_FEATURE_PATH,
    RESULTS_DIR,
    as_relative_path,
    load_features,
    pretty_print,
    save_stage_results,
    split_by_date,
)

DEFAULT_TRAIN_END = "2015-12-31"
DEFAULT_VAL_END = "2016-12-31"
DEFAULT_OUTPUT = DEFAULT_FEATURE_PATH.with_name("features_with_regimes.csv")

REGIME_FEATURES = [
    "return",
    "volatility_30d",
    "intraday_range_pct",
    "VIX_Close",
    "DXY_Close",
    "TNX_Close",
]


def prepare_hmm_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build a stationary feature subset suitable for Gaussian HMM."""
    df = df.copy()
    if "return" not in df.columns and "VOO_Close" in df.columns:
        df["return"] = df["VOO_Close"].pct_change()
    if "volatility_30d" not in df.columns and "return" in df.columns:
        df["volatility_30d"] = df["return"].rolling(window=30, min_periods=30).std() * np.sqrt(252)
    if "intraday_range_pct" not in df.columns and {"VOO_High", "VOO_Low", "VOO_Close"} <= set(df.columns):
        df["intraday_range_pct"] = (df["VOO_High"] - df["VOO_Low"]) / df["VOO_Close"]
    if "VIX_Close" in df.columns:
        df["VIX_Close"] = df["VIX_Close"].pct_change()
    if "DXY_Close" in df.columns:
        df["DXY_Close"] = df["DXY_Close"].pct_change()
    if "TNX_Close" in df.columns:
        df["TNX_Close"] = df["TNX_Close"].diff()
    columns = [c for c in REGIME_FEATURES if c in df.columns]
    out = df[columns].replace([np.inf, -np.inf], np.nan).dropna()
    return out


def fit_hmm(
    train_features: np.ndarray,
    n_states: int,
    n_iter: int = 200,
    random_state: int = 42,
) -> hmm.GaussianHMM:
    model = hmm.GaussianHMM(
        n_components=n_states,
        covariance_type="diag",
        n_iter=n_iter,
        random_state=random_state,
    )
    model.fit(train_features)
    return model


def run_regime_clustering(
    features_path: Path = DEFAULT_FEATURE_PATH,
    train_end: str = DEFAULT_TRAIN_END,
    val_end: str = DEFAULT_VAL_END,
    test_end: str | None = None,
    n_states: int = 3,
    output_path: Path = DEFAULT_OUTPUT,
) -> None:
    df_full = load_features(features_path).sort_index()
    hmm_df = prepare_hmm_features(df_full)
    hmm_df.sort_index(inplace=True)

    if hmm_df.empty:
        raise ValueError("No rows available for regime modelling after cleaning.")

    train_df, val_df, test_df = split_by_date(hmm_df, train_end, val_end, test_end)
    fit_df = pd.concat([train_df, val_df])
    scaler = StandardScaler()
    scaler.fit(fit_df.values)

    X_fit = scaler.transform(fit_df.values)
    model = fit_hmm(X_fit, n_states=n_states)

    X_all = scaler.transform(hmm_df.values)
    states = model.predict(X_all)
    _, posteriors = model.score_samples(X_all)

    regime_cols = [f"reg_post_{i}" for i in range(n_states)]
    enriched = df_full.loc[hmm_df.index].copy()
    enriched["market_regime"] = states
    for idx, col in enumerate(regime_cols):
        enriched[col] = posteriors[:, idx]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(output_path)

    # Plot regimes across VOO price
    figure_dir = RESULTS_DIR / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure_path = figure_dir / f"regime_price_n{n_states}.png"

    plt.figure(figsize=(15, 8))
    for state in range(n_states):
        mask = states == state
        plt.scatter(
            enriched.index[mask],
            enriched["VOO_Close"][mask],
            s=12,
            label=f"Regime {state}",
        )
    plt.title("VOO Price with Identified Market Regimes (stationary HMM)")
    plt.xlabel("Date")
    plt.ylabel("VOO Close Price")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_path, dpi=150)
    plt.close()

    counts = pd.Series(states).value_counts(normalize=True).sort_index()
    dist_payload = {f"state_{i}": float(counts.get(i, 0)) for i in range(n_states)}
    pretty_print("Regime state distribution", dist_payload)
    print(f"Saved regime-augmented features to {output_path}")
    print(f"Saved regime plot to {figure_path}")

    result_payload = {
        "stage": "regime_clustering",
        "features_path": as_relative_path(features_path),
        "train_end": train_end,
        "val_end": val_end,
        "test_end": test_end,
        "n_states": n_states,
        "output_csv": as_relative_path(output_path),
        "figure_path": as_relative_path(figure_path),
        "state_distribution": dist_payload,
    }
    save_stage_results("regime_clustering", result_payload, suffix=f"_n{n_states}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Market regime clustering with Gaussian HMM.")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURE_PATH)
    parser.add_argument("--train-end", type=str, default=DEFAULT_TRAIN_END)
    parser.add_argument("--val-end", type=str, default=DEFAULT_VAL_END)
    parser.add_argument("--test-end", type=str, default=None)
    parser.add_argument("--states", type=int, default=3)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_regime_clustering(
        features_path=args.features,
        train_end=args.train_end,
        val_end=args.val_end,
        test_end=args.test_end,
        n_states=args.states,
        output_path=args.out,
    )
