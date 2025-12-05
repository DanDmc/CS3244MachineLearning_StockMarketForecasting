"""
Feature selection pipeline to identify an optimal feature subset.

Usage:
    python -m src.feature_selection
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"

# output folder for feature selection artefacts
OUTPUT_PATH = PROJECT_ROOT / "results" / "feature_selection"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_PATH / "selected_features.json"

# domain-knowledge essentials to always keep
ESSENTIAL_FEATURES = [
    "VOO_Close",
    "VOO_Volume",
    "return",
    "VIX_Close",
    "TNX_Close",
    "DXY_Close",
    "rsi",
    "macd",
    "macd_signal",
    "bb_upper",
    "bb_lower",
    "day_of_week",
    "month",
    "week_of_year",
]

EXCLUDE_PATTERNS = [
    "return_next",
    "direction_next",
    "zreturn_next",
    "return_std",
]


def load_data() -> tuple[pd.DataFrame, list[str]]:
    """Load features and enumerate candidate columns."""
    df = pd.read_csv(FEATURES_PATH, index_col="Date", parse_dates=True)
    all_cols = df.columns.tolist()
    candidates = [col for col in all_cols if not any(p in col for p in EXCLUDE_PATTERNS)]
    return df, candidates


def correlation_pruning(df: pd.DataFrame, candidates: list[str], threshold: float = 0.90) -> list[str]:
    """Drop highly correlated features, preferring to keep essentials."""
    subset = df[candidates].copy()
    corr_matrix = subset.corr().abs()

    corr_path = OUTPUT_PATH / "correlation_matrix.csv"
    corr_matrix.to_csv(corr_path)
    print(f"Saved full correlation matrix to {corr_path}")

    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        plt.figure(figsize=(22, 18))
        sns.heatmap(corr_matrix, cmap="coolwarm", vmax=1, vmin=0, square=True, xticklabels=True, yticklabels=True)
        plt.xticks(rotation=90, fontsize=6)
        plt.yticks(fontsize=6)
        plt.tight_layout()
        full_heatmap_path = OUTPUT_PATH / "correlation_heatmap_full.png"
        plt.savefig(full_heatmap_path, dpi=300)
        plt.close()
        print(f"Saved full correlation heatmap to {full_heatmap_path}")
    except Exception as exc:
        print(f"Could not generate full heatmap: {exc}")

    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop: set[str] = set()

    for column in upper_tri.columns:
        correlated = upper_tri.index[upper_tri[column] > threshold].tolist()
        for corr_col in correlated:
            if column in ESSENTIAL_FEATURES and corr_col not in ESSENTIAL_FEATURES:
                to_drop.add(corr_col)
            elif corr_col in ESSENTIAL_FEATURES and column not in ESSENTIAL_FEATURES:
                to_drop.add(column)
            elif column not in ESSENTIAL_FEATURES and corr_col not in ESSENTIAL_FEATURES:
                to_drop.add(corr_col)

    kept = [col for col in candidates if col not in to_drop]
    print(f"\nCorrelation pruning: {len(candidates)} -> {len(kept)} features")
    print(f"Dropped {len(to_drop)} highly correlated features (> {threshold}):")
    print(sorted(to_drop))

    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        pruned_matrix = df[kept].corr().abs()
        plt.figure(figsize=(18, 16))
        sns.heatmap(pruned_matrix, cmap="coolwarm", vmax=1, vmin=0, square=True, xticklabels=True, yticklabels=True)
        plt.xticks(rotation=90, fontsize=7)
        plt.yticks(fontsize=7)
        plt.tight_layout()
        pruned_heatmap_path = OUTPUT_PATH / "correlation_heatmap_pruned.png"
        plt.savefig(pruned_heatmap_path, dpi=300)
        plt.close()
        print(f"Saved pruned correlation heatmap to {pruned_heatmap_path}")
    except Exception as exc:
        print(f"Could not generate pruned heatmap: {exc}")

    return kept


def lasso_selection(df: pd.DataFrame, features: list[str], target: str = "return_next_1d", top_k: int = 30) -> list[str]:
    """Select features via LassoCV, keeping essentials."""
    df_clean = df[features + [target]].dropna()
    X = df_clean[features].values
    y = df_clean[target].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    lasso = LassoCV(cv=5, random_state=42, max_iter=5000, n_alphas=100)
    lasso.fit(X_scaled, y)

    coef_abs = np.abs(lasso.coef_)
    feature_importance = (
        pd.DataFrame({"feature": features, "importance": coef_abs})
        .sort_values("importance", ascending=False)
    )

    nonzero = feature_importance[feature_importance["importance"] > 0]["feature"].tolist()
    essential_kept = [f for f in ESSENTIAL_FEATURES if f in features]
    lasso_selected = list(set(essential_kept + nonzero[:top_k]))

    print(f"\nLassoCV selection: {len(features)} -> {len(lasso_selected)} features")
    print(f"Alpha selected: {lasso.alpha_:.6f}")
    return lasso_selected


def gradient_boosting_selection(df: pd.DataFrame, features: list[str], target: str = "return_next_1d", top_k: int = 25) -> list[str]:
    """Select features using Gradient Boosting importances."""
    df_clean = df[features + [target]].dropna()
    X = df_clean[features].values
    y = df_clean[target].values

    gb = GradientBoostingRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        random_state=42,
    )
    gb.fit(X, y)

    feature_importance = (
        pd.DataFrame({"feature": features, "importance": gb.feature_importances_})
        .sort_values("importance", ascending=False)
    )
    essential_kept = [f for f in ESSENTIAL_FEATURES if f in features]
    top_features = feature_importance["feature"].head(top_k).tolist()
    gb_selected = list(set(essential_kept + top_features))

    print(f"\nGradient Boosting selection: {len(features)} -> {len(gb_selected)} features")
    print("Top 10 by importance:")
    for _, row in feature_importance.head(10).iterrows():
        print(f"  {row['feature']}: {row['importance']:.6f}")
    return gb_selected


def ensemble_selection(lasso_features: list[str], gb_features: list[str]) -> list[str]:
    """Combine Lasso and GB picks, preserving essential order."""
    combined = set(lasso_features) | set(gb_features)
    essential_kept = [f for f in ESSENTIAL_FEATURES if f in combined]
    other_features = sorted(f for f in combined if f not in ESSENTIAL_FEATURES)
    final = essential_kept + other_features

    print(f"\nEnsemble selection: {len(final)} features")
    print(f"  Essential features: {len(essential_kept)}")
    print(f"  Additional features: {len(other_features)}")
    return final


def main() -> None:
    print("=" * 80)
    print("Feature Selection Pipeline")
    print("=" * 80)

    df, candidate_cols = load_data()
    print(f"\nStarting with {len(candidate_cols)} candidate features")
    print(f"Essential features to preserve: {len(ESSENTIAL_FEATURES)}")

    print("\n" + "-" * 80)
    print("Step 1: Correlation Pruning (threshold=0.90)")
    print("-" * 80)
    after_corr = correlation_pruning(df, candidate_cols, threshold=0.90)

    print("\n" + "-" * 80)
    print("Step 2: LassoCV Selection")
    print("-" * 80)
    lasso_features = lasso_selection(df, after_corr, target="return_next_1d", top_k=30)

    print("\n" + "-" * 80)
    print("Step 3: Gradient Boosting Selection")
    print("-" * 80)
    gb_features = gradient_boosting_selection(df, after_corr, target="return_next_1d", top_k=25)

    print("\n" + "-" * 80)
    print("Step 4: Ensemble Selection")
    print("-" * 80)
    final_features = ensemble_selection(lasso_features, gb_features)

    print("\n" + "=" * 80)
    print("FINAL SELECTED FEATURES")
    print("=" * 80)
    for idx, feat in enumerate(final_features, 1):
        marker = " [ESSENTIAL]" if feat in ESSENTIAL_FEATURES else ""
        print(f"{idx:2d}. {feat}{marker}")

    output_data = {
        "method": "correlation_pruning + lasso + gradient_boosting + ensemble",
        "n_features": len(final_features),
        "features": final_features,
        "essential_features": ESSENTIAL_FEATURES,
    }
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print(f"\n✓ Results saved to {OUTPUT_FILE}")
    print("\nTo update your models, replace get_default_feature_columns() with:")
    print(f"    return {final_features}")


if __name__ == "__main__":
    main()
