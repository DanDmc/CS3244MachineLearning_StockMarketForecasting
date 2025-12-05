"""
Feature selection pipeline to identify optimal feature subset.

Usage:
    python feature_selection.py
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

# create a dedicated folder for feature selection results
OUTPUT_PATH = PROJECT_ROOT / "results" / "feature_selection_no_essentials"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# final JSON save file
OUTPUT_FILE = OUTPUT_PATH / "selected_features.json"

#features we'll definitely keep (based on domain-knwoledge)
ESSENTIAL_FEATURES = []



EXCLUDE_PATTERNS = [
    "return_next",
    "direction_next",
    "zreturn_next",
    "return_std",
]


def load_data() -> tuple[pd.DataFrame, list[str]]:
    """Load features and identify candidate columns."""
    df = pd.read_csv(FEATURES_PATH, index_col="Date", parse_dates=True)
    
    all_cols = df.columns.tolist()
    candidate_cols = [
        col for col in all_cols
        if not any(pattern in col for pattern in EXCLUDE_PATTERNS)
    ]
    
    return df, candidate_cols


# step 1, correlation_pruning with threshold 0.90
def correlation_pruning(df: pd.DataFrame, candidates: list[str], threshold: float = 0.90) -> list[str]:
    """
    First pass: drop highly redundant features.
    Improved logic:
        - If two features are correlated > threshold:
            * If one is essential → keep essential, drop the other
            * If both non-essential → drop the one with HIGHER average correlation
    This keeps the feature that is more "unique" and removes the more redundant one.
    """

    subset = df[candidates].copy()

    # compute correlation matrix on the candidate features
    corr_matrix = subset.corr().abs()

    # compute the average correlation of each feature to all others
    avg_corr = corr_matrix.mean()

    # save the raw correlation matrix (useful if we want to inspect numbers directly)
    corr_path = OUTPUT_PATH / "correlation_matrix.csv"
    corr_matrix.to_csv(corr_path)
    print(f"Saved full correlation matrix to {corr_path}")

    # full heatmap
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        plt.figure(figsize=(22, 18))
        sns.heatmap(
            corr_matrix,
            cmap="coolwarm",
            vmax=1,
            vmin=0,
            square=True,
            xticklabels=True,
            yticklabels=True
        )
        plt.xticks(rotation=90, fontsize=6)
        plt.yticks(fontsize=6)
        plt.tight_layout()

        full_heatmap_path = OUTPUT_PATH / "correlation_heatmap_full.png"
        plt.savefig(full_heatmap_path, dpi=300)
        plt.close()
        print(f"Saved full correlation heatmap to {full_heatmap_path}")

    except Exception as e:
        print("Could not generate full heatmap:", e)

    # identify which features to drop based on threshold
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = set()

    for column in upper_tri.columns:
        correlated = upper_tri.index[upper_tri[column] > threshold].tolist()

        for corr_col in correlated:

            # if one is essential → keep essential
            if column in ESSENTIAL_FEATURES and corr_col not in ESSENTIAL_FEATURES:
                to_drop.add(corr_col)
                continue

            if corr_col in ESSENTIAL_FEATURES and column not in ESSENTIAL_FEATURES:
                to_drop.add(column)
                continue

            # if both are essential → keep both
            if column in ESSENTIAL_FEATURES and corr_col in ESSENTIAL_FEATURES:
                continue

            # otherwise (both non-essential): drop the one with HIGHER avg correlation
            if avg_corr[column] > avg_corr[corr_col]:
                to_drop.add(column)
            else:
                to_drop.add(corr_col)

    kept = [col for col in candidates if col not in to_drop]

    print(f"\nCorrelation pruning: {len(candidates)} -> {len(kept)} features")
    print(f"Dropped {len(to_drop)} highly correlated features (> {threshold}):")
    print(sorted(to_drop))

    # pruned heatmap
    try:
        pruned_matrix = df[kept].corr().abs()

        plt.figure(figsize=(18, 16))
        sns.heatmap(
            pruned_matrix,
            cmap="coolwarm",
            vmax=1,
            vmin=0,
            square=True,
            xticklabels=True,
            yticklabels=True
        )
        plt.xticks(rotation=90, fontsize=7)
        plt.yticks(fontsize=7)
        plt.tight_layout()

        pruned_heatmap_path = OUTPUT_PATH / "correlation_heatmap_pruned.png"
        plt.savefig(pruned_heatmap_path, dpi=300)
        plt.close()
        print(f"Saved pruned correlation heatmap to {pruned_heatmap_path}")

    except Exception as e:
        print("Could not generate pruned heatmap:", e)

    return kept




# step 2: lasso selection
def lasso_selection(df: pd.DataFrame, features: list[str], target: str = "return_next_1d", top_k: int = 30) -> list[str]:
    """
    Use LassoCV to see which features actually matter linearly.
    Lasso puts many coefficients to zero, so whatever survives tends to be useful.
    """

    # clean rows (Lasso can't handle NaNs)
    df_clean = df[features + [target]].dropna()

    # scale inputs since Lasso is sensitive to magnitudes
    X = df_clean[features].values
    y = df_clean[target].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    lasso = LassoCV(cv=5, random_state=42, max_iter=5000, n_alphas=100)
    lasso.fit(X_scaled, y)

    # coefficients tell us how important each feature is
    coef_abs = np.abs(lasso.coef_)
    feature_importance = pd.DataFrame({
        'feature': features,
        'importance': coef_abs
    }).sort_values('importance', ascending=False)

    # keep non-zero coefficients + top_k just in case
    nonzero_features = feature_importance[feature_importance['importance'] > 0]['feature'].tolist()
    essential_kept = [f for f in ESSENTIAL_FEATURES if f in features]

    lasso_selected = list(set(essential_kept + nonzero_features[:top_k]))

    print(f"\nLassoCV selection: {len(features)} -> {len(lasso_selected)} features")
    print(f"Alpha selected: {lasso.alpha_:.6f}")

    return lasso_selected


# step 3: gradient boosting
def gradient_boosting_selection(df: pd.DataFrame, features: list[str], target: str = "return_next_1d", top_k: int = 25) -> list[str]:
    """
    Use Gradient Boosting to get a non-linear view of feature importance.
    Trees can capture interactions that Lasso misses, so this helps balance things out.
    """

    # keep rows without NaNs (tree models can't handle missing values directly)
    df_clean = df[features + [target]].dropna()

    # split into X and y
    X = df_clean[features].values
    y = df_clean[target].values

    # train a GBM model with decent depth and enough trees to get stable importances
    gb = GradientBoostingRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        random_state=42
    )
    gb.fit(X, y)

    # extract importance scores (GBMs rank features by average split gain)
    feature_importance = pd.DataFrame({
        'feature': features,
        'importance': gb.feature_importances_
    }).sort_values('importance', ascending=False)

    # make sure essential features are always kept, even if GBM ranks them low
    essential_kept = [f for f in ESSENTIAL_FEATURES if f in features]

    # pick the top_k strongest features according to the GBM
    top_features = feature_importance['feature'].head(top_k).tolist()

    # union of essential features + top-ranked features
    gb_selected = list(set(essential_kept + top_features))

    print(f"\nGradient Boosting selection: {len(features)} -> {len(gb_selected)} features")
    print(f"Top 10 by importance:")
    for idx, row in feature_importance.head(10).iterrows():
        print(f"  {row['feature']}: {row['importance']:.6f}")

    return gb_selected


def ensemble_selection(lasso_features: list[str], gb_features: list[str]) -> list[str]:
    """
    Combine Lasso-selected and GBM-selected features.
    The idea is that Lasso gives a 'linear' perspective and GBM gives a 'non-linear' one,
    so taking the union usually gives a more balanced feature subset.
    """

    # union of both feature sets (no duplicates)
    combined = set(lasso_features) | set(gb_features)

    # essential features should appear first in the final output (just for readability)
    essential_kept = [f for f in ESSENTIAL_FEATURES if f in combined]

    # everything else comes after (sorted just to keep things tidy)
    other_features = [f for f in combined if f not in ESSENTIAL_FEATURES]

    final = essential_kept + sorted(other_features)

    print(f"\nEnsemble selection: {len(final)} features")
    print(f"  Essential features: {len(essential_kept)}")
    print(f"  Additional features: {len(other_features)}")

    return final


def main():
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
    for i, feat in enumerate(final_features, 1):
        marker = " [ESSENTIAL]" if feat in ESSENTIAL_FEATURES else ""
        print(f"{i:2d}. {feat}{marker}")
    
    # write final selected features JSON
    output_data = {
        "method": "correlation_pruning + lasso + gradient_boosting + ensemble",
        "n_features": len(final_features),
        "features": final_features,
        "essential_features": ESSENTIAL_FEATURES,
    }
    
    with open(OUTPUT_FILE, "w") as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n✓ Results saved to {OUTPUT_FILE}")
    print("\nTo update your models, replace get_default_feature_columns() with:")
    print(f"    return {final_features}")


if __name__ == "__main__":
    main()
