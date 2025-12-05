"""
Consolidated error analysis across the src/ pipeline.

This script inspects the JSON summaries produced by the single/multi day stages
and, when available, performs per-instance diagnostics on exported prediction CSVs.

Outputs
-------
- results/error_analysis_overview.md
- results/error_analysis_overview.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

RESULTS_DIR = Path("results")
FEATURES_PATH = Path("data/processed/features.csv")
DEFAULT_PREDICTION = RESULTS_DIR / "next_day_return_predictions_lightgbm.csv"
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer, np.int64, np.int32)):
        return int(value)
    if isinstance(value, (np.floating, np.float32, np.float64)):
        if math.isnan(value):
            return None
        return float(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _to_markdown_table(rows: list[dict], columns: list[str]) -> str:
    if not rows:
        return "_No data_"
    header = "|" + " | ".join(columns) + "|"
    underline = "|" + " | ".join(["--"] * len(columns)) + "|"
    lines = [header, underline]
    for row in rows:
        line = "|" + " | ".join(
            "" if row.get(col) is None else f"{row[col]:.4f}" if isinstance(row.get(col), float) else str(row[col])
            for col in columns
        ) + "|"
        lines.append(line)
    return "\n".join(lines)


def _stage_files() -> list[Path]:
    patterns = [
        "single_day_*.json",
        "multi_day_*.json",
    ]
    files: list[Path] = []
    for pattern in patterns:
        files.extend(RESULTS_DIR.glob(pattern))
    return sorted(files)


def _stage_class(entry_stage: str) -> str:
    """Map stage names to human-friendly categories."""
    lower = entry_stage.lower()
    if "complex" in lower:
        return "complex"
    if "simple" in lower:
        return "simple"
    if "walkforward" in lower:
        return "walkforward"
    if "prevday" in lower:
        return "baseline"
    if "regime" in lower:
        return "clustering"
    return entry_stage


def _extract_test_metrics(entry: dict, keys: Iterable[str]) -> dict:
    metrics = entry.get("metrics", {})
    block = metrics.get("test") or metrics.get("validation") or {}
    return {k: block.get(k) for k in keys}


# ---------------------------------------------------------------------------
# Stage level analysis
# ---------------------------------------------------------------------------


def summarize_stage(path: Path) -> tuple[list[str], dict, list[dict], list[dict]]:
    data = json.loads(path.read_text())
    stage_name = data.get("stage", path.stem)
    target_horizon = data.get("target_horizon")

    stage_category = _stage_class(stage_name)

    classification_rows: list[dict] = []
    for entry in data.get("classification", []):
        metrics = _extract_test_metrics(entry, ["accuracy", "f1", "roc_auc", "pr_auc"])
        row = {
            "horizon": target_horizon,
            "stage_type": stage_category,
            "model": entry.get("model"),
        }
        row.update(metrics)
        classification_rows.append(row)

    regression_rows: list[dict] = []
    for entry in data.get("regression", []):
        metrics = _extract_test_metrics(entry, ["mse", "mae", "r2", "directional_accuracy"])
        row = {
            "horizon": target_horizon,
            "stage_type": stage_category,
            "model": entry.get("model"),
        }
        row.update(metrics)
        regression_rows.append(row)

    lines: list[str] = [f"## {stage_name} (horizon={target_horizon})"]

    summary_payload: dict[str, Any] = {
        "stage_file": str(path),
        "stage": stage_name,
        "target_horizon": target_horizon,
    }

    if classification_rows:
        acc_values = [r["accuracy"] for r in classification_rows if r.get("accuracy") is not None]
        f1_values = [r["f1"] for r in classification_rows if r.get("f1") is not None]
        best_acc = max(acc_values) if acc_values else None
        best_f1 = max(f1_values) if f1_values else None
        for row in classification_rows:
            comments: list[str] = []
            if best_acc is not None and row.get("accuracy") == best_acc:
                comments.append("Top accuracy (classification)")
            if best_f1 is not None and row.get("f1") == best_f1:
                comments.append("Top F1 (classification)")
            row["comment"] = ", ".join(comments) if comments else ""

        cls_table_cols = ["horizon", "stage_type", "model", "accuracy", "f1", "roc_auc", "pr_auc", "comment"]
        lines.append("### Classification metrics (test set)")
        lines.append(_to_markdown_table(classification_rows, cls_table_cols))
        best_cls = max(classification_rows, key=lambda r: r.get("f1") or float("-inf"))
        worst_cls = min(classification_rows, key=lambda r: r.get("f1") or float("inf"))
        lines.append(
            f"- Best F1: **{best_cls['model']}** ({best_cls.get('f1'):.4f}); "
            f"worst: **{worst_cls['model']}** ({worst_cls.get('f1'):.4f})."
        )
        if best_cls.get("roc_auc") is not None and best_cls.get("roc_auc") < 0.55:
            lines.append("  The best classifier still yields subpar ROC-AUC (<0.55), hinting at noisy targets.")
        summary_payload["classification"] = classification_rows
        summary_payload["classification_best"] = best_cls
        summary_payload["classification_worst"] = worst_cls

    if regression_rows:
        reg_cols = ["horizon", "stage_type", "model", "mse", "mae", "r2", "directional_accuracy"]
        lines.append("")
        lines.append("### Regression metrics (test set)")
        lines.append(_to_markdown_table(regression_rows, reg_cols))
        best_reg = max(regression_rows, key=lambda r: r.get("r2") if r.get("r2") is not None else float("-inf"))
        worst_reg = min(regression_rows, key=lambda r: r.get("r2") if r.get("r2") is not None else float("inf"))
        lines.append(
            f"- Best R²: **{best_reg['model']}** ({best_reg.get('r2')}), "
            f"worst: **{worst_reg['model']}** ({worst_reg.get('r2')})."
        )
        if best_reg.get("r2") is not None and best_reg.get("r2") < 0:
            lines.append("  All regressors show negative R², indicating they underperform the mean baseline.")
        summary_payload["regression"] = regression_rows
        summary_payload["regression_best"] = best_reg
        summary_payload["regression_worst"] = worst_reg

    lines.append("")
    return lines, summary_payload, classification_rows, regression_rows


# ---------------------------------------------------------------------------
# Per-instance diagnostics for LightGBM predictions
# ---------------------------------------------------------------------------


def analyze_prediction_file(pred_path: Path, features_path: Path) -> tuple[list[str], dict]:
    df = pd.read_csv(pred_path, parse_dates=["Date"])
    features = pd.read_csv(features_path, parse_dates=["Date"]).set_index("Date")
    merged = df.merge(features[["volatility_20d", "return_std_20d"]], on="Date", how="left")

    lines = [f"## Per-instance analysis: {pred_path.name}"]
    summary: dict[str, Any] = {"prediction_file": str(pred_path)}

    if {"True_Sign", "Pred_Sign"} <= set(merged.columns):
        y_true = merged["True_Sign"].astype(int)
        y_pred = merged["Pred_Sign"].astype(int)
        metrics_cls = {
            "accuracy": accuracy_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred, zero_division=0),
        }
        summary["classification_metrics"] = {k: _json_safe(v) for k, v in metrics_cls.items()}
        lines.append("### Classification (direction sign)")
        lines.append(f"- Accuracy: {metrics_cls['accuracy']:.4f}")
        lines.append(f"- F1: {metrics_cls['f1']:.4f}")

    if {"Target_Return", "Pred_Return"} <= set(merged.columns):
        y_true_reg = merged["Target_Return"].astype(float)
        y_pred_reg = merged["Pred_Return"].astype(float)
        metrics_reg = {
            "mse": mean_squared_error(y_true_reg, y_pred_reg),
            "mae": mean_absolute_error(y_true_reg, y_pred_reg),
            "r2": r2_score(y_true_reg, y_pred_reg),
            "directional_accuracy": float((np.sign(y_true_reg) == np.sign(y_pred_reg)).mean()),
        }
        summary["regression_metrics"] = {k: _json_safe(v) for k, v in metrics_reg.items()}
        lines.append("")
        lines.append("### Regression (delta next-day return)")
        for k, v in metrics_reg.items():
            lines.append(f"- {k}: {v:.6f}")

    lines.append("")
    return lines, summary


# ---------------------------------------------------------------------------
# Prediction plot helpers
# ---------------------------------------------------------------------------


def _detect_split_dates(df: pd.DataFrame) -> tuple[pd.Timestamp | None, pd.Timestamp | None, pd.Timestamp | None]:
    def _parse_series(col: str):
        if col not in df or df[col].empty:
            return None
        series = df[col].dropna()
        if series.empty:
            return None
        try:
            return pd.to_datetime(series.iloc[0])
        except Exception:
            return None

    train_end = _parse_series("train_end")
    val_end = _parse_series("val_end")
    test_end = _parse_series("test_end")
    return train_end, val_end, test_end


def _plot_predictions(df: pd.DataFrame, stem: str) -> None:
    import matplotlib.pyplot as plt

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    # normalise split labels
    if "split" in df.columns:
        df["split"] = df["split"].astype(str).str.lower()
    df.sort_values("Date", inplace=True)
    train_end, val_end, test_end = _detect_split_dates(df)

    def _split_lines(ax):
        for dt, label in [(train_end, "train_end"), (val_end, "val_end"), (test_end, "test_end")]:
            if dt is not None:
                ax.axvline(dt, color="grey", linestyle="--", linewidth=1, alpha=0.7, label=label)

    # Full timeline
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df["Date"], df["target"], label="Actual", color="black", linewidth=1.2)
    ax.plot(df["Date"], df["prediction"], label="Prediction", color="tab:blue", alpha=0.8)
    _split_lines(ax)
    ax.set_title(f"{stem} - full timeline")
    ax.set_ylabel("Return")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{stem}_full.png", dpi=200)
    plt.close(fig)

    # Test subset
    df_test = df[df.get("split", "").eq("test")].copy()
    if not df_test.empty:
        if val_end is not None:
            df_test = df_test[df_test["Date"] > val_end]
        if df_test.empty:
            return
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(df_test["Date"], df_test["target"], label="Actual", color="black", linewidth=1.2)
        ax.plot(df_test["Date"], df_test["prediction"], label="Prediction", color="tab:orange", alpha=0.8)
        _split_lines(ax)
        ax.set_title(f"{stem} - test only")
        ax.set_ylabel("Return")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"{stem}_test.png", dpi=200)
        plt.close(fig)


def generate_prediction_plots(predictions_dir: Path) -> None:
    if not predictions_dir.exists():
        return
    for csv_path in predictions_dir.glob("*.csv"):
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        if {"Date", "target", "prediction", "split"} <= set(df.columns):
            # group per model/stage/horizon
            group_cols = []
            if "stage" in df.columns:
                group_cols.append("stage")
            if "model" in df.columns:
                group_cols.append("model")
            if "horizon" in df.columns:
                group_cols.append("horizon")
            if not group_cols:
                group_cols = ["all"]
                df["all"] = "all"
            grouped = df.groupby(group_cols, dropna=False)
            for keys, subdf in grouped:
                if not isinstance(keys, tuple):
                    keys = (keys,)
                parts = [str(k) for k in keys if k is not None]
                stem = f"{csv_path.stem}_{'_'.join(parts)}"
                _plot_predictions(subdf, stem)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_analysis(include_predictions: bool = True) -> None:
    markdown_lines = ["# Error Analysis Overview (src pipeline)", ""]
    summary_payload: dict[str, Any] = {"stages": []}
    global_cls_rows: list[dict] = []
    global_reg_rows: list[dict] = []

    for stage_file in _stage_files():
        lines, payload, cls_rows, reg_rows = summarize_stage(stage_file)
        markdown_lines.extend(lines)
        summary_payload["stages"].append(payload)
        global_cls_rows.extend(cls_rows)
        global_reg_rows.extend(reg_rows)

    if global_cls_rows:
        global_cls_rows = sorted(global_cls_rows, key=lambda r: (r.get("horizon"), r.get("stage_type")))
        markdown_lines.append("# Consolidated classification summary")
        markdown_lines.append(
            _to_markdown_table(
                global_cls_rows,
                ["horizon", "stage_type", "model", "accuracy", "f1", "roc_auc", "pr_auc", "comment"],
            )
        )
        markdown_lines.append("")

    if global_reg_rows:
        global_reg_rows = sorted(global_reg_rows, key=lambda r: (r.get("horizon"), r.get("stage_type")))
        markdown_lines.append("# Consolidated regression summary")
        markdown_lines.append(
            _to_markdown_table(
                global_reg_rows,
                ["horizon", "stage_type", "model", "mse", "mae", "r2", "directional_accuracy"],
            )
        )
        markdown_lines.append("")

    if include_predictions and DEFAULT_PREDICTION.exists():
        lines, payload = analyze_prediction_file(DEFAULT_PREDICTION, FEATURES_PATH)
        markdown_lines.extend(lines)
        summary_payload["prediction_diagnostics"] = payload

    out_md = RESULTS_DIR / "error_analysis_overview.md"
    out_json = RESULTS_DIR / "error_analysis_overview.json"
    out_md.write_text("\n".join(markdown_lines), encoding="utf-8")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, default=_json_safe)
    # CSV exports for tidy downstream use
    cls_csv = RESULTS_DIR / "error_analysis_overview_classification.csv"
    reg_csv = RESULTS_DIR / "error_analysis_overview_regression.csv"
    if global_cls_rows:
        pd.DataFrame(global_cls_rows).to_csv(cls_csv, index=False)
    if global_reg_rows:
        pd.DataFrame(global_reg_rows).to_csv(reg_csv, index=False)
    # Generate prediction plots if per-instance CSVs exist
    generate_prediction_plots(Path("results/predictions"))
    print(f"Wrote {out_md} and {out_json}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarise error analysis for src pipeline models.")
    parser.add_argument("--skip-predictions", action="store_true", help="Skip per-instance prediction diagnostics.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_analysis(include_predictions=not args.skip_predictions)
