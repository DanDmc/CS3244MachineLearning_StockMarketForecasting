"""
Standalone evaluation of the PrevDayDirection heuristic across horizons.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .utils import (
    DEFAULT_FEATURE_PATH,
    as_relative_path,
    evaluate_prevday_baseline,
    horizon_target,
    load_features,
    save_stage_results,
    split_by_date,
)

DEFAULT_TRAIN_END = "2015-12-31"
DEFAULT_VAL_END = "2016-12-31"
DEFAULT_HORIZONS = (1, 5, 10)


def run_prevday_baselines(
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    features_path: Path = DEFAULT_FEATURE_PATH,
    train_end: str = DEFAULT_TRAIN_END,
    val_end: str = DEFAULT_VAL_END,
    test_end: str | None = None,
) -> None:
    """
    Compute PrevDayDirection metrics for each requested horizon and persist them.

    These summaries mirror the structure of the other stage JSON files so the
    downstream error-analysis script can ingest them seamlessly.
    """
    df = load_features(features_path)

    for horizon in horizons:
        target_cls = horizon_target(horizon, task="classification")
        train_df, val_df, test_df = split_by_date(df, train_end, val_end, test_end)
        metrics = evaluate_prevday_baseline(val_df, test_df, target_cls)

        stage_name = "single_day_prevday" if horizon == 1 else "multi_day_prevday"
        suffix = "" if horizon == 1 else f"_h{horizon}"
        payload = {
            "stage": stage_name,
            "target_horizon": horizon,
            "features_path": as_relative_path(features_path),
            "train_end": train_end,
            "val_end": val_end,
            "test_end": test_end,
            "classification": [
                {
                    "model": "PrevDayDirection",
                    "metrics": metrics,
                }
            ],
            "regression": [],
        }
        save_stage_results(stage_name, payload, suffix=suffix)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PrevDayDirection heuristic for multiple horizons.")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURE_PATH)
    parser.add_argument("--train-end", type=str, default=DEFAULT_TRAIN_END)
    parser.add_argument("--val-end", type=str, default=DEFAULT_VAL_END)
    parser.add_argument("--test-end", type=str, default=None)
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=list(DEFAULT_HORIZONS),
        help="Horizons (in days) to evaluate (include 1 for single-day baseline).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_prevday_baselines(
        horizons=tuple(args.horizons),
        features_path=args.features,
        train_end=args.train_end,
        val_end=args.val_end,
        test_end=args.test_end,
    )
