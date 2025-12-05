"""
Runs the end-to-end `src/` pipeline:

    1. Data preprocessing
    2. Feature engineering
    3. Single-day baselines (simple + sequence models)
    4. Multi-day baselines (simple + sequence models)
    5. Regime clustering
    6. Error analysis summary
"""
from __future__ import annotations

import argparse
import subprocess

MODULES_IN_ORDER = [
    "src.data_preprocessing",
    "src.feature_engineering",
    "src.single_day_simple",
    "src.prevday_baseline",
    "src.single_day_complex",
    "src.multi_day_simple",
    "src.multi_day_complex",
    "src.regime_clustering",
    "src.error_analysis",
]


def run_module(module: str) -> None:
    print(f"\n>>> python -m {module}")
    subprocess.run(["python", "-m", module], check=True)


def run_pipeline() -> None:
    for module in MODULES_IN_ORDER:
        run_module(module)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Execute the entire src pipeline sequentially.")
    parser.add_argument(
        "--steps",
        nargs="*",
        default=MODULES_IN_ORDER,
        help="Optional list of modules to run (default: full pipeline).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    for module in args.steps:
        run_module(module)
