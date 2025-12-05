"""
Data preparation script: merge VOO OHLCV data with macro indicators.

Usage:
    python -m src.data_preprocessing
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from .utils import PROJECT_ROOT, DEFAULT_MASTER_PATH


def _read_cached_series(csv_path: Path) -> pd.Series | None:
    """Read a cached CSV containing Date + Close (or Adj Close)."""
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")
    else:
        df.index = pd.to_datetime(df.index)
    if "Close" in df.columns:
        series = df["Close"].copy()
    elif "Adj Close" in df.columns:
        series = df["Adj Close"].copy()
    else:
        numeric_cols = df.select_dtypes("number").columns
        if len(numeric_cols) == 0:
            return None
        series = df[numeric_cols[0]].copy()
    series.name = "Close"
    return series


def load_or_download_macro_series(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    cache_dir: Path,
) -> pd.DataFrame:
    """Load macro indicators (VIX/TNX/DXY) from cache or download via yfinance."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "^VIX": cache_dir / "vix.csv",
        "^TNX": cache_dir / "tnx.csv",
        "DX-Y.NYB": cache_dir / "dxy.csv",
    }

    series_dict: dict[str, pd.Series] = {}
    for ticker, path in mapping.items():
        series = _read_cached_series(path)
        if series is not None:
            subset = series.loc[(series.index >= start_date) & (series.index <= end_date)]
            series_dict[ticker] = subset

    missing = [ticker for ticker in mapping if ticker not in series_dict]
    if missing:
        try:
            import yfinance as yf

            downloaded = yf.download(missing, start=start_date, end=end_date, progress=False)
            if isinstance(downloaded.columns, pd.MultiIndex):
                close_prices = downloaded["Close"]
            else:
                close_prices = downloaded.rename(columns={"Close": missing[0]})
            for col in close_prices.columns:
                series = close_prices[col].dropna().copy()
                series.name = "Close"
                out_path = mapping[col]
                series.to_frame("Close").to_csv(out_path)
                series_dict[col] = series
        except Exception as exc:  # pragma: no cover - informational
            print(f"Warning: failed to download macro series via yfinance: {exc}")

    merged = pd.DataFrame(index=pd.date_range(start=start_date, end=end_date, freq="D"))
    for ticker, series in series_dict.items():
        merged[ticker] = series
    merged.index.name = "Date"
    merged = merged.ffill().dropna(how="all")
    return merged


def process_data(
    voo_path: Path = PROJECT_ROOT / "data" / "raw" / "voo.csv",
    output_path: Path = DEFAULT_MASTER_PATH,
    cache_dir: Path = PROJECT_ROOT / "data" / "external",
) -> None:
    """Main entry point for preprocessing raw data."""
    if not voo_path.exists():
        raise FileNotFoundError(f"VOO data not found at {voo_path}")

    voo_df = pd.read_csv(voo_path)
    voo_df["Date"] = pd.to_datetime(voo_df["Date"])
    voo_df.set_index("Date", inplace=True)

    start_date = voo_df.index.min()
    end_date = voo_df.index.max()
    print(f"VOO sample spans {start_date.date()} to {end_date.date()}")

    macro_df = load_or_download_macro_series(start_date, end_date, cache_dir)
    combined = voo_df.join(macro_df, how="left")
    combined.rename(
        columns={
            "Open": "VOO_Open",
            "High": "VOO_High",
            "Low": "VOO_Low",
            "Close": "VOO_Close",
            "Volume": "VOO_Volume",
            "^VIX": "VIX_Close",
            "^TNX": "TNX_Close",
            "DX-Y.NYB": "DXY_Close",
        },
        inplace=True,
    )
    for drop_col in ("OpenInt", "Ticker"):
        if drop_col in combined.columns:
            combined.drop(columns=drop_col, inplace=True)

    combined.sort_index(inplace=True)
    combined.ffill(inplace=True)
    combined.dropna(inplace=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path)
    print(f"Saved merged dataset to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge raw VOO data with macro indicators.")
    parser.add_argument("--voo", type=Path, default=PROJECT_ROOT / "data" / "raw" / "voo.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_MASTER_PATH)
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "data" / "external")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process_data(args.voo, args.out, args.cache)
