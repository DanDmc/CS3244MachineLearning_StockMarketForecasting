"""
Feature engineering pipeline: compute technical indicators and forward targets.

Usage:
    python -m src.feature_engineering
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

from .utils import DEFAULT_FEATURE_PATH, DEFAULT_MASTER_PATH, PROJECT_ROOT


# ---------------------------------------------------------------------------
# Technical indicators
# ---------------------------------------------------------------------------

def calculate_returns(df: pd.DataFrame, price_col: str = "VOO_Close") -> pd.DataFrame:
    """Append single-day percentage returns for the specified price column."""
    df["return"] = df[price_col].pct_change()
    return df


def calculate_rsi(df: pd.DataFrame, price_col: str = "VOO_Close", window: int = 14) -> pd.DataFrame:
    """Compute the classic RSI oscillator using rolling average gains/losses."""
    delta = df[price_col].diff()
    gain = delta.clip(lower=0).rolling(window=window, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    return df


def calculate_macd(
    df: pd.DataFrame,
    price_col: str = "VOO_Close",
    slow: int = 26,
    fast: int = 12,
    signal: int = 9,
) -> pd.DataFrame:
    """Compute MACD (+ signal line) using exponential moving averages."""
    ema_slow = df[price_col].ewm(span=slow, adjust=False).mean()
    ema_fast = df[price_col].ewm(span=fast, adjust=False).mean()
    df["macd"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd"].ewm(span=signal, adjust=False).mean()
    return df


def calculate_bollinger(df: pd.DataFrame, price_col: str = "VOO_Close", window: int = 20) -> pd.DataFrame:
    """Add Bollinger Band upper/lower envelopes."""
    rolling_mean = df[price_col].rolling(window=window, min_periods=window).mean()
    rolling_std = df[price_col].rolling(window=window, min_periods=window).std()
    df["bb_upper"] = rolling_mean + 2 * rolling_std
    df["bb_lower"] = rolling_mean - 2 * rolling_std
    return df


def calculate_volatility(
    df: pd.DataFrame,
    return_col: str = "return",
    windows: tuple[int, ...] = (5, 10, 20, 30),
) -> pd.DataFrame:
    """Estimate annualised rolling volatility for several windows."""
    for w in windows:
        df[f"volatility_{w}d"] = df[return_col].rolling(window=w, min_periods=w).std() * np.sqrt(252)
    return df


def add_moving_averages(
    df: pd.DataFrame,
    price_col: str = "VOO_Close",
    windows: tuple[int, ...] = (5, 10, 20, 50),
) -> pd.DataFrame:
    """Create SMA/EMA pairs and price-to-SMA ratios for supplied lookbacks."""
    for w in windows:
        df[f"sma_{w}"] = df[price_col].rolling(window=w, min_periods=w).mean()
        df[f"ema_{w}"] = df[price_col].ewm(span=w, adjust=False).mean()
        df[f"price_sma_ratio_{w}"] = df[price_col] / df[f"sma_{w}"]
    return df


def add_return_lags(df: pd.DataFrame, lags: tuple[int, ...] = (1, 2, 5, 10)) -> pd.DataFrame:
    """Expose lagged returns so models can capture short-term momentum."""
    if "return" not in df.columns:
        raise KeyError("Call calculate_returns before requesting return lags.")
    for lag in lags:
        df[f"return_lag_{lag}"] = df["return"].shift(lag)
    return df


def add_momentum(
    df: pd.DataFrame,
    price_col: str = "VOO_Close",
    windows: tuple[int, ...] = (5, 10, 20),
) -> pd.DataFrame:
    """Add rate-of-change momentum indicators across multiple horizons."""
    for w in windows:
        df[f"roc_{w}"] = df[price_col].pct_change(periods=w)
    return df


def add_volume_features(df: pd.DataFrame, vol_col: str = "VOO_Volume", window: int = 20) -> pd.DataFrame:
    """Compute rolling average volume, ratios, and On-Balance Volume (OBV)."""
    if vol_col not in df.columns:
        return df
    ma = df[vol_col].rolling(window=window, min_periods=window).mean()
    df[f"volume_ma_{window}"] = ma
    with np.errstate(divide="ignore", invalid="ignore"):
        df["volume_ratio"] = df[vol_col] / ma
    sign = np.sign(df["return"]).fillna(0)
    df["obv"] = (sign * df[vol_col]).cumsum()
    return df


def add_event_features(df: pd.DataFrame, events_path: Path | None) -> pd.DataFrame:
    """
    Merge generic binary indicators (if provided) for arbitrary events.
    Expected CSV schema: Date,event_type.
    """
    if events_path is None or not events_path.exists():
        return df
    try:
        events = pd.read_csv(events_path, parse_dates=["Date"])
        if "event_type" not in events.columns:
            return df
        events = events[["Date", "event_type"]].dropna()
        events["value"] = 1
        pivot = events.pivot_table(index="Date", columns="event_type", values="value", aggfunc="max").fillna(0)
        pivot.index = pd.to_datetime(pivot.index)
        df = df.join(pivot, how="left")
        df[pivot.columns] = df[pivot.columns].fillna(0)
        df["event_any"] = (df[pivot.columns].sum(axis=1) > 0).astype(int)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"Warning: failed to add event features ({exc})")
    return df


FOMC_SOURCE_URL = "https://raw.githubusercontent.com/vtasca/fed-statement-scraping/master/communications.csv"
DEFAULT_FOMC_CACHE = PROJECT_ROOT / "data" / "external" / "fomc_statements.csv"
DEFAULT_CPI_PATH = PROJECT_ROOT / "data" / "raw" / "cpi_release_dates.xlsx"


def _load_fomc_release_dates(cache_path: Path | None = None) -> pd.Series | None:
    """Load FOMC statement release dates from cache or remote."""
    cache_path = cache_path or DEFAULT_FOMC_CACHE
    df = None
    if cache_path.exists():
        try:
            df = pd.read_csv(cache_path, parse_dates=["Date", "Release Date"])
        except Exception as exc:  # pragma: no cover
            print(f"Warning: failed to read cached FOMC data ({exc})")
    if df is None:
        try:
            df = pd.read_csv(FOMC_SOURCE_URL, parse_dates=["Date", "Release Date"])
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(cache_path, index=False)
        except Exception as exc:  # pragma: no cover
            print(f"Warning: unable to download FOMC statements ({exc})")
            return None
    mask = df["Type"].str.contains("statement", case=False, na=False)
    release_dates = pd.to_datetime(df.loc[mask, "Release Date"]).dropna()
    if release_dates.empty:
        return None
    return release_dates.dt.normalize()


def _load_cpi_release_dates(cpi_path: Path | None = None) -> pd.Series | None:
    """Load CPI release dates from local Excel export."""
    cpi_path = cpi_path or DEFAULT_CPI_PATH
    if cpi_path is None or not cpi_path.exists():
        return None
    try:
        cpi = pd.read_excel(cpi_path, sheet_name="Release Dates")
    except Exception as exc:  # pragma: no cover
        print(f"Warning: failed to read CPI release dates ({exc})")
        return None
    series = pd.to_datetime(cpi["Release Dates"], errors="coerce").dropna()
    return series.dt.normalize() if not series.empty else None


def _generate_nfp_release_dates(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Approximate Non-Farm Payroll release dates (first Friday of each month)."""
    start = start - pd.DateOffset(months=1)
    end = end + pd.DateOffset(months=1)
    dates = pd.date_range(start=start, end=end, freq="WOM-1FRI")
    return pd.Series(dates).dt.normalize()


def _expand_window(dates: pd.Series, before: int = 1, after: int = 1) -> set[pd.Timestamp]:
    """Construct a window set using business-day offsets."""
    if dates is None or dates.empty:
        return set()
    base = {pd.Timestamp(d).normalize() for d in dates}
    expanded = set(base)
    for i in range(1, before + 1):
        expanded.update({(pd.Timestamp(d) - BDay(i)).normalize() for d in base})
    for i in range(1, after + 1):
        expanded.update({(pd.Timestamp(d) + BDay(i)).normalize() for d in base})
    return expanded


def add_macro_event_flags(
    df: pd.DataFrame,
    cpi_path: Path | None = None,
    fomc_cache: Path | None = None,
) -> pd.DataFrame:
    """
    Add macro-event indicators (FOMC/NFP/CPI releases and windows).
    Mirrors the feature work done on main.
    """
    index_dates = df.index.normalize()

    # FOMC
    fomc_dates = _load_fomc_release_dates(fomc_cache)
    if fomc_dates is not None:
        fomc_release_set = set(fomc_dates)
        fomc_window_set = _expand_window(fomc_dates, before=1, after=1)
        df["is_fomc_release"] = index_dates.isin(fomc_release_set).astype(int)
        df["is_fomc_window"] = index_dates.isin(fomc_window_set).astype(int)
    else:
        df["is_fomc_release"] = 0
        df["is_fomc_window"] = 0

    # NFP
    nfp_dates = _generate_nfp_release_dates(df.index.min(), df.index.max())
    nfp_release_set = set(nfp_dates)
    nfp_window_set = _expand_window(nfp_dates, before=1, after=1)
    df["is_nfp_release"] = index_dates.isin(nfp_release_set).astype(int)
    df["is_nfp_window"] = index_dates.isin(nfp_window_set).astype(int)

    # CPI
    cpi_dates = _load_cpi_release_dates(cpi_path)
    if cpi_dates is not None:
        cpi_release_set = set(cpi_dates)
        cpi_window_set = _expand_window(cpi_dates, before=1, after=1)
        df["is_cpi_release"] = index_dates.isin(cpi_release_set).astype(int)
        df["is_cpi_window"] = index_dates.isin(cpi_window_set).astype(int)
    else:
        df["is_cpi_release"] = 0
        df["is_cpi_window"] = 0

    return df


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

def add_forward_targets(df: pd.DataFrame, return_col: str = "return") -> pd.DataFrame:
    """Create forward-looking returns/directions for 1/5/10 day horizons plus z-scores."""
    df["return_next_1d"] = df[return_col].shift(-1)
    df["direction_next_1d"] = (df["return_next_1d"] > 0).astype(int)

    for horizon in (5, 10):
        forward_returns = df[return_col].shift(-1).rolling(window=horizon, min_periods=horizon).sum()
        df[f"return_next_{horizon}d"] = forward_returns
        df[f"direction_next_{horizon}d"] = (forward_returns > 0).astype(int)

    rolling_std = df[return_col].rolling(window=20, min_periods=20).std()
    df["return_std_20d"] = rolling_std
    with np.errstate(divide="ignore", invalid="ignore"):
        df["zreturn_next_1d"] = df["return_next_1d"] / rolling_std
        for horizon in (5, 10):
            df[f"zreturn_next_{horizon}d"] = df[f"return_next_{horizon}d"] / rolling_std
    return df


# ---------------------------------------------------------------------------
# Main routine
# ---------------------------------------------------------------------------

def feature_engineering(
    input_path: Path = DEFAULT_MASTER_PATH,
    output_path: Path = DEFAULT_FEATURE_PATH,
    events_path: Path | None = None,
    cpi_path: Path | None = DEFAULT_CPI_PATH,
    fomc_cache: Path | None = DEFAULT_FOMC_CACHE,
) -> None:
    """
    Orchestrate feature generation from the processed master dataset.

    Steps:
        1. Load merged OHLCV + macro data.
        2. Derive technical indicators, volume stats, seasonality columns.
        3. Optionally merge discrete economic-event markers.
        4. Produce forward-looking targets for single- and multi-day horizons.
        5. Drop rows with NaNs introduced by lookbacks and persist to disk.
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Processed master data not found at {input_path}")

    df = pd.read_csv(input_path, index_col="Date", parse_dates=True)

    df = calculate_returns(df)
    df = calculate_rsi(df)
    df = calculate_macd(df)
    df = calculate_bollinger(df)
    df = calculate_volatility(df)
    df = add_moving_averages(df)
    df = add_return_lags(df)
    df = add_momentum(df)
    df = add_volume_features(df)

    df["intraday_range_pct"] = (df["VOO_High"] - df["VOO_Low"]) / df["VOO_Close"]
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month
    df["week_of_year"] = df.index.isocalendar().week.astype(int)
    df["quarter"] = df.index.quarter

    df = add_event_features(df, events_path)
    df = add_macro_event_flags(df, cpi_path=cpi_path, fomc_cache=fomc_cache)
    df = add_forward_targets(df)

    original_rows = len(df)
    df.dropna(inplace=True)
    print(f"Dropped {original_rows - len(df)} rows due to NaNs.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path)
    print(f"Saved engineered features to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate engineered features for modelling.")
    parser.add_argument("--input", type=Path, default=DEFAULT_MASTER_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_FEATURE_PATH)
    parser.add_argument(
        "--events",
        type=Path,
        default=PROJECT_ROOT / "data" / "events" / "events.csv",
        help="Optional events CSV (Date,event_type).",
    )
    parser.add_argument(
        "--cpi-path",
        type=Path,
        default=DEFAULT_CPI_PATH,
        help="Path to CPI release date spreadsheet (Release Dates sheet).",
    )
    parser.add_argument(
        "--fomc-cache",
        type=Path,
        default=DEFAULT_FOMC_CACHE,
        help="Cache path for downloaded FOMC statement metadata.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    events_path = args.events if args.events.exists() else None
    feature_engineering(
        args.input,
        args.out,
        events_path=events_path,
        cpi_path=args.cpi_path if args.cpi_path.exists() else None,
        fomc_cache=args.fomc_cache,
    )
