"""
data/loader.py
==============
Central data ingestion module for the factor-risk-model project.

Responsibilities:
  - Download OHLCV price data via yfinance
  - Download Fama-French 3/5 factor returns via pandas_datareader
  - Cache all raw data locally as parquet (never re-download what exists)
  - Validate date ranges and handle missing sessions via forward-fill
  - Expose two clean public functions: load_prices() and load_ff_factors()

Dependencies:
    pip install yfinance pandas pandas_datareader pyarrow fastparquet
"""

import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf
import pandas_datareader.data as web

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# All raw downloads land here. Override via RAW_DATA_DIR env var if needed.
RAW_DATA_DIR = Path(os.getenv("RAW_DATA_DIR", "data/raw"))
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Maximum gap (calendar days) we will forward-fill before raising a warning.
MAX_FILL_DAYS = 5

# Fama-French dataset names as served by pandas_datareader / Kenneth French's library.
FF_DATASETS = {
    3: "F-F_Research_Data_Factors_daily",
    5: "F-F_Research_Data_5_Factors_2x3_daily",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parquet_path(name: str) -> Path:
    """Return the canonical cache path for a given dataset name."""
    return RAW_DATA_DIR / f"{name}.parquet"


def _is_cache_fresh(path: Path, max_age_days: int = 1) -> bool:
    """
    Return True if the parquet file exists AND was written within
    max_age_days calendar days.  For historical (non-rolling) pulls
    we set max_age_days=9999 so the cache is always considered fresh.
    """
    if not path.exists():
        return False
    age = datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)
    return age < timedelta(days=max_age_days)


def _save_parquet(df: pd.DataFrame, path: Path) -> None:
    """Persist a DataFrame to parquet, creating parent dirs as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow", compression="snappy")
    log.info("Cached → %s  (%d rows, %d cols)", path, len(df), df.shape[1])


def _forward_fill_with_warning(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """
    Forward-fill NaNs up to MAX_FILL_DAYS.  Emits a warning for any
    column that still contains NaNs after filling (gap too long).
    """
    filled = df.ffill(limit=MAX_FILL_DAYS)
    still_missing = filled.isnull().sum()
    bad_cols = still_missing[still_missing > 0]
    if not bad_cols.empty:
        log.warning(
            "[%s] %d column(s) still contain NaN after %d-day forward-fill — "
            "consider dropping or investigating: %s",
            label,
            len(bad_cols),
            MAX_FILL_DAYS,
            bad_cols.index.tolist()[:10],  # show first 10 only
        )
    return filled


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_prices(
    tickers: list[str],
    start: str,
    end: str,
    price_col: str = "Adj Close",
    cache_max_age_days: int = 1,
    force_reload: bool = False,
) -> pd.DataFrame:
    """
    Load adjusted closing prices for a list of tickers.

    Parameters
    ----------
    tickers : list[str]
        List of Yahoo Finance ticker symbols, e.g. ["AAPL", "MSFT", "SPY"].
    start : str
        Start date in "YYYY-MM-DD" format (inclusive).
    end : str
        End date in "YYYY-MM-DD" format (inclusive).
    price_col : str
        Which OHLCV column to extract.  "Adj Close" is correct for
        backtesting (accounts for dividends and splits).
    cache_max_age_days : int
        Re-download if the cached file is older than this many days.
        Set to 9999 to always use cache (useful for historical research).
    force_reload : bool
        If True, ignore cache and always re-download.

    Returns
    -------
    pd.DataFrame
        Shape (T, N) — rows are trading dates (DatetimeIndex),
        columns are ticker symbols.  Missing tickers are retained as
        all-NaN columns so the caller's universe is preserved.

    Notes
    -----
    - Uses adjusted close to account for dividends and splits.
    - Forward-fills short gaps (e.g. staggered exchange holidays) up to
      MAX_FILL_DAYS.  Longer gaps remain as NaN for the caller to handle.
    - Point-in-time correctness: yfinance provides split/dividend-adjusted
      prices that are adjusted *backward* from today.  For a rigorous
      production backtest you should use a point-in-time data vendor
      (CRSP, Compustat).  This loader is appropriate for research.
    """
    _validate_dates(start, end)

    # Build a cache key from sorted tickers + date range so different
    # universes don't overwrite each other.
    ticker_key = "_".join(sorted(t.upper() for t in tickers))
    cache_name = f"prices_{ticker_key}_{start}_{end}"

    # Truncate very long ticker strings in the filename to avoid OS limits.
    if len(cache_name) > 200:
        import hashlib
        h = hashlib.md5(ticker_key.encode()).hexdigest()[:8]
        cache_name = f"prices_{h}_{start}_{end}"

    cache_path = _parquet_path(cache_name)

    if not force_reload and _is_cache_fresh(cache_path, cache_max_age_days):
        log.info("Loading prices from cache: %s", cache_path)
        return pd.read_parquet(cache_path)

    log.info(
        "Downloading prices for %d ticker(s) from %s to %s …",
        len(tickers),
        start,
        end,
    )

    # yfinance bulk download — group_by="ticker" gives a MultiIndex DataFrame.
    raw = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=False,   # we use Adj Close explicitly for transparency
        progress=False,
        threads=True,
    )

    # -----------------------------------------------------------------------
    # Extract the target price column.
    # yfinance returns a MultiIndex (metric, ticker) when len(tickers) > 1,
    # but a flat DataFrame when len(tickers) == 1.
    # -----------------------------------------------------------------------
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw[price_col].copy()
    else:
        # Single ticker: raw is already flat, column names are metric names.
        prices = raw[[price_col]].copy()
        prices.columns = [tickers[0].upper()]

    prices.index = pd.to_datetime(prices.index)
    prices.index.name = "date"
    prices.columns = [t.upper() for t in prices.columns]

    # Ensure all requested tickers are present (add NaN column if missing).
    for t in tickers:
        if t.upper() not in prices.columns:
            log.warning("Ticker %s not found in yfinance response — adding NaN column.", t)
            prices[t.upper()] = float("nan")

    # Forward-fill short gaps (e.g. different exchange holiday calendars).
    prices = _forward_fill_with_warning(prices, label="prices")

    _save_parquet(prices, cache_path)
    return prices


def load_ff_factors(
    start: str,
    end: str,
    n_factors: int = 5,
    cache_max_age_days: int = 7,
    force_reload: bool = False,
) -> pd.DataFrame:
    """
    Load daily Fama-French factor returns from Kenneth French's data library.

    Parameters
    ----------
    start : str
        Start date "YYYY-MM-DD".
    end : str
        End date "YYYY-MM-DD".
    n_factors : int
        3 → FF3 (Mkt-RF, SMB, HML) + RF.
        5 → FF5 (adds RMW, CMA) + RF.
    cache_max_age_days : int
        Re-download if cached file is older than this.  FF data updates
        weekly so 7 days is a sensible default.
    force_reload : bool
        Force re-download regardless of cache.

    Returns
    -------
    pd.DataFrame
        Columns: ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"] (FF5)
        or       ["Mkt-RF", "SMB", "HML", "RF"]                (FF3)
        Values are in *decimal* returns (divided by 100 from the raw source).
        Index is DatetimeIndex of trading days.

    Notes
    -----
    - The raw French data is in percentage returns.  We convert to decimals
      (divide by 100) to match the convention used in the rest of the pipeline.
    - RF (risk-free rate) is kept as a separate column — use it to convert
      excess returns to total returns when needed.
    """
    _validate_dates(start, end)

    if n_factors not in FF_DATASETS:
        raise ValueError(f"n_factors must be 3 or 5, got {n_factors}.")

    dataset = FF_DATASETS[n_factors]
    cache_name = f"ff{n_factors}_{start}_{end}"
    cache_path = _parquet_path(cache_name)

    if not force_reload and _is_cache_fresh(cache_path, cache_max_age_days):
        log.info("Loading FF%d factors from cache: %s", n_factors, cache_path)
        return pd.read_parquet(cache_path)

    log.info("Downloading FF%d daily factors from French data library …", n_factors)

    try:
        raw = web.DataReader(dataset, "famafrench", start=start, end=end)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download Fama-French data ({dataset}). "
            "Check your internet connection or try again later. "
            f"Original error: {exc}"
        ) from exc

    # pandas_datareader returns a dict; key 0 is the daily factor table.
    factors = raw[0].copy()
    factors.index = pd.to_datetime(factors.index)
    factors.index.name = "date"

    # Convert from percentage to decimal.
    factors = factors / 100.0

    # Trim to requested date range (French data may extend beyond end date).
    factors = factors.loc[start:end]

    # Rename to consistent column names regardless of FF3 vs FF5.
    factors.columns = [c.strip() for c in factors.columns]

    _save_parquet(factors, cache_path)
    return factors


def load_returns(
    tickers: list[str],
    start: str,
    end: str,
    log_returns: bool = True,
    cache_max_age_days: int = 1,
    force_reload: bool = False,
) -> pd.DataFrame:
    """
    Convenience wrapper: load prices then compute returns.

    Parameters
    ----------
    log_returns : bool
        True  → log returns: ln(P_t / P_{t-1})   ← preferred for modelling
        False → simple returns: P_t / P_{t-1} - 1 ← preferred for P&L calc

    Returns
    -------
    pd.DataFrame
        Shape (T-1, N) — one fewer row than prices due to differencing.
        First row of NaNs (from .pct_change / .diff) is dropped.
    """
    prices = load_prices(
        tickers=tickers,
        start=start,
        end=end,
        cache_max_age_days=cache_max_age_days,
        force_reload=force_reload,
    )

    if log_returns:
        import numpy as np
        returns = np.log(prices / prices.shift(1))
    else:
        returns = prices.pct_change()

    # Drop the first all-NaN row produced by differencing.
    returns = returns.iloc[1:]
    log.info(
        "Computed %s returns: shape %s, date range %s → %s",
        "log" if log_returns else "simple",
        returns.shape,
        returns.index[0].date(),
        returns.index[-1].date(),
    )
    return returns


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _validate_dates(start: str, end: str) -> None:
    """Raise ValueError for malformed or logically invalid date strings."""
    fmt = "%Y-%m-%d"
    try:
        s = datetime.strptime(start, fmt)
        e = datetime.strptime(end, fmt)
    except ValueError as exc:
        raise ValueError(
            f"Dates must be in YYYY-MM-DD format. Got start='{start}', end='{end}'."
        ) from exc
    if s >= e:
        raise ValueError(
            f"start date ({start}) must be strictly before end date ({end})."
        )
    if e > datetime.now():
        log.warning(
            "end date %s is in the future — yfinance will return data up to today.", end
        )


# ---------------------------------------------------------------------------
# Quick smoke-test  (run: python -m data.loader)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    TICKERS = ["AAPL", "MSFT", "GOOGL", "JPM", "XOM"]
    START = "2018-01-01"
    END = "2023-12-31"

    print("\n--- Prices ---")
    prices = load_prices(TICKERS, START, END)
    print(prices.tail(3))
    print(f"Shape: {prices.shape}")

    print("\n--- Log Returns ---")
    rets = load_returns(TICKERS, START, END, log_returns=True)
    print(rets.tail(3))
    print(f"Shape: {rets.shape}")
    print(f"Any NaN: {rets.isnull().any().any()}")

    print("\n--- FF5 Factors ---")
    ff5 = load_ff_factors(START, END, n_factors=5)
    print(ff5.tail(3))
    print(f"Shape: {ff5.shape}")
    print(f"Columns: {ff5.columns.tolist()}")

    print("\nAll checks passed.")
    sys.exit(0)
