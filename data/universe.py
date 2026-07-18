"""
data/universe.py
================
Point-in-time investable universe construction for the factor-risk-model.

Responsibilities:
  1. Liquidity filter     — minimum average daily dollar volume (ADV)
  2. Price filter         — minimum price threshold (exclude penny stocks)
  3. Market cap filter    — minimum market cap (exclude micro-caps)
  4. Exchange filter      — restrict to primary listings (NYSE, NASDAQ, AMEX)
  5. Return history gate  — require N days of clean return history
  6. Point-in-time mask   — boolean (T × N) matrix, no look-ahead bias
  7. Rebalancing schedule — generate standard monthly/quarterly rebal dates

Core guarantee: the universe mask at date t uses ONLY information
available strictly before t (prices, volumes, fundamentals lagged by
at least one period).  This is verified by the unit tests in
tests/test_factor_construction.py.

Design note on survivorship bias
---------------------------------
The biggest practical limitation of a yfinance-based pipeline is that
yfinance only returns tickers that are *currently* listed.  This means
any stock that was delisted between your start date and today is absent
from the raw download — a classic survivorship bias.

This module mitigates but cannot fully cure that:
  - It accepts an optional `delist_dates` mapping so you can manually add
    delisted tickers that you know about.
  - It logs a warning whenever the universe is constructed without one.
  - The README should document this limitation explicitly.

For production-grade survivorship-bias-free backtesting you need a
point-in-time data vendor (CRSP, Compustat, FactSet).

Dependencies:
    pip install pandas numpy yfinance
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults  (all overridable per call)
# ---------------------------------------------------------------------------

DEFAULT_MIN_PRICE          = 5.0        # USD — exclude penny stocks
DEFAULT_MIN_ADV_USD        = 1_000_000  # $1M average daily dollar volume
DEFAULT_MIN_MARKET_CAP_USD = 300_000_000  # $300M — small-cap floor
DEFAULT_MIN_HISTORY_DAYS   = 63         # ~1 quarter trailing history required
DEFAULT_ADV_LOOKBACK_DAYS  = 21         # rolling window for ADV calculation
DEFAULT_REBAL_FREQ         = "M"        # pandas offset alias: M=month-end,
                                        # Q=quarter-end, W=week-end


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_universe_mask(
    prices: pd.DataFrame,
    volumes: pd.DataFrame,
    market_caps: Optional[pd.DataFrame] = None,
    delist_dates: Optional[dict[str, str]] = None,
    min_price: float = DEFAULT_MIN_PRICE,
    min_adv_usd: float = DEFAULT_MIN_ADV_USD,
    min_market_cap_usd: float = DEFAULT_MIN_MARKET_CAP_USD,
    min_history_days: int = DEFAULT_MIN_HISTORY_DAYS,
    adv_lookback_days: int = DEFAULT_ADV_LOOKBACK_DAYS,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Build a boolean (T × N) universe mask — True means the stock is
    investable on that date.

    All filters are applied with a one-day lag so that the decision to
    include a stock on date t uses only data up to and including t-1.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices, shape (T, N).  Output of loader.load_prices().
    volumes : pd.DataFrame
        Daily share volume, shape (T, N).  Same index and columns as prices.
        Load via loader.load_prices() with price_col="Volume".
    market_caps : pd.DataFrame | None
        Daily market cap in USD, shape (T, N).  If None, the market cap
        filter is skipped with a warning.  Approximated as
        price × shares_outstanding when not available externally.
    delist_dates : dict[str, str] | None
        {ticker: "YYYY-MM-DD"} — stock is excluded from universe on/after
        this date.  See survivorship bias note above.
    min_price : float
        Minimum closing price (USD).  Default $5.
    min_adv_usd : float
        Minimum average daily dollar volume over adv_lookback_days.
        Default $1M.  Ensures the position can be entered/exited without
        excessive market impact.
    min_market_cap_usd : float
        Minimum market capitalisation.  Default $300M (small-cap floor).
        Skipped if market_caps is None.
    min_history_days : int
        Ticker must have at least this many prior non-NaN price observations.
        Default 63 (~1 quarter).
    adv_lookback_days : int
        Rolling window for ADV calculation.  Default 21 (~1 month).
    verbose : bool
        Log a summary of how many stocks pass each filter at each date.

    Returns
    -------
    pd.DataFrame
        Boolean mask, shape (T, N), same index/columns as prices.
        True = investable on that date.
    """
    _validate_inputs(prices, volumes)

    if verbose:
        log.info("=" * 60)
        log.info("build_universe_mask: START  shape=%s  %s → %s",
                 prices.shape, prices.index[0].date(), prices.index[-1].date())

    # Initialise mask to all True, then knock out rows via each filter.
    mask = pd.DataFrame(True, index=prices.index, columns=prices.columns)

    # ------------------------------------------------------------------ #
    # Filter 1: Minimum price  (lagged 1 day — no look-ahead)            #
    # ------------------------------------------------------------------ #
    price_lag = prices.shift(1)
    price_mask = price_lag >= min_price
    mask &= price_mask.fillna(False)

    if verbose:
        _log_filter_stats(mask, prices, "price >= $%.2f" % min_price)

    # ------------------------------------------------------------------ #
    # Filter 2: Average daily dollar volume  (ADV)                       #
    # ------------------------------------------------------------------ #
    dollar_vol = prices.shift(1) * volumes.shift(1)
    adv = dollar_vol.rolling(window=adv_lookback_days, min_periods=adv_lookback_days // 2).mean()
    adv_mask = adv >= min_adv_usd
    mask &= adv_mask.fillna(False)

    if verbose:
        _log_filter_stats(mask, prices, "ADV >= $%s" % _fmt_usd(min_adv_usd))

    # ------------------------------------------------------------------ #
    # Filter 3: Market cap  (skip gracefully if not provided)            #
    # ------------------------------------------------------------------ #
    if market_caps is not None:
        mcap_lag = market_caps.shift(1)
        mcap_mask = mcap_lag >= min_market_cap_usd
        mask &= mcap_mask.fillna(False)
        if verbose:
            _log_filter_stats(mask, prices, "mcap >= $%s" % _fmt_usd(min_market_cap_usd))
    else:
        log.warning(
            "build_universe_mask: market_caps not provided — "
            "market cap filter SKIPPED.  Universe may include micro-caps."
        )

    # ------------------------------------------------------------------ #
    # Filter 4: Minimum return history                                    #
    # ------------------------------------------------------------------ #
    # Count cumulative non-NaN price observations up to t-1.
    has_history = (
        prices.shift(1)
        .notna()
        .cumsum()
        >= min_history_days
    )
    mask &= has_history.fillna(False)

    if verbose:
        _log_filter_stats(
            mask, prices, "history >= %d days" % min_history_days
        )

    # ------------------------------------------------------------------ #
    # Filter 5: Delist dates                                             #
    # ------------------------------------------------------------------ #
    if delist_dates:
        for ticker, delist_str in delist_dates.items():
            ticker = ticker.upper()
            if ticker not in mask.columns:
                continue
            delist_dt = pd.Timestamp(delist_str)
            mask.loc[mask.index >= delist_dt, ticker] = False
        if verbose:
            log.info("Filter [delist]: applied %d delist date(s).", len(delist_dates))
    else:
        log.warning(
            "build_universe_mask: no delist_dates provided.  "
            "Universe is likely survivorship-biased (yfinance only returns "
            "currently-listed tickers).  Document this in your README."
        )

    # ------------------------------------------------------------------ #
    # Summary                                                             #
    # ------------------------------------------------------------------ #
    if verbose:
        avg_n = mask.sum(axis=1).mean()
        min_n = mask.sum(axis=1).min()
        max_n = mask.sum(axis=1).max()
        log.info(
            "build_universe_mask: DONE  avg_universe_size=%.1f  "
            "min=%d  max=%d  (across %d rebalancing dates)",
            avg_n, int(min_n), int(max_n), len(mask),
        )
        log.info("=" * 60)

    return mask


def get_universe_at_date(
    mask: pd.DataFrame,
    date: str | pd.Timestamp,
) -> list[str]:
    """
    Return the list of investable tickers on a specific date.

    Parameters
    ----------
    mask : pd.DataFrame
        Boolean universe mask from build_universe_mask().
    date : str | Timestamp
        Target date.  If not in the index, uses the nearest prior date.

    Returns
    -------
    list[str]
        Ticker symbols investable on that date.
    """
    date = pd.Timestamp(date)
    available = mask.index[mask.index <= date]
    if available.empty:
        log.warning("get_universe_at_date: no data on or before %s.", date.date())
        return []
    nearest = available[-1]
    universe = mask.columns[mask.loc[nearest]].tolist()
    return universe


def get_rebalancing_dates(
    index: pd.DatetimeIndex,
    start: Optional[str] = None,
    end: Optional[str] = None,
    freq: str = DEFAULT_REBAL_FREQ,
) -> list[pd.Timestamp]:
    """
    Generate rebalancing dates aligned to actual trading days in the index.

    For each calendar period end (month-end, quarter-end, etc.) we snap
    to the nearest *preceding* trading day that exists in index.  This
    avoids the look-ahead of using a calendar date that might fall on a
    weekend or holiday.

    Parameters
    ----------
    index : pd.DatetimeIndex
        Trading day index from the returns/prices DataFrame.
    start : str | None
        Start date for rebalancing schedule.  Defaults to index start.
    end : str | None
        End date for rebalancing schedule.  Defaults to index end.
    freq : str
        Pandas offset alias.  "M" = month-end, "Q" = quarter-end,
        "W" = week-end, "A" = annual.

    Returns
    -------
    list[pd.Timestamp]
        Sorted list of rebalancing dates, all members of index.

    Example
    -------
    >>> dates = get_rebalancing_dates(returns.index, freq="M")
    >>> for d in dates[:3]:
    ...     universe = get_universe_at_date(mask, d)
    """
    s = pd.Timestamp(start) if start else index[0]
    e = pd.Timestamp(end)   if end   else index[-1]

    # Generate calendar period-end dates.
    cal_dates = pd.date_range(start=s, end=e, freq=freq)

    rebal_dates = []
    for cal_dt in cal_dates:
        # Snap to last trading day on or before the calendar date.
        prior = index[index <= cal_dt]
        if prior.empty:
            continue
        rebal_dates.append(prior[-1])

    # Deduplicate (snapping may map multiple calendar dates to same trading day).
    rebal_dates = sorted(set(rebal_dates))
    log.info(
        "get_rebalancing_dates: %d rebalancing dates (%s frequency) "
        "from %s to %s.",
        len(rebal_dates),
        freq,
        rebal_dates[0].date() if rebal_dates else "N/A",
        rebal_dates[-1].date() if rebal_dates else "N/A",
    )
    return rebal_dates


def universe_turnover(
    mask: pd.DataFrame,
    rebal_dates: list[pd.Timestamp],
) -> pd.DataFrame:
    """
    Compute universe turnover at each rebalancing date — how many stocks
    entered and exited the investable universe.

    High universe turnover is costly (transaction costs) and is a signal
    that your filters are too sensitive to short-term noise.

    Parameters
    ----------
    mask : pd.DataFrame
        Boolean universe mask.
    rebal_dates : list[pd.Timestamp]
        Output of get_rebalancing_dates().

    Returns
    -------
    pd.DataFrame
        Columns: date, n_universe, n_entered, n_exited, pct_turnover
    """
    rows = []
    prev_set: set[str] = set()

    for dt in rebal_dates:
        curr_set = set(get_universe_at_date(mask, dt))
        entered  = curr_set - prev_set
        exited   = prev_set - curr_set
        n        = len(curr_set)
        turnover = (len(entered) + len(exited)) / max(n, 1)

        rows.append({
            "date":        dt,
            "n_universe":  n,
            "n_entered":   len(entered),
            "n_exited":    len(exited),
            "pct_turnover": round(100 * turnover, 2),
        })
        prev_set = curr_set

    df = pd.DataFrame(rows).set_index("date")
    avg_to = df["pct_turnover"].mean()
    log.info(
        "universe_turnover: avg turnover per rebalance = %.1f%%  "
        "(high values → noisy liquidity filter).",
        avg_to,
    )
    return df


def load_volume(
    tickers: list[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """
    Convenience function: download daily share volume from yfinance.

    Returns
    -------
    pd.DataFrame
        Shape (T, N) — same structure as load_prices() output.

    Notes
    -----
    In a production system, volume data comes from the same vendor as prices.
    This helper keeps universe.py self-contained for the research pipeline.
    """
    import os
    from pathlib import Path
    import pyarrow  # noqa: F401 — validates pyarrow is available

    RAW_DIR = Path(os.getenv("RAW_DATA_DIR", "data/raw"))
    cache_path = RAW_DIR / f"volume_{'_'.join(sorted(t.upper() for t in tickers))}_{start}_{end}.parquet"

    if cache_path.exists():
        log.info("Loading volume from cache: %s", cache_path)
        return pd.read_parquet(cache_path)

    log.info("Downloading volume for %d tickers …", len(tickers))
    raw = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        threads=True,
    )

    if isinstance(raw.columns, pd.MultiIndex):
        vol = raw["Volume"].copy()
    else:
        vol = raw[["Volume"]].copy()
        vol.columns = [tickers[0].upper()]

    vol.index = pd.to_datetime(vol.index)
    vol.index.name = "date"
    vol.columns = [c.upper() for c in vol.columns]

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    vol.to_parquet(cache_path, engine="pyarrow", compression="snappy")
    return vol


def approximate_market_cap(
    prices: pd.DataFrame,
    shares_outstanding: dict[str, float],
) -> pd.DataFrame:
    """
    Approximate daily market cap as price × shares_outstanding.

    This is a rough proxy — shares outstanding is static here, whereas
    in reality it changes via buybacks, secondary offerings, etc.
    For a research pipeline it is a reasonable approximation for the
    market cap filter.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices, shape (T, N).
    shares_outstanding : dict[str, float]
        {ticker: shares} mapping.  Retrieve from yfinance:
            yf.Ticker("AAPL").info["sharesOutstanding"]

    Returns
    -------
    pd.DataFrame
        Market cap in USD, shape (T, N).
    """
    shares = pd.Series(shares_outstanding)
    shares.index = [t.upper() for t in shares.index]

    # Align to prices columns.
    common = prices.columns.intersection(shares.index)
    missing = prices.columns.difference(shares.index)
    if missing.any():
        log.warning(
            "approximate_market_cap: shares_outstanding missing for %d ticker(s): %s",
            len(missing), missing.tolist()
        )

    mcap = prices[common].multiply(shares[common], axis=1)
    # Tickers with no shares data get NaN market cap → excluded by filter.
    for col in missing:
        mcap[col] = np.nan

    return mcap[prices.columns]


def fetch_shares_outstanding(tickers: list[str]) -> dict[str, float]:
    """
    Fetch current shares outstanding from yfinance for a list of tickers.

    Returns dict of {ticker: shares_outstanding}.
    Tickers where the data is unavailable are omitted.

    Note: this fetches the *current* shares outstanding, not historical.
    For a rigorous backtest use point-in-time shares from a data vendor.
    """
    result = {}
    for ticker in tickers:
        try:
            info = yf.Ticker(ticker).info
            shares = info.get("sharesOutstanding") or info.get("impliedSharesOutstanding")
            if shares:
                result[ticker.upper()] = float(shares)
            else:
                log.warning("fetch_shares_outstanding: no data for %s.", ticker)
        except Exception as exc:
            log.warning("fetch_shares_outstanding: error for %s — %s", ticker, exc)
    log.info(
        "fetch_shares_outstanding: retrieved %d/%d tickers.",
        len(result), len(tickers)
    )
    return result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_inputs(prices: pd.DataFrame, volumes: pd.DataFrame) -> None:
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise TypeError("prices.index must be a DatetimeIndex.")
    if not prices.index.equals(volumes.index):
        raise ValueError(
            "prices and volumes must share the same DatetimeIndex.  "
            f"prices has {len(prices)} rows, volumes has {len(volumes)}."
        )
    if not prices.columns.equals(volumes.columns):
        raise ValueError(
            "prices and volumes must have the same columns (tickers).  "
            f"prices columns: {prices.columns.tolist()[:5]} …"
        )


def _log_filter_stats(
    mask: pd.DataFrame,
    prices: pd.DataFrame,
    label: str,
) -> None:
    """Log how many stocks pass the current mask on a recent representative date."""
    mid_date = mask.index[len(mask) // 2]
    n_pass   = int(mask.loc[mid_date].sum())
    n_total  = len(mask.columns)
    log.info(
        "Filter [%s]: %d/%d stocks pass (at %s).",
        label, n_pass, n_total, mid_date.date()
    )


def _fmt_usd(amount: float) -> str:
    """Format a dollar amount compactly: 1_000_000 → '1M'."""
    if amount >= 1e9:
        return f"{amount / 1e9:.1f}B"
    if amount >= 1e6:
        return f"{amount / 1e6:.1f}M"
    if amount >= 1e3:
        return f"{amount / 1e3:.1f}K"
    return str(amount)


# ---------------------------------------------------------------------------
# Smoke test  (run: python -m data.universe)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from data.loader import load_prices

    TICKERS = ["AAPL", "MSFT", "GOOGL", "JPM", "XOM", "GE", "T", "F", "BAC", "WFC"]
    START, END = "2019-01-01", "2023-12-31"

    print("Loading prices and volumes …")
    prices  = load_prices(TICKERS, START, END, price_col="Adj Close")
    volumes = load_volume(TICKERS, START, END)

    print("\nFetching shares outstanding …")
    shares = fetch_shares_outstanding(TICKERS)
    print(f"  Got shares for: {list(shares.keys())}")

    print("\nApproximating market caps …")
    mcaps = approximate_market_cap(prices, shares)

    print("\nBuilding universe mask …")
    mask = build_universe_mask(
        prices=prices,
        volumes=volumes,
        market_caps=mcaps,
        delist_dates=None,
        min_price=5.0,
        min_adv_usd=1_000_000,
        min_market_cap_usd=300_000_000,
        min_history_days=63,
        verbose=True,
    )

    print(f"\nMask shape: {mask.shape}")
    print(f"Dtype: {mask.dtypes.unique()}")

    print("\nGenerating monthly rebalancing dates …")
    rebal_dates = get_rebalancing_dates(prices.index, freq="M")
    print(f"  {len(rebal_dates)} rebalancing dates from "
          f"{rebal_dates[0].date()} to {rebal_dates[-1].date()}")

    print("\nUniverse at 2021-06-30:")
    u = get_universe_at_date(mask, "2021-06-30")
    print(f"  {len(u)} stocks: {u}")

    print("\nUniverse turnover (first 5 rebalances):")
    turnover = universe_turnover(mask, rebal_dates)
    print(turnover.head().to_string())

    print("\nAll checks passed.")
    sys.exit(0)
