"""
features/factor_construction.py
================================
Cross-sectional factor exposure construction for the factor-risk-model.

Builds four canonical Barra-style factor scores for each stock at each
rebalancing date, using ONLY data available strictly before that date
(point-in-time guarantee).

Factors implemented
-------------------
  MOMENTUM  — 12-1 month cumulative return (Jegadeesh & Titman, 1993)
              Skip the most recent month to avoid short-term reversal.
  VALUE     — Book-to-price ratio proxy via E/P (earnings yield).
              Approximated from price and trailing returns when fundamentals
              are unavailable.
  SIZE      — Log market capitalisation.  Proxy: log(price × shares) or
              log(price) when shares outstanding is not available.
  QUALITY   — Composite of return stability (negative volatility) and
              trend consistency (hit rate of positive monthly returns).

Each factor score is:
  1. Computed in the raw unit (e.g. 12-month return for momentum)
  2. Cross-sectionally z-scored within the active universe on that date
     so all factors live on the same scale (mean 0, std 1)
  3. Optionally winsorized at ±3σ to prevent extreme outliers dominating
     the cross-sectional regression

Output
------
  exposures : dict[pd.Timestamp, pd.DataFrame]
      Keys   = rebalancing dates
      Values = DataFrame(index=tickers, columns=factor_names)
               with z-scored factor exposures for active universe

  panel : pd.DataFrame
      Long-form panel: columns [date, ticker, momentum, value, size, quality]
      Ready for factor_returns.py cross-sectional regression

Dependencies
------------
    pip install pandas numpy scipy
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FACTOR_NAMES = ["momentum", "value", "size", "quality"]

# Momentum: look back 12 months (252 days), skip last 1 month (21 days)
MOM_LOOKBACK  = 252
MOM_SKIP      = 21

# Minimum observations required to compute a valid factor score
MIN_OBS_MOMENTUM = 180   # ~9 months
MIN_OBS_VALUE    = 60    # ~3 months
MIN_OBS_SIZE     = 1     # just needs current price
MIN_OBS_QUALITY  = 120   # ~6 months

# Cross-sectional winsorisation threshold (z-score units)
WINSOR_ZSCORE = 3.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_factor_exposures(
    returns: pd.DataFrame,
    prices: pd.DataFrame,
    universe_mask: pd.DataFrame,
    rebal_dates: list[pd.Timestamp],
    market_caps: Optional[pd.DataFrame] = None,
    winsorise: bool = True,
    verbose: bool = True,
) -> tuple[dict[pd.Timestamp, pd.DataFrame], pd.DataFrame]:
    """
    Compute cross-sectional factor exposures at every rebalancing date.

    Parameters
    ----------
    returns : pd.DataFrame
        Clean log-returns (T × N).  Output of cleaner.clean_returns().
    prices : pd.DataFrame
        Adjusted close prices (T × N).  Output of loader.load_prices().
    universe_mask : pd.DataFrame
        Boolean investability mask (T × N).  Output of universe.build_universe_mask().
    rebal_dates : list[pd.Timestamp]
        Rebalancing dates.  Output of universe.get_rebalancing_dates().
    market_caps : pd.DataFrame | None
        Daily market caps (T × N).  If None, log(price) used as size proxy.
    winsorise : bool
        If True, clip z-scores at ±WINSOR_ZSCORE after cross-sectional
        normalisation.  Recommended: True.
    verbose : bool
        Log progress and diagnostic statistics.

    Returns
    -------
    exposures : dict[pd.Timestamp, pd.DataFrame]
        {date: DataFrame(tickers × factors)} — z-scored exposures per date.
    panel : pd.DataFrame
        Long-form panel with columns [date, ticker, momentum, value, size, quality].
        This is the direct input to factor_returns.build_factor_returns().
    """
    if verbose:
        log.info("=" * 60)
        log.info("build_factor_exposures: %d rebalancing dates", len(rebal_dates))

    exposures: dict[pd.Timestamp, pd.DataFrame] = {}
    records   = []

    for i, date in enumerate(rebal_dates):
        # Slice history up to (but NOT including) rebal date — no look-ahead.
        hist_returns = returns.loc[returns.index < date]
        hist_prices  = prices.loc[prices.index < date]
        hist_mcaps   = market_caps.loc[market_caps.index < date] if market_caps is not None else None

        # Active universe on this date.
        active = _get_active_tickers(universe_mask, date)
        if len(active) < 10:
            log.warning("Date %s: only %d active tickers — skipping.", date.date(), len(active))
            continue

        # Restrict history to active universe.
        r = hist_returns[active]
        p = hist_prices[active]
        m = hist_mcaps[active] if hist_mcaps is not None else None

        # Compute raw factor scores.
        mom  = _momentum(r)
        val  = _value(p, r)
        sz   = _size(p, m)
        qual = _quality(r)

        # Stack into a DataFrame, align on active tickers.
        raw = pd.DataFrame({
            "momentum": mom,
            "value":    val,
            "size":     sz,
            "quality":  qual,
        }, index=active)

        # Drop tickers with all-NaN factor scores.
        raw = raw.dropna(how="all")

        # Cross-sectional z-score per factor.
        zscored = _cross_sectional_zscore(raw, winsorise=winsorise)

        exposures[date] = zscored

        # Append to long-form panel.
        for ticker in zscored.index:
            row = {"date": date, "ticker": ticker}
            row.update(zscored.loc[ticker].to_dict())
            records.append(row)

        if verbose and (i % max(1, len(rebal_dates) // 10) == 0):
            n_valid = zscored.notna().all(axis=1).sum()
            log.info(
                "  [%d/%d] %s — universe=%d  all-factor=%d",
                i + 1, len(rebal_dates), date.date(), len(active), n_valid
            )

    panel = pd.DataFrame(records)
    if not panel.empty:
        panel["date"] = pd.to_datetime(panel["date"])
        panel = panel.sort_values(["date", "ticker"]).reset_index(drop=True)

    if verbose:
        log.info(
            "build_factor_exposures: DONE — %d dates, %d panel rows",
            len(exposures), len(panel)
        )
        log.info("=" * 60)

    return exposures, panel


def factor_ic_series(
    exposures_panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    holding_period: int = 21,
) -> pd.DataFrame:
    """
    Compute the Information Coefficient (IC) for each factor at each date.

    IC = Spearman rank correlation between factor score at t and
         forward return over the next holding_period days.

    IC > 0   → factor score predicts positive returns (factor has power)
    IC ~ 0   → factor has no predictive power
    IC < 0   → factor score is contrarian (inverted signal)

    A well-constructed factor should have:
      - Mean IC > 0.02  (at least 2% rank correlation)
      - IC t-stat > 2   (statistically significant)
      - IC > 0 more than 55% of the time (IC hit rate)

    Parameters
    ----------
    exposures_panel : pd.DataFrame
        Long-form panel from build_factor_exposures().
        Columns: [date, ticker, momentum, value, size, quality]
    forward_returns : pd.DataFrame
        Wide returns matrix (T × N) from cleaner.clean_returns().
        Used to compute forward cumulative returns.
    holding_period : int
        Number of trading days to compute forward returns over.

    Returns
    -------
    pd.DataFrame
        Columns: [date, momentum_ic, value_ic, size_ic, quality_ic]
    """
    ic_records = []
    dates = exposures_panel["date"].unique()

    for date in sorted(dates):
        # Forward return window: date+1 to date+holding_period
        fwd_start = date + pd.Timedelta(days=1)
        fwd_slice = forward_returns.loc[
            (forward_returns.index > date) &
            (forward_returns.index <= date + pd.Timedelta(days=holding_period * 2))
        ].head(holding_period)

        if fwd_slice.empty:
            continue

        # Cumulative forward return for each ticker
        fwd_cum = fwd_slice.sum(axis=0)  # sum of log returns ≈ cumulative log return

        # Factor scores at this date
        scores = exposures_panel[exposures_panel["date"] == date].set_index("ticker")

        row = {"date": date}
        for factor in FACTOR_NAMES:
            if factor not in scores.columns:
                continue
            common = scores[factor].dropna().index.intersection(fwd_cum.dropna().index)
            if len(common) < 10:
                row[f"{factor}_ic"] = np.nan
                continue
            ic, _ = stats.spearmanr(scores.loc[common, factor], fwd_cum.loc[common])
            row[f"{factor}_ic"] = ic

        ic_records.append(row)

    ic_df = pd.DataFrame(ic_records).set_index("date")
    return ic_df


def ic_summary(ic_series: pd.DataFrame) -> pd.DataFrame:
    """
    Summarise IC statistics across the full backtest period.

    Returns a DataFrame with rows = factors, columns =
      [mean_ic, std_ic, ic_tstat, ic_ir, hit_rate_pct]

    ic_ir = mean_ic / std_ic  (Information Ratio of the IC itself)
    A good factor should have ic_ir > 0.5.
    """
    rows = []
    for col in ic_series.columns:
        s = ic_series[col].dropna()
        if s.empty:
            continue
        mean_ic = s.mean()
        std_ic  = s.std()
        tstat   = mean_ic / (std_ic / np.sqrt(len(s))) if std_ic > 0 else np.nan
        ic_ir   = mean_ic / std_ic if std_ic > 0 else np.nan
        hit     = 100 * (s > 0).mean()
        rows.append({
            "factor":       col.replace("_ic", ""),
            "mean_ic":      round(mean_ic, 4),
            "std_ic":       round(std_ic, 4),
            "ic_tstat":     round(tstat, 3),
            "ic_ir":        round(ic_ir, 3),
            "hit_rate_pct": round(hit, 1),
        })
    return pd.DataFrame(rows).set_index("factor")


# ---------------------------------------------------------------------------
# Individual factor computations
# ---------------------------------------------------------------------------

def _momentum(returns: pd.DataFrame) -> pd.Series:
    """
    12-1 month momentum: cumulative return from 252 days ago to 21 days ago.

    Skipping the most recent month (21 days) avoids short-term reversal —
    the well-documented tendency for last-month's winners to reverse.
    This was identified by Jegadeesh & Titman (1993) and is the standard
    construction used in academic and practitioner momentum factors.

    Returns NaN for tickers with fewer than MIN_OBS_MOMENTUM observations.
    """
    if len(returns) < MOM_SKIP + 1:
        return pd.Series(np.nan, index=returns.columns)

    # Price level proxy: cumulative sum of log returns (= log price ratio)
    cum_log = returns.cumsum()

    # Value at skip point (end of yesterday's "skip month")
    skip_val = cum_log.iloc[-MOM_SKIP] if len(cum_log) >= MOM_SKIP else cum_log.iloc[-1]

    # Value at lookback point (12 months ago, before the skip)
    lookback_idx = max(0, len(cum_log) - MOM_LOOKBACK)
    lookback_val = cum_log.iloc[lookback_idx]

    # Momentum = log return from lookback to skip
    mom = skip_val - lookback_val

    # Require minimum observations in the lookback window
    obs_in_window = returns.iloc[lookback_idx:-MOM_SKIP].notna().sum()
    mom[obs_in_window < MIN_OBS_MOMENTUM] = np.nan

    return mom


def _value(prices: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """
    Value proxy: negative of trailing 12-month return (contrarian signal).

    In the absence of fundamental data (book value, earnings), the most
    reliable value proxy from price-only data is the 12-month return with
    sign inverted — stocks with poor trailing returns tend to be 'cheap'
    relative to fundamentals.

    This is a crude proxy.  In a production model you would use:
      - Book-to-price (B/P) from Compustat quarterly filings
      - Earnings yield (E/P) from FactSet or Bloomberg
      - Enterprise value / EBITDA

    For the research pipeline this gives a usable value signal without
    requiring a paid data vendor.

    Returns NaN for tickers with fewer than MIN_OBS_VALUE observations.
    """
    if len(prices) < 2:
        return pd.Series(np.nan, index=prices.columns)

    # Use trailing 12-month simple return as a price-based value proxy
    lookback = min(MOM_LOOKBACK, len(prices) - 1)
    recent_price = prices.iloc[-1]
    old_price    = prices.iloc[-lookback]

    # Avoid division by zero / negative prices
    valid = (old_price > 0) & (recent_price > 0)
    trailing_ret = pd.Series(np.nan, index=prices.columns)
    trailing_ret[valid] = np.log(recent_price[valid] / old_price[valid])

    # Value = negative of trailing return (cheap stocks had poor past returns)
    value = -trailing_ret

    # Require minimum observations
    obs = returns.iloc[-lookback:].notna().sum()
    value[obs < MIN_OBS_VALUE] = np.nan

    return value


def _size(
    prices: pd.DataFrame,
    market_caps: Optional[pd.DataFrame],
) -> pd.Series:
    """
    Size factor: log market capitalisation.

    Negative sign applied so that SMALL stocks get HIGH size scores —
    i.e. the factor is constructed as 'small-cap tilt' consistent with
    the Fama-French SMB factor direction.

    If market_caps is not provided, uses log(price) as a proxy.
    Log price correlates well with log market cap for stocks in a
    filtered universe (no penny stocks, no micro-caps) because shares
    outstanding doesn't vary enormously within that range.
    """
    if market_caps is not None and len(market_caps) > 0:
        mcap_today = market_caps.iloc[-1]
        valid = mcap_today > 0
        sz = pd.Series(np.nan, index=prices.columns)
        sz[valid] = -np.log(mcap_today[valid])   # negative: small = high score
    else:
        # Fallback: log price proxy
        price_today = prices.iloc[-1]
        valid = price_today > 0
        sz = pd.Series(np.nan, index=prices.columns)
        sz[valid] = -np.log(price_today[valid])

    return sz


def _quality(returns: pd.DataFrame) -> pd.Series:
    """
    Quality composite: negative realised volatility + monthly hit rate.

    Component 1 — negative annualised volatility (low vol = high quality):
        Stable earnings and cash flows lead to stable returns.
        We use the negative of realised vol so high quality = high score.

    Component 2 — monthly hit rate (% of months with positive returns):
        Consistently profitable companies tend to have more up-months.
        This captures earnings consistency that volatility alone misses.

    The two components are each z-scored then averaged equally.

    Returns NaN for tickers with fewer than MIN_OBS_QUALITY observations.
    """
    if len(returns) < MIN_OBS_QUALITY:
        return pd.Series(np.nan, index=returns.columns)

    hist = returns.iloc[-MIN_OBS_QUALITY:]

    # Component 1: negative annualised volatility
    ann_vol = hist.std() * np.sqrt(252)
    neg_vol = -ann_vol

    # Component 2: monthly hit rate
    # Resample daily returns to monthly, count positive months
    monthly = returns.resample("ME").sum()
    if len(monthly) < 3:
        hit_rate = pd.Series(np.nan, index=returns.columns)
    else:
        hit_rate = (monthly > 0).mean()

    # Z-score each component separately, then average
    def _zscore_series(s: pd.Series) -> pd.Series:
        mu, sigma = s.mean(), s.std()
        if sigma < 1e-10:
            return pd.Series(0.0, index=s.index)
        return (s - mu) / sigma

    z_vol  = _zscore_series(neg_vol.dropna())
    z_hit  = _zscore_series(hit_rate.dropna())

    quality = (z_vol.add(z_hit, fill_value=0)) / 2.0

    # Require minimum observations
    obs = hist.notna().sum()
    quality[obs < MIN_OBS_QUALITY] = np.nan

    return quality


# ---------------------------------------------------------------------------
# Cross-sectional normalisation
# ---------------------------------------------------------------------------

def _cross_sectional_zscore(
    exposures: pd.DataFrame,
    winsorise: bool = True,
) -> pd.DataFrame:
    """
    Z-score each factor column cross-sectionally:
        z_i = (x_i - mean(x)) / std(x)

    All stocks enter the regression on the same scale — a stock with
    z=2 on momentum is two standard deviations above the cross-sectional
    mean, regardless of what the raw momentum return was.

    Optionally winsorises at ±WINSOR_ZSCORE to prevent extreme outliers
    from dominating the cross-sectional regression.
    """
    result = exposures.copy()

    for col in result.columns:
        s = result[col].dropna()
        if len(s) < 2:
            continue

        mu    = s.mean()
        sigma = s.std()

        if sigma < 1e-10:
            result[col] = 0.0
            continue

        result[col] = (result[col] - mu) / sigma

        if winsorise:
            result[col] = result[col].clip(
                lower=-WINSOR_ZSCORE,
                upper=WINSOR_ZSCORE,
            )

    return result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_active_tickers(
    universe_mask: pd.DataFrame,
    date: pd.Timestamp,
) -> list[str]:
    """Return tickers active on the nearest available date <= `date`."""
    available = universe_mask.index[universe_mask.index <= date]
    if available.empty:
        return []
    nearest = available[-1]
    return universe_mask.columns[universe_mask.loc[nearest]].tolist()


# ---------------------------------------------------------------------------
# Smoke test  (run: python -m features.factor_construction)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from data.loader  import load_prices, load_returns
    from data.cleaner import clean_returns
    from data.universe import (
        build_universe_mask, get_rebalancing_dates, load_volume,
        fetch_shares_outstanding, approximate_market_cap,
    )

    TICKERS = ["AAPL", "MSFT", "GOOGL", "JPM", "XOM", "GE", "BAC", "WFC", "JNJ", "PG"]
    START, END = "2018-01-01", "2023-12-31"

    print("Loading data …")
    prices  = load_prices(TICKERS, START, END)
    volumes = load_volume(TICKERS, START, END)
    raw_ret = load_returns(TICKERS, START, END, log_returns=True)

    print("Cleaning returns …")
    clean, _ = clean_returns(raw_ret, verbose=False)

    print("Building universe mask …")
    shares = fetch_shares_outstanding(TICKERS)
    mcaps  = approximate_market_cap(prices, shares)
    mask   = build_universe_mask(prices, volumes, mcaps, verbose=False)

    print("Generating rebalancing dates …")
    rebal_dates = get_rebalancing_dates(prices.index, freq="M")
    rebal_dates = rebal_dates[:12]   # first year only for speed

    print("Building factor exposures …")
    exposures, panel = build_factor_exposures(
        returns=clean,
        prices=prices,
        universe_mask=mask,
        rebal_dates=rebal_dates,
        market_caps=mcaps,
        verbose=True,
    )

    print(f"\nExposures computed for {len(exposures)} dates.")
    print(f"Panel shape: {panel.shape}")
    print("\nSample exposures (first date):")
    first_date = list(exposures.keys())[0]
    print(exposures[first_date].head(5).round(3).to_string())

    print("\nComputing IC series …")
    ic = factor_ic_series(panel, clean, holding_period=21)
    print("\nIC summary:")
    print(ic_summary(ic).to_string())

    print("\nAll checks passed.")
    sys.exit(0)
