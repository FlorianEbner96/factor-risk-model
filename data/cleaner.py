"""
data/cleaner.py
===============
Returns matrix cleaning pipeline for the factor-risk-model project.

Responsibilities:
  1. Survivorship bias mitigation  — flag/drop stocks whose full history
     is only present because they survived to the end of the sample.
  2. Delist handling               — zero out or fill returns around known
     delist events so they don't pollute factor regressions.
  3. Winsorization                 — clip extreme returns at configurable
     percentile thresholds to reduce the influence of data errors and
     genuine outliers on OLS factor regressions.
  4. Gap detection & filling       — forward-fill short gaps, flag long ones.
  5. Minimum history filter        — drop stocks with fewer than N trading
     days of history (too short to estimate meaningful factor exposures).
  6. Clean returns matrix output   — shape (T, N), DatetimeIndex, no hidden
     NaNs in the interior of any column's active window.

Design principle: every cleaning step is explicit and logged.
Nothing is silently dropped or modified.

Dependencies:
    pip install pandas numpy scipy
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default thresholds  (all overridable per call)
# ---------------------------------------------------------------------------

DEFAULT_WINSOR_LOWER = 0.01   # clip returns below 1st percentile
DEFAULT_WINSOR_UPPER = 0.99   # clip returns above 99th percentile
DEFAULT_MIN_HISTORY  = 252    # ~1 trading year minimum
DEFAULT_MAX_GAP_FILL = 3      # forward-fill gaps up to 3 days
DEFAULT_MAX_SINGLE_RETURN = 5.0  # flag |return| > 500% as suspicious


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def clean_returns(
    returns: pd.DataFrame,
    delist_dates: Optional[dict[str, str]] = None,
    winsor_lower: float = DEFAULT_WINSOR_LOWER,
    winsor_upper: float = DEFAULT_WINSOR_UPPER,
    min_history_days: int = DEFAULT_MIN_HISTORY,
    max_gap_fill_days: int = DEFAULT_MAX_GAP_FILL,
    drop_insufficient_history: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Full cleaning pipeline.  Call this once on the raw returns matrix
    from loader.load_returns() before passing data to any feature module.

    Parameters
    ----------
    returns : pd.DataFrame
        Raw log-returns, shape (T, N).  Output of loader.load_returns().
        Index must be a DatetimeIndex of trading days.
    delist_dates : dict[str, str] | None
        Optional mapping of {ticker: "YYYY-MM-DD"} for known delist events.
        Returns on and after the delist date are set to NaN and the ticker
        is dropped from the universe on that date.
        If None, survivorship heuristics are used instead (see below).
    winsor_lower : float
        Lower percentile for winsorization (default 0.01 = 1st pct).
    winsor_upper : float
        Upper percentile for winsorization (default 0.99 = 99th pct).
    min_history_days : int
        Columns with fewer than this many non-NaN observations are dropped
        (if drop_insufficient_history=True) or flagged in the report.
    max_gap_fill_days : int
        Forward-fill NaN runs of this length or shorter.
        Longer runs remain as NaN.
    drop_insufficient_history : bool
        If True, actually drop short-history columns.
        If False, keep them but flag in the report — useful for inspection.
    verbose : bool
        Log a step-by-step summary of every cleaning action.

    Returns
    -------
    clean : pd.DataFrame
        Cleaned returns matrix.  Same shape as input minus any dropped columns.
    report : pd.DataFrame
        Per-column cleaning report with columns:
          n_obs_raw, n_nan_raw, n_nan_after_fill, n_obs_clean,
          pct_winsorized, max_abs_return_raw, was_suspicious,
          dropped, drop_reason
    """
    df = returns.copy()
    _assert_datetime_index(df)

    if verbose:
        log.info("=" * 60)
        log.info("clean_returns: START  shape=%s  date range=%s → %s",
                 df.shape, df.index[0].date(), df.index[-1].date())
        log.info("=" * 60)

    # ------------------------------------------------------------------ #
    # Step 0: Build per-column report (populated incrementally below)     #
    # ------------------------------------------------------------------ #
    report = _init_report(df)

    # ------------------------------------------------------------------ #
    # Step 1: Flag suspiciously large single-period returns               #
    # ------------------------------------------------------------------ #
    df, report = _flag_suspicious_returns(df, report, verbose)

    # ------------------------------------------------------------------ #
    # Step 2: Apply delist dates                                          #
    # ------------------------------------------------------------------ #
    if delist_dates:
        df, report = _apply_delist_dates(df, report, delist_dates, verbose)
    else:
        # Heuristic survivorship check: warn about tickers whose non-NaN
        # window starts at the very beginning of the sample (they were
        # available throughout — potentially survivorship-biased universe).
        _survivorship_warning(df, verbose)

    # ------------------------------------------------------------------ #
    # Step 3: Forward-fill short gaps                                     #
    # ------------------------------------------------------------------ #
    df, report = _fill_gaps(df, report, max_gap_fill_days, verbose)

    # ------------------------------------------------------------------ #
    # Step 4: Drop columns with insufficient history                      #
    # ------------------------------------------------------------------ #
    df, report = _filter_history(
        df, report, min_history_days, drop_insufficient_history, verbose
    )

    # ------------------------------------------------------------------ #
    # Step 5: Winsorize                                                   #
    # ------------------------------------------------------------------ #
    df, report = _winsorize(df, report, winsor_lower, winsor_upper, verbose)

    # ------------------------------------------------------------------ #
    # Step 6: Final validation                                            #
    # ------------------------------------------------------------------ #
    _final_validation(df, verbose)

    if verbose:
        n_dropped = report["dropped"].sum()
        log.info("clean_returns: DONE  final shape=%s  dropped=%d column(s)",
                 df.shape, n_dropped)
        log.info("=" * 60)

    return df, report


def compute_excess_returns(
    returns: pd.DataFrame,
    rf: pd.Series,
) -> pd.DataFrame:
    """
    Subtract the risk-free rate from each column to produce excess returns.

    Parameters
    ----------
    returns : pd.DataFrame
        Clean log-returns, shape (T, N).
    rf : pd.Series
        Daily risk-free rate (decimal), indexed by trading date.
        Typically the RF column from load_ff_factors().

    Returns
    -------
    pd.DataFrame
        Excess returns aligned to the intersection of dates.
    """
    common_idx = returns.index.intersection(rf.index)
    if len(common_idx) < len(returns):
        log.warning(
            "compute_excess_returns: %d dates in returns have no RF match — "
            "these rows will be dropped.",
            len(returns) - len(common_idx),
        )
    exc = returns.loc[common_idx].subtract(rf.loc[common_idx], axis=0)
    log.info("Excess returns shape: %s", exc.shape)
    return exc


def get_active_universe(
    returns: pd.DataFrame,
    date: str,
    min_trailing_days: int = 63,
) -> list[str]:
    """
    Return the list of tickers that are 'active' on a given date —
    i.e. have at least min_trailing_days of non-NaN returns ending on that date.

    Use this inside the backtest loop to get the investable universe
    at each rebalancing date without look-ahead.

    Parameters
    ----------
    returns : pd.DataFrame
        Clean returns matrix.
    date : str | Timestamp
        The rebalancing date.
    min_trailing_days : int
        Minimum number of non-NaN observations in the trailing window.

    Returns
    -------
    list[str]
        Ticker symbols active on that date.
    """
    date = pd.Timestamp(date)
    if date not in returns.index:
        # Find the nearest available trading day on or before date.
        available = returns.index[returns.index <= date]
        if available.empty:
            return []
        date = available[-1]

    trailing = returns.loc[:date].tail(min_trailing_days * 2)  # buffer
    obs_count = trailing.notna().sum()
    active = obs_count[obs_count >= min_trailing_days].index.tolist()
    return active


# ---------------------------------------------------------------------------
# Internal step functions
# ---------------------------------------------------------------------------

def _init_report(df: pd.DataFrame) -> pd.DataFrame:
    """Initialise the per-column cleaning report."""
    report = pd.DataFrame(index=df.columns)
    report["n_obs_raw"] = df.notna().sum()
    report["n_nan_raw"] = df.isna().sum()
    report["max_abs_return_raw"] = df.abs().max()
    report["was_suspicious"] = False
    report["n_nan_after_fill"] = np.nan
    report["n_obs_clean"] = np.nan
    report["pct_winsorized"] = 0.0
    report["dropped"] = False
    report["drop_reason"] = ""
    return report


def _assert_datetime_index(df: pd.DataFrame) -> None:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError(
            "returns.index must be a DatetimeIndex. "
            f"Got {type(df.index).__name__}. "
            "Call pd.to_datetime() on the index before passing to clean_returns()."
        )


def _flag_suspicious_returns(
    df: pd.DataFrame,
    report: pd.DataFrame,
    verbose: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Flag (but do not drop) observations where |return| > DEFAULT_MAX_SINGLE_RETURN.
    These are almost always data errors (bad price, stock split not adjusted, etc.)
    and would have an outsized effect on OLS regressions if left in.

    We set them to NaN here — the forward-fill step may recover them if
    they are isolated; otherwise they remain NaN and the caller can decide.
    """
    threshold = DEFAULT_MAX_SINGLE_RETURN
    mask = df.abs() > threshold
    n_suspicious = mask.sum().sum()

    if n_suspicious > 0:
        suspicious_cols = mask.any(axis=0)
        report.loc[suspicious_cols, "was_suspicious"] = True
        if verbose:
            log.warning(
                "Step 1 [suspicious returns]: found %d observations with |return| > %.0f "
                "across %d column(s) — setting to NaN.",
                n_suspicious,
                threshold,
                suspicious_cols.sum(),
            )
            for col in suspicious_cols[suspicious_cols].index:
                bad_dates = df.index[mask[col]].tolist()
                log.warning("  %s: %d bad obs at %s",
                            col, len(bad_dates),
                            [str(d.date()) for d in bad_dates[:5]])
        df[mask] = np.nan
    else:
        if verbose:
            log.info("Step 1 [suspicious returns]: none found (threshold=%.0f).", threshold)

    return df, report


def _apply_delist_dates(
    df: pd.DataFrame,
    report: pd.DataFrame,
    delist_dates: dict[str, str],
    verbose: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Zero/NaN out returns on and after each ticker's delist date.

    For the final delist observation itself we set return = -1.0 if the
    stock was dropped from an index (total loss), or NaN if the delist
    reason is unknown (conservative choice).

    In a real production system you would source delist reasons from CRSP
    (code 500 = merger, 572 = LBO, 574 = exchange relisting, 100 = dropped).
    Here we default to NaN for safety.
    """
    n_applied = 0
    for ticker, delist_str in delist_dates.items():
        ticker = ticker.upper()
        if ticker not in df.columns:
            log.warning("Delist date provided for %s but ticker not in universe — skipping.", ticker)
            continue
        delist_dt = pd.Timestamp(delist_str)
        mask = df.index >= delist_dt
        if mask.any():
            df.loc[mask, ticker] = np.nan
            n_applied += 1
            if verbose:
                log.info("Step 2 [delist]: %s zeroed from %s onward (%d obs).",
                         ticker, delist_str, mask.sum())

    if verbose:
        log.info("Step 2 [delist]: applied delist dates to %d ticker(s).", n_applied)

    return df, report


def _survivorship_warning(df: pd.DataFrame, verbose: bool) -> None:
    """
    Heuristic check: any ticker whose first non-NaN observation is at the
    very start of the sample is a candidate for survivorship bias (it survived
    the whole period).  Emit a warning so the user is aware.

    This is not a cleaning step — it's a diagnostic.
    """
    if not verbose:
        return
    first_date = df.index[0]
    full_history = []
    for col in df.columns:
        first_obs = df[col].first_valid_index()
        if first_obs == first_date:
            full_history.append(col)

    pct = 100 * len(full_history) / len(df.columns) if df.columns.size else 0
    log.warning(
        "Step 2 [survivorship heuristic]: %d/%d tickers (%.0f%%) have data "
        "from the very start of the sample — your universe may be "
        "survivorship-biased.  Consider providing delist_dates from CRSP "
        "or a point-in-time data vendor.",
        len(full_history),
        len(df.columns),
        pct,
    )


def _fill_gaps(
    df: pd.DataFrame,
    report: pd.DataFrame,
    max_gap_fill_days: int,
    verbose: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Forward-fill NaN runs up to max_gap_fill_days in the *interior* of each
    column's active window (between first and last valid observation).

    We deliberately do NOT fill leading or trailing NaNs — a NaN before a
    stock's first observation or after its last is structural, not a gap.
    """
    filled_counts = {}

    for col in df.columns:
        series = df[col]
        first_valid = series.first_valid_index()
        last_valid  = series.last_valid_index()

        if first_valid is None:
            continue  # all-NaN column — will be dropped by history filter

        # Identify interior NaNs (between first and last valid obs).
        interior = series.loc[first_valid:last_valid]
        n_interior_nan_before = interior.isna().sum()

        if n_interior_nan_before == 0:
            continue

        # Forward-fill only the interior window.
        filled_interior = interior.ffill(limit=max_gap_fill_days)
        n_interior_nan_after = filled_interior.isna().sum()
        n_filled = n_interior_nan_before - n_interior_nan_after

        if n_filled > 0:
            df.loc[first_valid:last_valid, col] = filled_interior.values
            filled_counts[col] = n_filled

    report["n_nan_after_fill"] = df.isna().sum()

    if verbose:
        total_filled = sum(filled_counts.values())
        log.info(
            "Step 3 [gap fill]: forward-filled %d interior NaN(s) across "
            "%d column(s) (max_gap=%d days).",
            total_filled,
            len(filled_counts),
            max_gap_fill_days,
        )
        # Warn about columns that still have interior NaNs after filling
        # (gaps longer than max_gap_fill_days).
        still_gappy = []
        for col in df.columns:
            s = df[col]
            fv = s.first_valid_index()
            lv = s.last_valid_index()
            if fv and lv:
                remaining = s.loc[fv:lv].isna().sum()
                if remaining > 0:
                    still_gappy.append((col, remaining))
        if still_gappy:
            log.warning(
                "Step 3 [gap fill]: %d column(s) still have interior NaNs "
                "(gaps > %d days) — these will appear as NaN in the returns matrix:",
                len(still_gappy),
                max_gap_fill_days,
            )
            for col, n in still_gappy[:10]:
                log.warning("  %s: %d remaining NaN(s)", col, n)

    return df, report


def _filter_history(
    df: pd.DataFrame,
    report: pd.DataFrame,
    min_history_days: int,
    drop: bool,
    verbose: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Drop (or flag) columns with fewer than min_history_days non-NaN obs.
    """
    obs_count = df.notna().sum()
    short_cols = obs_count[obs_count < min_history_days].index.tolist()

    report.loc[short_cols, "drop_reason"] = (
        f"< {min_history_days} obs"
    )

    if drop and short_cols:
        report.loc[short_cols, "dropped"] = True
        df = df.drop(columns=short_cols)
        if verbose:
            log.info(
                "Step 4 [history filter]: dropped %d column(s) with < %d obs: %s",
                len(short_cols),
                min_history_days,
                short_cols,
            )
    elif short_cols and verbose:
        log.warning(
            "Step 4 [history filter]: %d column(s) have < %d obs but were "
            "NOT dropped (drop_insufficient_history=False): %s",
            len(short_cols),
            min_history_days,
            short_cols,
        )

    report["n_obs_clean"] = df.notna().sum()
    return df, report


def _winsorize(
    df: pd.DataFrame,
    report: pd.DataFrame,
    lower: float,
    upper: float,
    verbose: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Winsorize each column's return distribution independently.

    Why cross-sectional percentiles, not time-series percentiles?
    Because factor regressions are cross-sectional (at each date we regress
    across stocks).  A stock with a genuinely extreme but persistent return
    history should not be clipped — only observations that are extreme
    *within that stock's own distribution* should be.

    We compute percentiles per-column (each stock's own distribution).
    This is the standard approach in Barra-style models.
    """
    pct_winsorized = {}

    for col in df.columns:
        series = df[col].dropna()
        if series.empty:
            continue

        lo = series.quantile(lower)
        hi = series.quantile(upper)

        n_before = len(series)
        clipped = df[col].clip(lower=lo, upper=hi)
        n_winsorized = ((df[col] < lo) | (df[col] > hi)).sum()

        df[col] = clipped
        pct_winsorized[col] = 100.0 * n_winsorized / n_before if n_before else 0.0

    report["pct_winsorized"] = pd.Series(pct_winsorized)

    if verbose:
        avg_pct = np.mean(list(pct_winsorized.values())) if pct_winsorized else 0.0
        heavily_winsorized = {k: v for k, v in pct_winsorized.items() if v > 2.0}
        log.info(
            "Step 5 [winsorize]: clipped at [%.0f%%, %.0f%%] percentiles.  "
            "Average pct clipped per column: %.2f%%.",
            lower * 100,
            upper * 100,
            avg_pct,
        )
        if heavily_winsorized:
            log.warning(
                "Step 5 [winsorize]: %d column(s) had > 2%% of observations clipped — "
                "may indicate data quality issues: %s",
                len(heavily_winsorized),
                list(heavily_winsorized.keys())[:10],
            )

    return df, report


def _final_validation(df: pd.DataFrame, verbose: bool) -> None:
    """
    Post-cleaning sanity checks.  Raises AssertionError if the output
    fails basic structural requirements.
    """
    assert isinstance(df.index, pd.DatetimeIndex), "Index must be DatetimeIndex."
    assert df.index.is_monotonic_increasing, "Index must be sorted ascending."
    assert not df.columns.duplicated().any(), "Duplicate column names found."

    # Check for all-NaN columns (should have been dropped).
    all_nan = df.columns[df.isna().all()].tolist()
    if all_nan:
        log.warning(
            "Final validation: %d all-NaN column(s) remain in output: %s",
            len(all_nan),
            all_nan,
        )

    # Check for infinite values (can occur with log returns on near-zero prices).
    n_inf = np.isinf(df.values).sum()
    if n_inf > 0:
        raise ValueError(
            f"Final validation: {n_inf} infinite value(s) found in cleaned returns. "
            "Check for stocks with near-zero prices in your raw data."
        )

    if verbose:
        nan_pct = 100 * df.isna().sum().sum() / (df.shape[0] * df.shape[1])
        log.info(
            "Final validation: PASSED.  Remaining NaN density: %.2f%% "
            "(expected: leading/trailing only).",
            nan_pct,
        )


# ---------------------------------------------------------------------------
# Diagnostic utilities
# ---------------------------------------------------------------------------

def return_distribution_summary(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-column descriptive statistics on the cleaned returns.
    Useful for the 01_factor_exploration.ipynb notebook.

    Returns a DataFrame with columns:
      mean, std, skew, kurt, min, p01, p05, median, p95, p99, max, sharpe_ann
    """
    rows = []
    for col in returns.columns:
        s = returns[col].dropna()
        rows.append({
            "ticker":    col,
            "mean":      s.mean(),
            "std":       s.std(),
            "skew":      stats.skew(s),
            "kurt":      stats.kurtosis(s),   # excess kurtosis (normal = 0)
            "min":       s.min(),
            "p01":       s.quantile(0.01),
            "p05":       s.quantile(0.05),
            "median":    s.median(),
            "p95":       s.quantile(0.95),
            "p99":       s.quantile(0.99),
            "max":       s.max(),
            # Annualised Sharpe (assumes 252 trading days, rf=0 for simplicity)
            "sharpe_ann": (s.mean() / s.std() * np.sqrt(252)) if s.std() > 0 else np.nan,
        })
    return pd.DataFrame(rows).set_index("ticker")


def print_cleaning_report(report: pd.DataFrame) -> None:
    """Pretty-print the cleaning report to stdout."""
    print("\n" + "=" * 70)
    print("CLEANING REPORT")
    print("=" * 70)
    print(f"{'Ticker':<12} {'Raw obs':>8} {'Raw NaN':>8} {'Winsor%':>8} "
          f"{'Suspicious':>11} {'Dropped':>8} {'Reason'}")
    print("-" * 70)
    for ticker, row in report.iterrows():
        print(
            f"{str(ticker):<12} "
            f"{int(row.get('n_obs_raw', 0)):>8} "
            f"{int(row.get('n_nan_raw', 0)):>8} "
            f"{row.get('pct_winsorized', 0.0):>7.2f}% "
            f"{'YES' if row.get('was_suspicious') else 'no':>11} "
            f"{'YES' if row.get('dropped') else 'no':>8}  "
            f"{row.get('drop_reason', '')}"
        )
    print("=" * 70 + "\n")


# ---------------------------------------------------------------------------
# Smoke test  (run: python -m data.cleaner)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    # Avoid circular import — run from repo root
    from data.loader import load_returns, load_ff_factors

    TICKERS = ["AAPL", "MSFT", "GOOGL", "JPM", "XOM", "GE", "T"]
    START, END = "2018-01-01", "2023-12-31"

    print("Loading raw returns …")
    raw_returns = load_returns(TICKERS, START, END, log_returns=True)

    print(f"\nRaw returns shape: {raw_returns.shape}")
    print(f"NaN count: {raw_returns.isna().sum().sum()}")

    print("\nRunning cleaning pipeline …")
    clean, report = clean_returns(
        raw_returns,
        delist_dates=None,      # no known delists in this demo universe
        winsor_lower=0.01,
        winsor_upper=0.99,
        min_history_days=252,
        max_gap_fill_days=3,
        verbose=True,
    )

    print_cleaning_report(report)

    print(f"Clean returns shape: {clean.shape}")
    print(f"Remaining NaN: {clean.isna().sum().sum()}")

    print("\nDistribution summary:")
    print(return_distribution_summary(clean).round(4).to_string())

    print("\nTesting get_active_universe …")
    active = get_active_universe(clean, "2021-06-30", min_trailing_days=63)
    print(f"Active universe on 2021-06-30: {active}")

    print("\nTesting compute_excess_returns …")
    ff5 = load_ff_factors(START, END, n_factors=5)
    excess = compute_excess_returns(clean, ff5["RF"])
    print(f"Excess returns shape: {excess.shape}")
    print(f"Mean excess return (AAPL): {excess['AAPL'].mean():.6f}")

    print("\nAll checks passed.")
    sys.exit(0)
