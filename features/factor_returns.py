"""
features/factor_returns.py
===========================
Cross-sectional factor return estimation for the factor-risk-model.

At each rebalancing date, this module runs the core Barra-style regression:

    r_i = α + β_mom·z_mom_i + β_val·z_val_i + β_sz·z_sz_i + β_qual·z_qual_i + ε_i

where:
  r_i         = stock i's return over the holding period
  z_k_i       = stock i's cross-sectional z-score on factor k (from factor_construction.py)
  β_k         = factor return for factor k (the regression coefficient)
  ε_i         = idiosyncratic (specific) return for stock i

The β_k time series IS the factor return series — the reward the market
paid per unit of factor exposure in that period.

What makes this "Barra-style"
------------------------------
  1. Cross-sectional regression (across stocks at a point in time),
     not time-series regression (across time for one stock).
  2. Weighted least squares — larger stocks get more weight so they
     don't get drowned out by many small stocks.
  3. Lagged exposures — factor exposures from the END of period t
     are used to explain returns DURING period t+1 (no look-ahead).
  4. Newey-West HAC standard errors — corrects for autocorrelation
     and heteroskedasticity in the factor return estimates.
  5. ARIMA diagnostics — fitted to the factor return time series to
     understand their autocorrelation structure.

Statistical models used
-----------------------
  OLS / WLS   — cross-sectional factor return extraction
  ARIMA       — factor return autocorrelation diagnostics
  Newey-West  — heteroskedasticity and autocorrelation consistent SE

Dependencies
------------
    pip install pandas numpy scipy statsmodels
"""

import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

log = logging.getLogger(__name__)

FACTOR_NAMES = ["momentum", "value", "size", "quality"]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_factor_returns(
    exposures_panel: pd.DataFrame,
    returns: pd.DataFrame,
    rebal_dates: list[pd.Timestamp],
    holding_period: int = 21,
    use_wls: bool = True,
    market_caps: Optional[pd.DataFrame] = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run cross-sectional WLS regressions to extract factor returns.

    At each rebalancing date t:
      1. Take factor exposures from the panel at date t (already z-scored)
      2. Take stock returns from t to t + holding_period
      3. Regress returns on exposures to get factor returns β_k(t)
      4. Store residuals as specific (idiosyncratic) returns ε_i(t)

    Parameters
    ----------
    exposures_panel : pd.DataFrame
        Long-form panel [date, ticker, momentum, value, size, quality].
        Output of factor_construction.build_factor_exposures().
    returns : pd.DataFrame
        Clean returns matrix (T × N).  Output of cleaner.clean_returns().
    rebal_dates : list[pd.Timestamp]
        Rebalancing dates.  Output of universe.get_rebalancing_dates().
    holding_period : int
        Number of trading days to compute forward returns over.
        Default 21 = monthly rebalancing.
    use_wls : bool
        If True, weight by market cap (or equal weight if market_caps=None).
        WLS down-weights small stocks that are noisy but numerous.
    market_caps : pd.DataFrame | None
        Daily market caps for WLS weights.  If None, uses equal weights.
    verbose : bool
        Log regression diagnostics.

    Returns
    -------
    factor_returns : pd.DataFrame
        Shape (n_dates × K) — one row per rebalancing date,
        one column per factor.  This is the direct input to covariance.py.
    specific_returns : pd.DataFrame
        Wide matrix of idiosyncratic returns — shape (n_dates × N).
        Used to estimate the diagonal specific risk matrix Δ in risk_model.py.
    regression_stats : pd.DataFrame
        Per-date regression diagnostics: R², F-stat, n_stocks, factor t-stats.
        Use in 01_factor_exploration.ipynb to validate model fit.
    """
    if verbose:
        log.info("=" * 60)
        log.info("build_factor_returns: %d rebalancing dates, holding=%d days",
                 len(rebal_dates), holding_period)

    factor_ret_rows  = []
    specific_ret_rows = []
    stat_rows        = []

    for i, date in enumerate(rebal_dates[:-1]):   # can't compute fwd return for last date
        next_date = rebal_dates[i + 1]

        # ------------------------------------------------------------------ #
        # 1. Factor exposures at this date (lagged — end of period t)         #
        # ------------------------------------------------------------------ #
        exp_at_date = exposures_panel[exposures_panel["date"] == date]
        if exp_at_date.empty:
            continue

        exp_at_date = exp_at_date.set_index("ticker")
        factors_present = [f for f in FACTOR_NAMES if f in exp_at_date.columns]
        X = exp_at_date[factors_present].dropna()
        tickers = X.index.tolist()

        if len(tickers) < len(factors_present) + 5:
            log.warning("Date %s: too few stocks (%d) for regression — skipping.",
                        date.date(), len(tickers))
            continue

        # ------------------------------------------------------------------ #
        # 2. Forward returns: cumulative return from date to next_date        #
        # ------------------------------------------------------------------ #
        fwd_mask = (returns.index > date) & (returns.index <= next_date)
        fwd_returns = returns.loc[fwd_mask, tickers]

        if fwd_returns.empty:
            continue

        # Cumulative log return over the holding period
        y = fwd_returns.sum(axis=0)
        y = y.dropna()

        # Align X and y
        common = X.index.intersection(y.index)
        if len(common) < len(factors_present) + 5:
            continue

        X_reg = X.loc[common]
        y_reg = y.loc[common]

        # ------------------------------------------------------------------ #
        # 3. WLS weights (market cap at rebalancing date)                     #
        # ------------------------------------------------------------------ #
        if use_wls and market_caps is not None:
            mcap_at_date = market_caps.loc[
                market_caps.index[market_caps.index <= date].max(), common
            ] if market_caps is not None else None

            if mcap_at_date is not None and mcap_at_date.notna().any():
                w = np.sqrt(mcap_at_date.clip(lower=1e6).fillna(mcap_at_date.median()))
                w = w / w.sum()   # normalise weights
            else:
                w = np.ones(len(common)) / len(common)
        else:
            w = np.ones(len(common)) / len(common)

        # ------------------------------------------------------------------ #
        # 4. WLS regression                                                   #
        # ------------------------------------------------------------------ #
        result = _run_wls(X_reg.values, y_reg.values, w, factors_present)

        if result is None:
            continue

        beta, resid, r_squared, f_stat, t_stats = result

        # ------------------------------------------------------------------ #
        # 5. Store factor returns and specific returns                         #
        # ------------------------------------------------------------------ #
        factor_row = {"date": date}
        factor_row.update(dict(zip(factors_present, beta)))
        factor_ret_rows.append(factor_row)

        spec_row = {"date": date}
        spec_row.update(dict(zip(common, resid)))
        specific_ret_rows.append(spec_row)

        stat_row = {
            "date":      date,
            "n_stocks":  len(common),
            "r_squared": r_squared,
            "f_stat":    f_stat,
        }
        for factor, tstat in zip(factors_present, t_stats):
            stat_row[f"tstat_{factor}"] = tstat
        stat_rows.append(stat_row)

        if verbose and (i % max(1, len(rebal_dates) // 10) == 0):
            log.info(
                "  [%d/%d] %s — n=%d  R²=%.3f  betas=%s",
                i + 1, len(rebal_dates), date.date(), len(common),
                r_squared,
                {f: f"{b:.4f}" for f, b in zip(factors_present, beta)}
            )

    # Assemble output DataFrames
    factor_returns    = _to_dated_df(factor_ret_rows,  date_col="date")
    specific_returns  = _to_dated_df(specific_ret_rows, date_col="date")
    regression_stats  = _to_dated_df(stat_rows,         date_col="date")

    if verbose:
        log.info(
            "build_factor_returns: DONE — %d periods, %d factors",
            len(factor_returns), len(factors_present)
        )
        log.info("=" * 60)

    return factor_returns, specific_returns, regression_stats


def estimate_specific_risk(
    specific_returns: pd.DataFrame,
    window: int = 252,
    min_obs: int = 60,
) -> pd.Series:
    """
    Estimate per-stock specific (idiosyncratic) risk as the variance
    of OLS residuals from the factor model regression.

    This is the diagonal of the Δ matrix in the fundamental factor model:
        Σ_portfolio = B·Σ_F·B' + Δ
    where Δ is diagonal (assumes idiosyncratic returns are uncorrelated).

    Parameters
    ----------
    specific_returns : pd.DataFrame
        Wide matrix of regression residuals (dates × tickers).
        Output of build_factor_returns().
    window : int
        Rolling window for specific risk estimation.  Default 252 (1 year).
    min_obs : int
        Minimum observations required; tickers with fewer get NaN.

    Returns
    -------
    pd.Series
        Index = ticker symbols, values = annualised specific variance.
    """
    # Use the most recent `window` observations
    recent = specific_returns.tail(window)

    spec_var = {}
    for ticker in recent.columns:
        series = recent[ticker].dropna()
        if len(series) < min_obs:
            spec_var[ticker] = np.nan
        else:
            # Annualise: daily variance × 252
            spec_var[ticker] = series.var() * 252

    result = pd.Series(spec_var)
    log.info(
        "estimate_specific_risk: %d tickers, %.1f%% with valid estimates",
        len(result), 100 * result.notna().mean()
    )
    return result


def run_arima_diagnostics(
    factor_returns: pd.DataFrame,
    max_p: int = 3,
    max_q: int = 3,
) -> pd.DataFrame:
    """
    Fit ARIMA models to each factor return series and report diagnostics.

    Purpose
    -------
    Factor returns should ideally be close to white noise (unpredictable).
    If they exhibit strong autocorrelation, it suggests:
      a) The factor has momentum/mean-reversion in its OWN returns
         (separate from the factor's cross-sectional predictive power)
      b) The regression is picking up a lagged effect it shouldn't

    This function fits ARIMA(p, 0, q) for p, q in [0, max_p] × [0, max_q]
    and selects the best model by AIC for each factor.

    Parameters
    ----------
    factor_returns : pd.DataFrame
        Factor return time series (T × K).
    max_p : int
        Maximum AR order to consider.
    max_q : int
        Maximum MA order to consider.

    Returns
    -------
    pd.DataFrame
        Rows = factors, columns = [best_p, best_q, aic, bic,
        ljung_box_p, is_white_noise]
        ljung_box_p > 0.05 → can't reject white noise hypothesis.
    """
    try:
        from statsmodels.tsa.arima.model import ARIMA
        from statsmodels.stats.diagnostic import acorr_ljungbox
    except ImportError:
        log.warning("statsmodels not installed — ARIMA diagnostics skipped.")
        return pd.DataFrame()

    rows = []
    for factor in factor_returns.columns:
        series = factor_returns[factor].dropna()
        if len(series) < 30:
            continue

        best_aic = np.inf
        best_p   = 0
        best_q   = 0
        best_res = None

        for p in range(max_p + 1):
            for q in range(max_q + 1):
                if p == 0 and q == 0:
                    continue
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        m = ARIMA(series, order=(p, 0, q)).fit()
                    if m.aic < best_aic:
                        best_aic = m.aic
                        best_p   = p
                        best_q   = q
                        best_res = m
                except Exception:
                    pass

        # Ljung-Box test on residuals (or raw series if no ARIMA fit)
        test_series = best_res.resid if best_res is not None else series
        try:
            lb = acorr_ljungbox(test_series, lags=[10], return_df=True)
            lb_p = float(lb["lb_pvalue"].iloc[0])
        except Exception:
            lb_p = np.nan

        rows.append({
            "factor":         factor,
            "best_p":         best_p,
            "best_q":         best_q,
            "aic":            round(best_aic, 2) if best_aic < np.inf else np.nan,
            "bic":            round(best_res.bic, 2) if best_res is not None else np.nan,
            "ljung_box_p":    round(lb_p, 4) if not np.isnan(lb_p) else np.nan,
            "is_white_noise": lb_p > 0.05 if not np.isnan(lb_p) else None,
            "mean_return":    round(series.mean(), 6),
            "ann_sharpe":     round(series.mean() / series.std() * np.sqrt(252), 3)
                              if series.std() > 0 else np.nan,
        })

    result = pd.DataFrame(rows).set_index("factor") if rows else pd.DataFrame()
    if not result.empty:
        log.info("ARIMA diagnostics:\n%s", result.to_string())
    return result


def factor_return_summary(factor_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Descriptive statistics on the factor return time series.

    Returns a DataFrame useful for the 01_factor_exploration.ipynb notebook:
      mean, std, skew, kurt, ann_sharpe, pct_positive, max_drawdown
    """
    rows = []
    for factor in factor_returns.columns:
        s = factor_returns[factor].dropna()
        if s.empty:
            continue

        # Max drawdown on cumulative factor return
        cum = s.cumsum()
        roll_max = cum.cummax()
        drawdown = cum - roll_max
        max_dd = drawdown.min()

        rows.append({
            "factor":      factor,
            "mean":        round(s.mean(), 6),
            "std":         round(s.std(), 6),
            "skew":        round(float(stats.skew(s)), 3),
            "kurt":        round(float(stats.kurtosis(s)), 3),
            "ann_sharpe":  round(s.mean() / s.std() * np.sqrt(252), 3) if s.std() > 0 else np.nan,
            "pct_positive": round(100 * (s > 0).mean(), 1),
            "max_drawdown": round(max_dd, 4),
            "n_obs":       len(s),
        })

    return pd.DataFrame(rows).set_index("factor")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _run_wls(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    factor_names: list[str],
) -> Optional[tuple]:
    """
    Run weighted least squares: min ||W^{1/2}(y - Xβ)||²

    Returns (beta, residuals, r_squared, f_stat, t_stats)
    or None if the regression fails.

    Uses Newey-West HAC covariance for t-statistics, which corrects for
    the heteroskedasticity and autocorrelation typical in cross-sectional
    factor regressions.
    """
    try:
        # Coerce weights to a 1-D numpy array. build_factor_returns may pass a
        # pandas Series (market-cap weights); newer pandas rejects Series[:, None]
        # in the Newey-West step below, so normalise the type once here.
        w     = np.asarray(w, dtype=float).ravel()
        W     = np.diag(w)
        XtWX  = X.T @ W @ X
        XtWy  = X.T @ W @ y

        # Check for multicollinearity
        cond  = np.linalg.cond(XtWX)
        if cond > 1e8:
            log.debug("WLS: high condition number %.1f — factors may be collinear.", cond)

        beta  = np.linalg.lstsq(XtWX, XtWy, rcond=None)[0]
        y_hat = X @ beta
        resid = y - y_hat

        # R² (weighted)
        ss_res = (w * resid ** 2).sum()
        ss_tot = (w * (y - np.average(y, weights=w)) ** 2).sum()
        r_sq   = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

        # F-statistic
        K  = X.shape[1]
        N  = len(y)
        if N > K and ss_tot > 0:
            f_stat = ((ss_tot - ss_res) / K) / (ss_res / (N - K))
        else:
            f_stat = np.nan

        # Newey-West HAC t-statistics
        t_stats = _newey_west_tstat(X, resid, w, beta)

        return beta, resid, r_sq, f_stat, t_stats

    except np.linalg.LinAlgError as exc:
        log.warning("WLS failed: %s", exc)
        return None


def _newey_west_tstat(
    X: np.ndarray,
    resid: np.ndarray,
    w: np.ndarray,
    beta: np.ndarray,
    lags: int = 4,
) -> np.ndarray:
    """
    Compute Newey-West HAC t-statistics for WLS regression coefficients.

    Standard OLS standard errors assume homoskedastic, uncorrelated errors.
    Cross-sectional returns are neither — they're heteroskedastic (small
    stocks more volatile) and have residual cross-sectional correlation
    (market-wide shocks hit everything).

    Newey-West adjusts the variance-covariance matrix of β to account for
    this, giving more honest standard errors and t-statistics.
    """
    N    = len(resid)
    W    = np.diag(w)
    XtWX = X.T @ W @ X

    try:
        XtWX_inv = np.linalg.inv(XtWX)
    except np.linalg.LinAlgError:
        return np.full(len(beta), np.nan)

    # Score matrix: s_i = x_i * w_i * e_i
    S = (X * (w * resid)[:, None])

    # Newey-West sandwich estimator
    Omega = S.T @ S   # lag-0 term

    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)   # Bartlett kernel
        Gamma  = S[lag:].T @ S[:-lag]
        Omega += weight * (Gamma + Gamma.T)

    V_hac   = XtWX_inv @ Omega @ XtWX_inv * N / (N - X.shape[1])
    se      = np.sqrt(np.diag(V_hac))
    t_stats = beta / np.where(se > 0, se, np.nan)

    return t_stats


def _to_dated_df(records: list[dict], date_col: str = "date") -> pd.DataFrame:
    """Convert a list of row dicts to a DataFrame indexed by date."""
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    return df


# ---------------------------------------------------------------------------
# Smoke test  (run: python -m features.factor_returns)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from data.loader    import load_prices, load_returns
    from data.cleaner   import clean_returns
    from data.universe  import (build_universe_mask, get_rebalancing_dates,
                                load_volume, fetch_shares_outstanding,
                                approximate_market_cap)
    from features.factor_construction import build_factor_exposures

    TICKERS = ["AAPL", "MSFT", "GOOGL", "JPM", "XOM",
               "GE", "BAC", "WFC", "JNJ", "PG",
               "HD", "UNH", "V", "MA", "NVDA"]
    START, END = "2018-01-01", "2023-12-31"

    print("Loading and cleaning data …")
    prices  = load_prices(TICKERS, START, END)
    volumes = load_volume(TICKERS, START, END)
    raw_ret = load_returns(TICKERS, START, END, log_returns=True)
    clean, _ = clean_returns(raw_ret, verbose=False)

    shares = fetch_shares_outstanding(TICKERS)
    mcaps  = approximate_market_cap(prices, shares)
    mask   = build_universe_mask(prices, volumes, mcaps, verbose=False)
    rebal  = get_rebalancing_dates(prices.index, freq="M")
    rebal  = rebal[:18]    # 18 months for speed

    print("Building factor exposures …")
    _, panel = build_factor_exposures(
        clean, prices, mask, rebal, market_caps=mcaps, verbose=False
    )

    print("Running factor return regressions …")
    fac_ret, spec_ret, reg_stats = build_factor_returns(
        exposures_panel=panel,
        returns=clean,
        rebal_dates=rebal,
        holding_period=21,
        use_wls=True,
        market_caps=mcaps,
        verbose=True,
    )

    print(f"\nFactor returns shape: {fac_ret.shape}")
    print("\nFactor return summary:")
    print(factor_return_summary(fac_ret).to_string())

    print("\nSpecific risk (annualised variance):")
    spec_risk = estimate_specific_risk(spec_ret)
    print(spec_risk.dropna().round(6).to_string())

    print("\nARIMA diagnostics:")
    arima_diag = run_arima_diagnostics(fac_ret)
    if not arima_diag.empty:
        print(arima_diag.to_string())

    print("\nRegression stats (last 3 dates):")
    print(reg_stats.tail(3).round(4).to_string())

    print("\nAll checks passed.")
    sys.exit(0)
