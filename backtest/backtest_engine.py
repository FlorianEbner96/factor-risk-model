"""
backtest/backtest_engine.py
===========================
Vectorised backtest engine for the factor-risk-model.

Ties the pipeline together into a realistic, cost-aware simulation:

  at each rebalancing date d:
      target weights  w_d           (from a strategy: factor tilt or optimiser)
      trade           |w_d − w_{d-1}·drift|
      pay costs       spread/2 · turnover
      hold to d+1, earn the portfolio's realised return net of costs

The two things that make this honest rather than optimistic:

  1. Bid-ask spread cost model — every unit of turnover pays half the spread.
     A strategy with a beautiful gross Sharpe can be worthless net of costs;
     this is where that shows up.
  2. Bootstrap confidence interval on the Sharpe ratio — a single Sharpe number
     is nearly meaningless without a sense of its sampling error.  We resample
     the realised return series (stationary block bootstrap) to put a band
     around it.

The engine is strategy-agnostic: pass a `weight_fn(date, universe) -> Series`
and it will simulate it.  A simple long-only single-factor tilt is provided as
a default so the module is runnable end to end.

Dependencies
------------
    pip install pandas numpy
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TRADING_DAYS = 252


@dataclass
class BacktestResult:
    returns: pd.Series               # net periodic portfolio returns
    weights: pd.DataFrame            # weights held each period (dates × tickers)
    turnover: pd.Series              # per-period turnover
    stats: dict                      # performance summary

    def summary(self) -> str:
        s = self.stats
        return (
            "Backtest performance (net of costs)\n"
            "-" * 40 + "\n"
            f"  periods         : {s['n_periods']}\n"
            f"  ann. return     : {s['ann_return']:+.2%}\n"
            f"  ann. volatility : {s['ann_vol']:.2%}\n"
            f"  Sharpe          : {s['sharpe']:.2f}  "
            f"[{s['sharpe_ci_low']:.2f}, {s['sharpe_ci_high']:.2f}] (95% CI)\n"
            f"  max drawdown    : {s['max_drawdown']:.2%}\n"
            f"  avg turnover    : {s['avg_turnover']:.2%}\n"
            f"  total costs     : {s['total_costs']:.2%}"
        )


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

def run_backtest(
    returns: pd.DataFrame,
    rebal_dates: list[pd.Timestamp],
    weight_fn: Callable[[pd.Timestamp, list[str]], pd.Series],
    universe_mask: pd.DataFrame | None = None,
    spread_bps: float = 10.0,
    seed: int = 0,
) -> BacktestResult:
    """
    Run a cost-aware, vectorised backtest.

    Parameters
    ----------
    returns : pd.DataFrame
        Clean daily returns (T × N).  Output of cleaner.clean_returns().
    rebal_dates : list[pd.Timestamp]
        Rebalancing dates.  Output of universe.get_rebalancing_dates().
    weight_fn : callable
        (date, universe) -> pd.Series of target weights indexed by ticker.
        Return an empty Series to hold cash for that period.
    universe_mask : pd.DataFrame | None
        Boolean investability mask.  If provided, the universe passed to
        weight_fn at each date is restricted to investable names.
    spread_bps : float
        Round-trip bid-ask spread in basis points; cost = (spread/2) · turnover.
    seed : int
        Seed for the bootstrap Sharpe CI.

    Returns
    -------
    BacktestResult
    """
    port_rets, turnovers, weight_history, cost_history = [], [], {}, []
    period_index = []
    w_prev = pd.Series(dtype=float)

    for i in range(len(rebal_dates) - 1):
        d, d_next = rebal_dates[i], rebal_dates[i + 1]

        if universe_mask is not None:
            uni = _universe_at(universe_mask, d)
        else:
            uni = returns.columns.tolist()

        w_target = weight_fn(d, uni)
        w_target = w_target[w_target.abs() > 0] if not w_target.empty else w_target

        # Turnover vs previous held weights and the spread cost it incurs.
        all_names = w_target.index.union(w_prev.index)
        wt = w_target.reindex(all_names).fillna(0.0)
        wp = w_prev.reindex(all_names).fillna(0.0)
        turnover = 0.5 * (wt - wp).abs().sum()
        cost = (spread_bps / 10_000.0) / 2.0 * (wt - wp).abs().sum()

        # Realised gross return over the holding period (sum of daily log returns).
        fwd = returns.loc[(returns.index > d) & (returns.index <= d_next)]
        if fwd.empty or w_target.empty:
            gross = 0.0
        else:
            names = [t for t in w_target.index if t in fwd.columns]
            period_asset_ret = fwd[names].sum(axis=0)          # per-asset period return
            gross = float((w_target[names] * period_asset_ret).sum())

        net = gross - cost

        port_rets.append(net)
        turnovers.append(turnover)
        cost_history.append(cost)
        weight_history[d_next] = w_target
        period_index.append(d_next)

        # Weights drift with realised asset returns into the next rebalance.
        w_prev = _drift_weights(w_target, fwd)

    ret_series = pd.Series(port_rets, index=pd.DatetimeIndex(period_index), name="net_return")
    turn_series = pd.Series(turnovers, index=pd.DatetimeIndex(period_index), name="turnover")
    weights_df = pd.DataFrame(weight_history).T.fillna(0.0)

    n_per_year = _periods_per_year(ret_series.index)
    stats = performance_summary(ret_series, periods_per_year=n_per_year, seed=seed)
    stats["avg_turnover"] = float(turn_series.mean())
    stats["total_costs"] = float(np.sum(cost_history))

    res = BacktestResult(ret_series, weights_df, turn_series, stats)
    log.info("run_backtest:\n%s", res.summary())
    return res


# ---------------------------------------------------------------------------
# Performance statistics
# ---------------------------------------------------------------------------

def performance_summary(
    returns: pd.Series,
    periods_per_year: float = 12.0,
    rf: float = 0.0,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """
    Summary performance statistics with a bootstrap Sharpe confidence interval.

    Parameters
    ----------
    returns : pd.Series
        Periodic (e.g. monthly) portfolio returns.
    periods_per_year : float
        Number of periods per year for annualisation (≈12 for monthly rebal).
    rf : float
        Per-period risk-free rate.
    n_boot : int
        Bootstrap resamples for the Sharpe CI.
    seed : int
        RNG seed.

    Returns
    -------
    dict of summary stats.
    """
    r = returns.dropna()
    n = len(r)
    if n == 0:
        return {"n_periods": 0, "ann_return": np.nan, "ann_vol": np.nan,
                "sharpe": np.nan, "sharpe_ci_low": np.nan, "sharpe_ci_high": np.nan,
                "max_drawdown": np.nan}

    excess = r - rf
    mean, sd = excess.mean(), excess.std()
    sharpe = (mean / sd * np.sqrt(periods_per_year)) if sd > 0 else np.nan

    ann_return = (1.0 + r).prod() ** (periods_per_year / n) - 1.0
    ann_vol = sd * np.sqrt(periods_per_year)

    equity = (1.0 + r).cumprod()
    max_dd = float((equity / equity.cummax() - 1.0).min())

    lo, hi = _bootstrap_sharpe_ci(excess.values, periods_per_year, n_boot, seed)

    return {
        "n_periods": n,
        "ann_return": float(ann_return),
        "ann_vol": float(ann_vol),
        "sharpe": float(sharpe),
        "sharpe_ci_low": lo,
        "sharpe_ci_high": hi,
        "max_drawdown": max_dd,
        "avg_turnover": np.nan,
        "total_costs": np.nan,
    }


def _bootstrap_sharpe_ci(
    excess: np.ndarray,
    periods_per_year: float,
    n_boot: int,
    seed: int,
    block: int = 3,
) -> tuple[float, float]:
    """Stationary block-bootstrap 95% CI for the annualised Sharpe ratio."""
    rng = np.random.default_rng(seed)
    n = len(excess)
    if n < 4:
        return (np.nan, np.nan)

    sharpes = np.empty(n_boot)
    n_blocks = int(np.ceil(n / block))
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block) % n for s in starts])[:n]
        sample = excess[idx]
        sd = sample.std()
        sharpes[b] = (sample.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else np.nan

    sharpes = sharpes[np.isfinite(sharpes)]
    if sharpes.size == 0:
        return (np.nan, np.nan)
    return (float(np.quantile(sharpes, 0.025)), float(np.quantile(sharpes, 0.975)))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _universe_at(mask: pd.DataFrame, date: pd.Timestamp) -> list[str]:
    available = mask.index[mask.index <= date]
    if available.empty:
        return []
    return mask.columns[mask.loc[available[-1]]].tolist()


def _drift_weights(w: pd.Series, fwd_returns: pd.DataFrame) -> pd.Series:
    """Evolve weights by realised asset returns over the holding period."""
    if w.empty or fwd_returns.empty:
        return w
    names = [t for t in w.index if t in fwd_returns.columns]
    if not names:
        return w
    growth = np.exp(fwd_returns[names].sum(axis=0))   # log→simple gross growth
    drifted = w[names] * growth
    total = drifted.sum()
    return drifted / total if total != 0 else w[names]


def _periods_per_year(index: pd.DatetimeIndex) -> float:
    if len(index) < 2:
        return 12.0
    avg_days = np.median(np.diff(index.values).astype("timedelta64[D]").astype(float))
    return 365.25 / avg_days if avg_days > 0 else 12.0


# ---------------------------------------------------------------------------
# Smoke test  (run: python -m backtest.backtest_engine)  — no network required
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    rng = np.random.default_rng(9)

    # Synthetic daily returns for a small universe.
    tickers = [f"STK{i:02d}" for i in range(15)]
    dates = pd.date_range("2019-01-01", periods=760, freq="B")
    daily = pd.DataFrame(rng.standard_normal((len(dates), len(tickers))) * 0.01,
                         index=dates, columns=tickers)

    # Monthly rebalancing dates.
    rebal = [d for d in pd.date_range(dates[0], dates[-1], freq="ME")]
    rebal = [dates[dates <= d][-1] for d in rebal if (dates <= d).any()]

    # Simple momentum tilt: overweight the 5 best trailing performers, equal weight.
    def momentum_tilt(date, universe):
        hist = daily.loc[daily.index < date].tail(120)[universe]
        if hist.empty:
            return pd.Series(dtype=float)
        score = hist.sum().sort_values(ascending=False)
        top = score.head(5).index
        return pd.Series(1.0 / len(top), index=top)

    res = run_backtest(daily, rebal, momentum_tilt, spread_bps=10.0, seed=1)
    print(res.summary())

    assert len(res.returns) > 0
    assert np.isfinite(res.stats["sharpe"])
    print("\nAll checks passed.")
    sys.exit(0)
