"""
tests/test_factor_construction.py
=================================
Point-in-time and correctness tests for the factor construction and universe
layers.  These run on synthetic data only — no network, no yfinance.

The single most important property of the whole pipeline is that the factor
exposure at date t depends ONLY on data strictly before t.  If that breaks,
every backtest result is look-ahead-biased and worthless.  test_no_lookahead
verifies it directly by mutating the future and checking the past is unchanged.

Run with:  pytest tests/ -q
"""

import numpy as np
import pandas as pd

from features.factor_construction import (
    build_factor_exposures,
    _cross_sectional_zscore,
    _momentum,
    MIN_OBS_MOMENTUM,
)
from data.universe import build_universe_mask


# ---------------------------------------------------------------------------
# Fixtures (plain synthetic builders — no pytest fixtures needed)
# ---------------------------------------------------------------------------

def _synth_market(n_tickers=15, n_days=400, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2019-01-01", periods=n_days, freq="B")
    tickers = [f"STK{i:02d}" for i in range(n_tickers)]
    daily = rng.standard_normal((n_days, n_tickers)) * 0.01
    returns = pd.DataFrame(daily, index=dates, columns=tickers)
    prices = 100 * np.exp(returns.cumsum())
    mask = pd.DataFrame(True, index=dates, columns=tickers)
    return returns, prices, mask


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_no_lookahead_in_exposures():
    """Exposures at date d must not change when FUTURE data (> d) is mutated."""
    returns, prices, mask = _synth_market()
    d = returns.index[300]
    rebal = [d]

    exp_before, _ = build_factor_exposures(returns, prices, mask, rebal, verbose=False)

    # Corrupt everything strictly after d.
    returns_future = returns.copy()
    prices_future = prices.copy()
    future = returns.index > d
    returns_future.loc[future] += 5.0            # absurd shock
    prices_future.loc[future] *= 10.0

    exp_after, _ = build_factor_exposures(returns_future, prices_future, mask, rebal, verbose=False)

    a, b = exp_before[d], exp_after[d]
    common_cols = a.columns.intersection(b.columns)
    pd.testing.assert_frame_equal(
        a[common_cols].sort_index(), b[common_cols].sort_index(),
        check_exact=False, rtol=1e-10, atol=1e-12,
    )


def test_cross_sectional_zscore_is_standardised():
    """Z-scored factors should have ~0 mean and ~1 std across the cross-section."""
    rng = np.random.default_rng(1)
    raw = pd.DataFrame({
        "momentum": rng.standard_normal(50) * 3 + 7,
        "value": rng.standard_normal(50) * 0.2 - 1,
    }, index=[f"S{i}" for i in range(50)])

    z = _cross_sectional_zscore(raw, winsorise=False)
    assert abs(z["momentum"].mean()) < 1e-9
    assert abs(z["momentum"].std(ddof=1) - 1.0) < 1e-6
    assert abs(z["value"].mean()) < 1e-9


def test_zscore_winsorisation_caps_outliers():
    """With winsorisation on, no z-score should exceed the ±3σ cap."""
    raw = pd.DataFrame({"f": [0.0] * 49 + [1000.0]}, index=[f"S{i}" for i in range(50)])
    z = _cross_sectional_zscore(raw, winsorise=True)
    assert z["f"].abs().max() <= 3.0 + 1e-9


def test_momentum_requires_minimum_history():
    """Momentum is NaN when the lookback window has too few observations."""
    rng = np.random.default_rng(2)
    short = pd.DataFrame(rng.standard_normal((MIN_OBS_MOMENTUM // 2, 5)) * 0.01,
                         columns=[f"S{i}" for i in range(5)])
    mom = _momentum(short)
    assert mom.isna().all()


def test_universe_mask_uses_one_day_lag():
    """
    The price filter must act on lagged prices: a stock crossing the price
    threshold on day t becomes investable on day t+1, never on day t.
    """
    dates = pd.date_range("2020-01-01", periods=300, freq="B")
    tickers = ["HIGH", "LOW"]
    prices = pd.DataFrame(index=dates, columns=tickers, dtype=float)
    prices["HIGH"] = 100.0
    prices["LOW"] = [3.0] * 150 + [10.0] * 150      # crosses $5 at position 150
    volumes = pd.DataFrame(1e6, index=dates, columns=tickers)

    mask = build_universe_mask(
        prices, volumes, market_caps=None,
        min_price=5.0, min_adv_usd=1_000, min_history_days=5,
        adv_lookback_days=5, verbose=False,
    )

    # Day 150 uses price[149] = 3  -> excluded.  Day 151 uses price[150] = 10 -> included.
    assert bool(mask["LOW"].iloc[150]) is False
    assert bool(mask["LOW"].iloc[151]) is True
