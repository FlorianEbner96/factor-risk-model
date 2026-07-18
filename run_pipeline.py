"""
run_pipeline.py
===============
End-to-end driver for the factor-risk-model.

Wires every layer together into one runnable command:

    data → clean → universe → factor exposures → factor returns
         → factor covariance → portfolio risk decomposition
         → (optional) stress test and cost-aware backtest

This is the "does the whole thing actually run" entry point and the script to
point an interviewer at.  It downloads real data via yfinance, so it needs a
network connection; every individual module also ships a synthetic, offline
smoke test under `python -m <module>`.

Usage
-----
    python run_pipeline.py                        # default demo universe
    python run_pipeline.py --start 2015-01-01 --end 2023-12-31 --freq M
    python run_pipeline.py --backtest             # also run the backtest
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from data.loader import load_prices, load_returns, load_ff_factors
from data.cleaner import clean_returns
from data.universe import (
    build_universe_mask, get_rebalancing_dates, load_volume,
    fetch_shares_outstanding, approximate_market_cap,
)
from features.factor_construction import build_factor_exposures, factor_ic_series, ic_summary
from features.factor_returns import build_factor_returns, estimate_specific_risk, factor_return_summary
from features.covariance import estimate_covariance_lw
from models.risk_model import decompose_portfolio_risk, pca_on_residuals

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("pipeline")

# A compact, liquid demo universe across sectors.
DEFAULT_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA",
    "JPM", "BAC", "WFC", "GS",
    "XOM", "CVX", "JNJ", "PFE", "UNH",
    "PG", "KO", "HD", "WMT", "DIS", "V", "MA", "INTC", "CSCO",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the factor-risk-model pipeline end to end.")
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--end", default="2023-12-31")
    ap.add_argument("--freq", default="M", help="Rebalancing frequency (M/Q/W).")
    ap.add_argument("--tickers", nargs="*", default=DEFAULT_TICKERS)
    ap.add_argument("--backtest", action="store_true", help="Also run the cost-aware backtest.")
    args = ap.parse_args()

    tickers, start, end = args.tickers, args.start, args.end

    log.info("1/7  Loading prices, volumes, returns, FF factors …")
    prices = load_prices(tickers, start, end)
    volumes = load_volume(tickers, start, end)
    raw_returns = load_returns(tickers, start, end, log_returns=True)
    ff = load_ff_factors(start, end, n_factors=5)

    log.info("2/7  Cleaning returns …")
    clean, report = clean_returns(raw_returns, verbose=False)

    log.info("3/7  Building point-in-time universe …")
    shares = fetch_shares_outstanding(tickers)
    mcaps = approximate_market_cap(prices, shares)
    mask = build_universe_mask(prices, volumes, mcaps, verbose=False)
    rebal = get_rebalancing_dates(clean.index, freq=args.freq)

    log.info("4/7  Constructing factor exposures …")
    exposures, panel = build_factor_exposures(clean, prices, mask, rebal, market_caps=mcaps, verbose=False)
    ic = factor_ic_series(panel, clean, holding_period=21)
    print("\nFactor IC summary\n" + ic_summary(ic).to_string())

    log.info("5/7  Estimating factor returns and specific risk …")
    fac_ret, spec_ret, reg_stats = build_factor_returns(
        panel, clean, rebal, holding_period=21, use_wls=True, market_caps=mcaps, verbose=False)
    print("\nFactor return summary\n" + factor_return_summary(fac_ret).to_string())
    specific_var = estimate_specific_risk(spec_ret)

    log.info("6/7  Estimating factor covariance (Ledoit-Wolf) …")
    factor_cov, shrink = estimate_covariance_lw(fac_ret, annualise=True)
    print(f"\nLedoit-Wolf shrinkage intensity: {shrink:.3f}")
    print("Annualised factor vols: " +
          ", ".join(f"{f}={np.sqrt(factor_cov.loc[f, f]):.2%}" for f in factor_cov.index))

    log.info("7/7  Decomposing portfolio risk (equal-weight latest universe) …")
    last_date = rebal[-1]
    latest_universe = mask.columns[mask.loc[mask.index[mask.index <= last_date][-1]]].tolist()
    latest_universe = [t for t in latest_universe if t in exposures.get(last_date, pd.DataFrame()).index]
    if not latest_universe:
        # Fall back to the most recent date that actually has exposures.
        last_date = [d for d in rebal if d in exposures][-1]
        latest_universe = exposures[last_date].index.tolist()

    w = pd.Series(1.0 / len(latest_universe), index=latest_universe)
    rd = decompose_portfolio_risk(w, exposures[last_date], factor_cov, specific_var)
    print("\n" + rd.summary())

    print("\nResidual PCA (idiosyncrasy check)\n" + pca_on_residuals(spec_ret).round(4).to_string(index=False))

    if args.backtest:
        log.info("Bonus  Running cost-aware backtest (momentum tilt) …")
        from backtest.backtest_engine import run_backtest

        def momentum_tilt(date, universe):
            if date not in exposures:
                return pd.Series(dtype=float)
            e = exposures[date]
            names = [t for t in universe if t in e.index]
            if not names:
                return pd.Series(dtype=float)
            score = e.loc[names, "momentum"].dropna().sort_values(ascending=False)
            top = score.head(max(5, len(score) // 3)).index
            return pd.Series(1.0 / len(top), index=top) if len(top) else pd.Series(dtype=float)

        bt = run_backtest(clean, rebal, momentum_tilt, universe_mask=mask, spread_bps=10.0)
        print("\n" + bt.summary())

    log.info("Pipeline complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
