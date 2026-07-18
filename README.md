# Factor Risk Model

A **Barra-style fundamental factor risk model**, built from scratch in Python. It
decomposes equity portfolio return and risk into systematic factor components
(momentum, value, size, quality) and idiosyncratic, stock-specific components,
and runs the full quant workflow end to end: from raw market-data ingestion
through factor construction, covariance estimation, portfolio risk
decomposition, stress testing, and a cost-aware backtest.

The whole project is organised around one identity:

```
Σ_portfolio = B · Σ_F · Bᵀ + Δ
```

where **B** is the factor-exposure matrix (stocks × factors), **Σ_F** is the
factor covariance matrix, and **Δ** is the diagonal matrix of specific
(idiosyncratic) variances.

## Architecture

The pipeline is four layers, each a package:

```
data/        ingestion, cleaning, point-in-time universe
  loader.py            yfinance prices + Fama-French factors, parquet cache
  cleaner.py           5-step cleaning + per-ticker cleaning report
  universe.py          liquidity/price/mcap/history filters, 1-day lagged (no look-ahead)

features/    the signal and its second moments
  factor_construction.py   momentum (12-1), value, size, quality; z-scored, winsorised; IC analysis
  factor_returns.py        cross-sectional WLS regression, Newey-West HAC, ARIMA diagnostics, specific risk
  covariance.py            Ledoit-Wolf shrinkage and DCC-GARCH factor covariance

models/      turning the pieces into risk and alpha
  risk_model.py        Σ_p = B·Σ_F·Bᵀ + Δ decomposition, MCTR, residual PCA check
  garch_vol.py         GJR-GARCH(1,1,1) vol forecasting, Diebold-Mariano vs ARIMA baseline
  alpha_model.py       MLP (32→16→1, dropout 0.3) on residual alpha, walk-forward vs OLS

backtest/    realistic evaluation
  portfolio.py         cvxpy mean-variance optimiser, factor-exposure constraints, turnover cost
  stress_test.py       Monte Carlo VaR/CVaR, historical scenarios (2008/2020/2022), factor attribution
  backtest_engine.py   vectorised loop, bid-ask spread costs, bootstrap Sharpe CI

run_pipeline.py        end-to-end driver
tests/                 point-in-time / correctness tests (synthetic, offline)
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the whole pipeline on a demo universe:

```bash
python run_pipeline.py                     # risk decomposition
python run_pipeline.py --backtest          # also run the cost-aware backtest
python run_pipeline.py --start 2015-01-01 --end 2023-12-31 --freq M
```

Every module also has an offline, synthetic smoke test (no network):

```bash
python -m models.risk_model
python -m models.garch_vol
python -m models.alpha_model
python -m backtest.portfolio
python -m backtest.stress_test
python -m backtest.backtest_engine
```

Run the test suite:

```bash
pytest tests/ -q
```

## Results

`run_pipeline.py` prints a full results block. On real data it reports, in order:

- **Factor IC summary** — mean information coefficient, IC information ratio, and hit rate per factor (momentum / value / size / quality).
- **Factor return summary** — annualised Sharpe, skew/kurtosis, and max drawdown of each factor-return series.
- **Ledoit-Wolf shrinkage intensity** and the annualised factor volatilities.
- **Portfolio risk decomposition** — total volatility split into systematic (factor) vs specific variance, net factor exposures, and the top risk contributors by MCTR.
- **Residual PCA** — a check that specific returns are genuinely idiosyncratic.
- With `--backtest`: **annualised return, Sharpe with a bootstrap 95% CI, max drawdown, average turnover, and total costs.**

> Reproduce locally with `python run_pipeline.py --backtest` and paste your numbers here. (Real-market results are intentionally not committed to this repo; they depend on the live yfinance / Fama-French pull at run time.)

**Pipeline integration check (synthetic data — not real market results).** The full four-layer chain has been validated end to end on a simulated 25-stock, ~100-month universe. As expected for random data with no embedded factor structure, the factors explain ~0% of cross-sectional risk (all variance is specific) and the momentum backtest Sharpe sits near zero — confirming the plumbing is correct without implying spurious alpha:

```
universe: 25 stocks, 101 monthly rebalances
exposures built for 99 dates; factor-return periods: 91
Ledoit-Wolf shrinkage: 0.038
risk decomposition (equal-weight): total vol 16.0% | factor 0% / specific 100% of variance
backtest: 100 periods | Sharpe 0.15 [-0.66, 0.88] | ann.ret +0.8% | maxDD -16.8% | costs 1.92%
```

## Design decisions worth knowing

- **Point-in-time guarantee.** Every filter, factor score, and regression uses
  only data strictly before the rebalancing date. The `.shift(1)` lag in
  `universe.py` is the guard against look-ahead bias, and
  `tests/test_factor_construction.py` verifies it directly by mutating the
  future and asserting the past is unchanged.
- **WLS, not OLS.** Cross-sectional factor regressions use √(market-cap) weights
  so many small, noisy stocks can't dominate the fit.
- **Newey-West HAC** standard errors give honest t-stats despite cross-sectional
  correlation and heteroskedasticity.
- **Ledoit-Wolf shrinkage** keeps the factor covariance well-conditioned and
  positive-definite even when observations are scarce relative to factors.
- **Costs are first-class.** The optimiser penalises turnover and the backtest
  charges a bid-ask spread on every trade — a good gross Sharpe that dies net of
  costs shows up immediately.
- **Everything is aligned defensively.** B, Σ_F, Δ, and weight vectors rarely
  share exactly the same tickers/factors; every linear-algebra step intersects
  indices first, because silent misalignment is the classic source of wrong risk
  numbers.

## Known limitation: survivorship bias

`yfinance` only returns currently-listed tickers, so any stock delisted during
the sample window is absent from the raw download — a classic survivorship bias.
The pipeline mitigates this (it accepts a `delist_dates` mapping and warns when
none is provided) but cannot fully cure it. Survivorship-bias-free backtesting
requires a point-in-time data vendor (CRSP, Compustat, FactSet).

## Status

Data and features layers complete; models and backtest layers implemented with
offline smoke tests and a passing point-in-time test suite. Planned extensions:
a Kalman-filter time-varying hedge ratio, and two follow-on repos (a volatility
surface forecaster and an HMM-based regime detector).
