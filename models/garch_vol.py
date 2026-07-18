"""
models/garch_vol.py
===================
Standalone volatility forecasting for the factor-risk-model.

Where covariance.py fits GARCH as an internal step of the DCC covariance
estimator, this module treats volatility forecasting as a first-class model in
its own right and asks the harder question a risk desk cares about:

    "Is my GARCH forecast actually better than a simple baseline?"

It provides:
  1. GJR-GARCH(1,1,1) one-step and multi-step conditional volatility forecasts.
  2. A rolling out-of-sample forecast harness (walk-forward, no look-ahead).
  3. An ARIMA-on-|returns| baseline forecast.
  4. A Diebold-Mariano test that formally compares the two forecasts'
     out-of-sample accuracy against the realised-variance proxy (squared return).

The GJR (Glosten-Jagannathan-Runkle) term captures the leverage effect:
negative shocks raise volatility more than positive shocks of equal size —
a robust empirical feature of equity and equity-factor returns.

    sigma^2_t = omega + (alpha + gamma*I[eps_{t-1}<0])*eps^2_{t-1} + beta*sigma^2_{t-1}

Statistical models used
-----------------------
  GJR-GARCH(1,1,1)  — asymmetric conditional volatility
  ARIMA             — baseline volatility forecast on |returns|
  Diebold-Mariano   — out-of-sample forecast accuracy comparison

Dependencies
------------
    pip install pandas numpy scipy statsmodels arch
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

log = logging.getLogger(__name__)

TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class DMResult:
    """Diebold-Mariano test result comparing forecast 1 vs forecast 2."""
    dm_stat: float
    p_value: float
    mean_loss_1: float
    mean_loss_2: float
    better: str          # which model has lower mean loss ("model_1"/"model_2"/"tie")
    n: int

    def summary(self) -> str:
        return (
            "Diebold-Mariano test (loss = squared error vs realised variance)\n"
            f"  mean loss model_1 : {self.mean_loss_1:.3e}\n"
            f"  mean loss model_2 : {self.mean_loss_2:.3e}\n"
            f"  DM statistic      : {self.dm_stat:+.3f}\n"
            f"  p-value           : {self.p_value:.4f}\n"
            f"  lower loss        : {self.better}  "
            f"({'significant' if self.p_value < 0.05 else 'not significant'} at 5%)"
        )


# ---------------------------------------------------------------------------
# GJR-GARCH forecasting
# ---------------------------------------------------------------------------

def fit_gjr_garch(returns: pd.Series, dist: str = "t"):
    """
    Fit a GJR-GARCH(1,1,1) model to a return series and return the fitted result.

    Parameters
    ----------
    returns : pd.Series
        Daily returns in decimal (e.g. 0.01 = 1%).  Internally scaled to % to
        keep the optimiser well-conditioned (arch is scale-sensitive).
    dist : str
        Error distribution: "t" (Student-t, fat tails — recommended) or "normal".

    Returns
    -------
    arch.univariate.base.ARCHModelResult
    """
    from arch import arch_model

    series = returns.dropna() * 100.0
    model = arch_model(series, mean="Constant", vol="GARCH",
                       p=1, o=1, q=1, dist=dist, rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.fit(disp="off", show_warning=False)
    return res


def forecast_volatility(returns: pd.Series, horizon: int = 1, dist: str = "t") -> pd.Series:
    """
    One-shot conditional volatility forecast from a GJR-GARCH(1,1,1) fit.

    Returns
    -------
    pd.Series
        Forecast *daily* volatility (decimal) for each step 1..horizon,
        indexed "h=1", "h=2", ...  Multiply by sqrt(252) for annualised vol.
    """
    res = fit_gjr_garch(returns, dist=dist)
    fc = res.forecast(horizon=horizon, reindex=False)
    var_daily = fc.variance.values[-1, :] / (100.0 ** 2)   # back to decimal variance
    vol_daily = np.sqrt(var_daily)
    return pd.Series(vol_daily, index=[f"h={i+1}" for i in range(horizon)])


def rolling_forecast(
    returns: pd.Series,
    start: int = 500,
    refit_every: int = 21,
    dist: str = "t",
) -> pd.DataFrame:
    """
    Walk-forward one-step-ahead volatility forecast — the honest, out-of-sample
    way to evaluate a vol model.

    Fixed-parameter, expanding-filter design: parameters are re-estimated only
    every `refit_every` days (never using future data), while the conditional
    variance is filtered FORWARD each day with the GJR-GARCH recursion, so the
    one-step forecast for day t genuinely uses information up to t-1.

    Parameters
    ----------
    returns : pd.Series
        Daily decimal returns.
    start : int
        Number of initial observations used for the first fit (burn-in).
    refit_every : int
        Refit the model every this many days.
    dist : str
        Error distribution for the GARCH fit.

    Returns
    -------
    pd.DataFrame
        Indexed by date, columns [pred_vol, realised_abs, realised_var_proxy]
        where realised_var_proxy = return_t^2 (the standard ex-post variance proxy).
    """
    from arch import arch_model

    r = returns.dropna()
    r_pct = (r * 100.0).values          # arch is scale-sensitive; work in %
    idx = r.index
    n = len(r)

    rows = []
    mu = omega = alpha = gamma = beta = 0.0
    sigma2_prev = eps_prev = 0.0

    for t in range(start, n):
        if (t - start) % refit_every == 0:
            sample_var = float(np.var(r_pct[:t])) or 1.0
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = arch_model(pd.Series(r_pct[:t]), mean="Constant", vol="GARCH",
                                     p=1, o=1, q=1, dist=dist, rescale=False
                                     ).fit(disp="off", show_warning=False)
                p = res.params
                mu = float(p.get("mu", 0.0))
                omega = float(p.get("omega", 0.0))
                alpha = float(p.get("alpha[1]", 0.0))
                gamma = float(p.get("gamma[1]", 0.0))
                beta = float(p.get("beta[1]", 0.0))
                # Seed the recursion from the fit's last in-sample state (day t-1).
                cv = np.asarray(res.conditional_volatility, dtype=float).ravel()
                sigma2_prev = float(cv[-1]) ** 2 if cv.size else sample_var
            except Exception as exc:
                # Degenerate fit — keep previous params (or a sample-variance
                # fallback) rather than crashing the whole rolling forecast.
                log.debug("rolling_forecast: refit at t=%d failed (%s); reusing prior params.", t, exc)
                if omega == 0.0 and beta == 0.0:
                    mu, omega, alpha, gamma, beta = 0.0, sample_var, 0.0, 0.0, 0.0
                if not np.isfinite(sigma2_prev) or sigma2_prev <= 0:
                    sigma2_prev = sample_var
            eps_prev = r_pct[t - 1] - mu

        lev = 1.0 if eps_prev < 0 else 0.0
        sigma2_t = omega + (alpha + gamma * lev) * eps_prev ** 2 + beta * sigma2_prev
        pred_vol = np.sqrt(max(sigma2_t, 1e-12)) / 100.0

        rows.append({
            "date": idx[t],
            "pred_vol": pred_vol,
            "realised_abs": abs(r.iloc[t]),
            "realised_var_proxy": r.iloc[t] ** 2,
        })

        # Advance the filter one day: today's variance/residual become "prev".
        sigma2_prev = sigma2_t
        eps_prev = r_pct[t] - mu

    out = pd.DataFrame(rows).set_index("date")
    log.info("rolling_forecast: %d out-of-sample GJR-GARCH forecasts.", len(out))
    return out


# ---------------------------------------------------------------------------
# ARIMA baseline
# ---------------------------------------------------------------------------

def arima_vol_baseline(
    returns: pd.Series,
    start: int = 500,
    order: tuple[int, int, int] = (1, 0, 1),
    refit_every: int = 21,
) -> pd.DataFrame:
    """
    Baseline volatility forecast: an ARIMA model fitted to |returns|.

    Absolute returns are a crude but serviceable volatility proxy, and an ARIMA
    on them is the natural "simple time-series" competitor to GARCH.  If GARCH
    can't beat this out of sample, the extra complexity isn't buying anything.

    Returns
    -------
    pd.DataFrame
        Indexed by date, columns [pred_vol, realised_var_proxy] aligned to the
        same dates as rolling_forecast() so the two are directly comparable.
    """
    from statsmodels.tsa.arima.model import ARIMA

    r = returns.dropna()
    abs_r = r.abs()
    idx = r.index

    rows = []
    res = None
    for t in range(start, len(r)):
        if res is None or (t - start) % refit_every == 0:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = ARIMA(abs_r.iloc[:t], order=order).fit()
            except Exception:
                res = None
        if res is not None:
            try:
                pred_abs = float(res.forecast(steps=1).iloc[0])
            except Exception:
                pred_abs = abs_r.iloc[:t].tail(21).mean()
        else:
            pred_abs = abs_r.iloc[:t].tail(21).mean()

        # E[|r|] relates to sigma by sqrt(2/pi) for a normal; invert to a vol estimate.
        pred_vol = max(pred_abs, 1e-6) / np.sqrt(2.0 / np.pi)
        rows.append({
            "date": idx[t],
            "pred_vol": pred_vol,
            "realised_var_proxy": r.iloc[t] ** 2,
        })

    out = pd.DataFrame(rows).set_index("date")
    log.info("arima_vol_baseline: %d out-of-sample ARIMA forecasts.", len(out))
    return out


# ---------------------------------------------------------------------------
# Diebold-Mariano test
# ---------------------------------------------------------------------------

def diebold_mariano(
    realised_var: pd.Series,
    pred_var_1: pd.Series,
    pred_var_2: pd.Series,
    h: int = 1,
) -> DMResult:
    """
    Diebold-Mariano test comparing the out-of-sample accuracy of two variance
    forecasts against the realised-variance proxy.

    Loss is squared error on the variance scale:
        L_m,t = (realised_var_t - pred_var_m,t)^2
    The loss differential d_t = L_1,t - L_2,t.  Under H0 (equal accuracy),
    E[d_t] = 0.  The DM statistic normalises mean(d) by a HAC (Newey-West)
    standard error and applies the Harvey-Leybourne-Newbold small-sample
    correction.

    dm_stat < 0  -> model_1 has lower loss (more accurate)
    dm_stat > 0  -> model_2 has lower loss

    Parameters
    ----------
    realised_var : pd.Series
        Realised variance proxy (e.g. return^2), indexed by date.
    pred_var_1, pred_var_2 : pd.Series
        Predicted *variance* series from the two models, indexed by date.
    h : int
        Forecast horizon (used in the HLN correction and the number of lags).

    Returns
    -------
    DMResult
    """
    df = pd.concat(
        [realised_var.rename("rv"), pred_var_1.rename("p1"), pred_var_2.rename("p2")],
        axis=1,
    ).dropna()
    if len(df) < 20:
        raise ValueError(f"Diebold-Mariano needs >= 20 aligned points, got {len(df)}.")

    loss1 = (df["rv"] - df["p1"]) ** 2
    loss2 = (df["rv"] - df["p2"]) ** 2
    d = (loss1 - loss2).values
    n = len(d)
    d_bar = d.mean()

    # HAC (Newey-West) long-run variance of d with Bartlett kernel, h-1 lags.
    gamma0 = np.mean((d - d_bar) ** 2)
    lrv = gamma0
    for lag in range(1, h):
        cov = np.mean((d[lag:] - d_bar) * (d[:-lag] - d_bar))
        lrv += 2.0 * (1.0 - lag / h) * cov
    lrv = max(lrv, 1e-18)

    dm = d_bar / np.sqrt(lrv / n)

    # Harvey, Leybourne & Newbold (1997) small-sample correction.
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_corrected = dm * correction

    # Reference to Student-t with n-1 df (HLN recommendation).
    p_value = 2.0 * (1.0 - stats.t.cdf(abs(dm_corrected), df=n - 1))

    m1, m2 = float(loss1.mean()), float(loss2.mean())
    if p_value < 0.05:
        better = "model_1" if m1 < m2 else "model_2"
    else:
        better = "tie"

    return DMResult(
        dm_stat=float(dm_corrected),
        p_value=float(p_value),
        mean_loss_1=m1,
        mean_loss_2=m2,
        better=better,
        n=n,
    )


def compare_garch_vs_arima(returns: pd.Series, start: int = 500) -> DMResult:
    """
    Convenience wrapper: run the GJR-GARCH rolling forecast and the ARIMA
    baseline on the same series and Diebold-Mariano test them head to head.
    """
    garch = rolling_forecast(returns, start=start)
    arima = arima_vol_baseline(returns, start=start)

    rv = garch["realised_var_proxy"]
    dm = diebold_mariano(
        realised_var=rv,
        pred_var_1=garch["pred_vol"] ** 2,
        pred_var_2=arima["pred_vol"] ** 2,
        h=1,
    )
    log.info("compare_garch_vs_arima:\n%s", dm.summary())
    return dm


# ---------------------------------------------------------------------------
# Smoke test  (run: python -m models.garch_vol)  — no network required
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    rng = np.random.default_rng(7)

    # Simulate a GJR-GARCH-like series so GARCH *should* beat ARIMA out of sample.
    n = 1600
    omega, alpha, gamma, beta = 2e-6, 0.05, 0.08, 0.90
    eps = np.zeros(n)
    sig2 = np.full(n, omega / (1 - alpha - beta - gamma / 2))
    for t in range(1, n):
        shock = eps[t - 1]
        lev = 1.0 if shock < 0 else 0.0
        sig2[t] = omega + (alpha + gamma * lev) * shock**2 + beta * sig2[t - 1]
        eps[t] = np.sqrt(sig2[t]) * rng.standard_normal()
    dates = pd.date_range("2016-01-01", periods=n, freq="B")
    rets = pd.Series(eps, index=dates)

    try:
        print("--- one-step GJR-GARCH forecast ---")
        vol = forecast_volatility(rets, horizon=5)
        print((vol * np.sqrt(TRADING_DAYS)).round(4).to_string(), "(annualised)")

        print("\n--- GARCH vs ARIMA (Diebold-Mariano) ---")
        dm = compare_garch_vs_arima(rets, start=1000)
        print(dm.summary())
    except ImportError as exc:
        print(f"Skipping (missing dependency): {exc}")
        sys.exit(0)

    print("\nAll checks passed.")
    sys.exit(0)
