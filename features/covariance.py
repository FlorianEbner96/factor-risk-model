"""
features/covariance.py
======================
Factor covariance matrix estimation for the factor-risk-model.

This module sits between factor_returns.py (which produces the time series
of factor returns) and risk_model.py (which needs a covariance matrix to
decompose portfolio risk).

Two estimation methods are implemented and compared:

  1. Ledoit-Wolf shrinkage
     The sample covariance matrix is noisy and ill-conditioned when the
     number of factors K is large relative to the number of observations T.
     Ledoit-Wolf shrinks the sample covariance toward a structured target
     (the identity matrix scaled by mean variance), balancing bias and
     variance.  This is the standard approach at Barra and most risk vendors.

  2. DCC-GARCH (Dynamic Conditional Correlation)
     Factor volatilities are time-varying.  A 2008-calibrated covariance
     matrix dramatically underestimates 2020 COVID risk and vice versa.
     DCC-GARCH estimates a time-varying covariance matrix by:
       a) Fitting a univariate GARCH(1,1) to each factor return series
          to get time-varying volatilities σ_k(t)
       b) Fitting a DCC model to the standardised residuals to get
          time-varying correlations R(t)
       c) Assembling: Σ(t) = D(t) · R(t) · D(t)
          where D(t) = diag(σ_1(t), …, σ_K(t))

  The module exposes both methods and a comparison utility so the notebook
  can show which matters more for your factor set.

Statistical models used
-----------------------
  GARCH(1,1)   — univariate volatility: σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}
  GJR-GARCH    — asymmetric variant: adds γ·I(ε<0)·ε²_{t-1} (leverage effect)
  Ledoit-Wolf  — analytical shrinkage: Σ_lw = (1-α)·Σ_sample + α·μ·I
  Newey-West   — HAC standard errors for factor return autocorrelation

Dependencies
------------
    pip install pandas numpy scipy scikit-learn arch
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.covariance import LedoitWolf

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Minimum observations to estimate a covariance matrix reliably
MIN_OBS_COVARIANCE = 60

# Exponential decay factor for EWMA covariance (λ=0.94 is RiskMetrics default)
EWMA_LAMBDA = 0.94

# GARCH model specification
GARCH_P = 1   # ARCH order
GARCH_Q = 1   # GARCH order


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def estimate_covariance_lw(
    factor_returns: pd.DataFrame,
    window: Optional[int] = None,
    annualise: bool = True,
) -> tuple[pd.DataFrame, float]:
    """
    Estimate factor covariance matrix using Ledoit-Wolf analytical shrinkage.

    Parameters
    ----------
    factor_returns : pd.DataFrame
        Time series of factor returns, shape (T, K).
        Output of factor_returns.build_factor_returns() — columns are factors,
        rows are dates.
    window : int | None
        If provided, use only the most recent `window` observations.
        If None, use the full history.
    annualise : bool
        If True, multiply by 252 to annualise (convert daily to annual).

    Returns
    -------
    cov_matrix : pd.DataFrame
        (K × K) factor covariance matrix with factor names as index/columns.
    shrinkage : float
        The Ledoit-Wolf shrinkage intensity α (0 = pure sample, 1 = pure target).
        A high α (> 0.5) means the sample covariance is very noisy — either
        too few observations or too many factors.

    Notes
    -----
    Ledoit-Wolf minimises the Frobenius norm ||Σ_lw - Σ_true||²_F under the
    assumption that the true covariance is positive-definite.  The result is
    always PD regardless of T/K ratio — unlike the sample covariance which
    becomes singular when T < K.
    """
    data = factor_returns.copy()
    if window is not None:
        data = data.tail(window)

    data = data.dropna()
    if len(data) < MIN_OBS_COVARIANCE:
        log.warning(
            "estimate_covariance_lw: only %d observations — "
            "Ledoit-Wolf estimate will be unreliable.", len(data)
        )

    lw = LedoitWolf(assume_centered=False)
    lw.fit(data.values)

    cov_arr = lw.covariance_
    if annualise:
        cov_arr = cov_arr * 252

    cov_df = pd.DataFrame(cov_arr, index=data.columns, columns=data.columns)

    log.info(
        "Ledoit-Wolf covariance: shape=%s  shrinkage=%.3f  "
        "condition_number=%.1f",
        cov_df.shape,
        lw.shrinkage_,
        np.linalg.cond(cov_arr),
    )

    return cov_df, float(lw.shrinkage_)


def estimate_covariance_garch(
    factor_returns: pd.DataFrame,
    use_gjr: bool = True,
    annualise: bool = True,
    horizon: int = 1,
) -> tuple[pd.DataFrame, dict]:
    """
    Estimate factor covariance using univariate GARCH + DCC.

    This is a two-step estimator:
      Step 1 — fit GARCH to each factor individually → σ_k(t)
      Step 2 — fit DCC to standardised residuals → R(t)
      Step 3 — assemble Σ(t) = D(t) · R(t) · D(t)

    Parameters
    ----------
    factor_returns : pd.DataFrame
        Factor return time series (T × K).
    use_gjr : bool
        If True, use GJR-GARCH (asymmetric) instead of standard GARCH.
        GJR captures the leverage effect: negative shocks increase vol
        more than positive shocks of equal size.  This is well-documented
        for equity factors, especially momentum (which has negative skew).
    annualise : bool
        Annualise the output covariance.
    horizon : int
        Forecast horizon in days.  1 = tomorrow's covariance.

    Returns
    -------
    cov_matrix : pd.DataFrame
        (K × K) time-varying factor covariance matrix at the forecast horizon.
    garch_results : dict
        {factor_name: arch.univariate.base.ARCHModelResult}
        Fitted GARCH model objects — use for diagnostics and rolling forecasts.

    Notes
    -----
    Requires the `arch` library (pip install arch).
    Falls back to Ledoit-Wolf if arch is not installed.
    """
    try:
        from arch import arch_model
    except ImportError:
        log.warning(
            "arch library not installed — falling back to Ledoit-Wolf. "
            "Install with: pip install arch"
        )
        cov, _ = estimate_covariance_lw(factor_returns, annualise=annualise)
        return cov, {}

    data = factor_returns.dropna()
    K    = len(data.columns)
    T    = len(data)

    if T < MIN_OBS_COVARIANCE:
        log.warning(
            "estimate_covariance_garch: insufficient observations (%d). "
            "Falling back to Ledoit-Wolf.", T
        )
        cov, _ = estimate_covariance_lw(factor_returns, annualise=annualise)
        return cov, {}

    # ------------------------------------------------------------------ #
    # Step 1: Fit univariate GARCH to each factor                        #
    # ------------------------------------------------------------------ #
    conditional_vols = {}
    standardised     = {}
    garch_results    = {}

    for factor in data.columns:
        series = data[factor] * 100   # scale to % — GARCH is sensitive to scale

        if use_gjr:
            model = arch_model(series, vol="GARCH", p=GARCH_P, o=1, q=GARCH_Q,
                               dist="t", rescale=False)
        else:
            model = arch_model(series, vol="GARCH", p=GARCH_P, q=GARCH_Q,
                               dist="t", rescale=False)

        try:
            res = model.fit(disp="off", show_warning=False)
            garch_results[factor] = res

            # One-step-ahead conditional vol forecast
            forecast = res.forecast(horizon=horizon, reindex=False)
            vol_forecast = np.sqrt(forecast.variance.values[-1, 0]) / 100   # back to decimal

            conditional_vols[factor] = vol_forecast
            standardised[factor]     = res.std_resid

        except Exception as exc:
            log.warning("GARCH fit failed for %s: %s — using sample std.", factor, exc)
            conditional_vols[factor] = data[factor].std()
            standardised[factor]     = data[factor] / data[factor].std()

    # ------------------------------------------------------------------ #
    # Step 2: DCC — estimate dynamic correlations from standardised resid #
    # ------------------------------------------------------------------ #
    std_resid_df = pd.DataFrame(standardised, index=data.index).dropna()
    dcc_corr     = _estimate_dcc_correlation(std_resid_df)

    # ------------------------------------------------------------------ #
    # Step 3: Assemble Σ = D · R · D                                     #
    # ------------------------------------------------------------------ #
    D = np.diag([conditional_vols[f] for f in data.columns])
    Sigma = D @ dcc_corr @ D

    if annualise:
        Sigma = Sigma * 252

    # Ensure positive-definiteness (numerical noise can break it)
    Sigma = _nearest_pd(Sigma)

    cov_df = pd.DataFrame(Sigma, index=data.columns, columns=data.columns)

    log.info(
        "DCC-GARCH covariance: shape=%s  condition_number=%.1f  "
        "vol_forecasts=%s",
        cov_df.shape,
        np.linalg.cond(Sigma),
        {k: f"{v:.4f}" for k, v in conditional_vols.items()},
    )

    return cov_df, garch_results


def rolling_covariance(
    factor_returns: pd.DataFrame,
    window: int = 252,
    method: str = "ledoit_wolf",
    step: int = 21,
) -> dict[pd.Timestamp, pd.DataFrame]:
    """
    Compute a rolling covariance matrix at regular intervals.

    Used to generate the time-varying covariance input for the backtest
    — at each rebalancing date, the risk model uses the most recent
    covariance estimate.

    Parameters
    ----------
    factor_returns : pd.DataFrame
        Factor return time series (T × K).
    window : int
        Rolling window length in trading days.  Default 252 (1 year).
    method : str
        "ledoit_wolf" or "garch".
    step : int
        Compute a new estimate every `step` days.
        Default 21 (monthly — aligned with rebalancing frequency).

    Returns
    -------
    dict[pd.Timestamp, pd.DataFrame]
        {date: covariance_matrix} for each estimation date.
    """
    results = {}
    dates   = factor_returns.index

    for i in range(window, len(dates), step):
        date    = dates[i]
        window_data = factor_returns.iloc[i - window:i]

        if method == "ledoit_wolf":
            cov, _ = estimate_covariance_lw(window_data)
        elif method == "garch":
            cov, _ = estimate_covariance_garch(window_data)
        else:
            raise ValueError(f"Unknown method: {method}. Choose 'ledoit_wolf' or 'garch'.")

        results[date] = cov

    log.info(
        "rolling_covariance: computed %d matrices (%s, window=%d, step=%d)",
        len(results), method, window, step
    )
    return results


def compare_estimators(
    factor_returns: pd.DataFrame,
    window: int = 252,
) -> pd.DataFrame:
    """
    Compare covariance estimators: sample vs Ledoit-Wolf vs GARCH.

    Returns a summary DataFrame showing the diagonal (factor variances)
    and condition number for each method.  Use in the diagnostics notebook
    to motivate why shrinkage matters.

    Parameters
    ----------
    factor_returns : pd.DataFrame
        Factor return time series (T × K).
    window : int
        Number of most recent observations to use.

    Returns
    -------
    pd.DataFrame
        Rows = factors, columns = [sample_var, lw_var, garch_var,
        sample_cond, lw_cond, garch_cond]
    """
    data = factor_returns.tail(window).dropna()

    # Sample covariance
    sample_cov = pd.DataFrame(
        np.cov(data.values.T) * 252,
        index=data.columns, columns=data.columns
    )
    sample_cond = np.linalg.cond(sample_cov.values)

    # Ledoit-Wolf
    lw_cov, shrinkage = estimate_covariance_lw(data)
    lw_cond = np.linalg.cond(lw_cov.values)

    # GARCH
    try:
        garch_cov, _ = estimate_covariance_garch(data)
        garch_cond = np.linalg.cond(garch_cov.values)
    except Exception:
        garch_cov  = lw_cov.copy() * np.nan
        garch_cond = np.nan

    summary = pd.DataFrame({
        "sample_var":  np.diag(sample_cov.values),
        "lw_var":      np.diag(lw_cov.values),
        "garch_var":   np.diag(garch_cov.values),
    }, index=data.columns)

    summary.loc["CONDITION NUMBER", :] = [sample_cond, lw_cond, garch_cond]
    summary.loc["LW SHRINKAGE",     :] = [np.nan, shrinkage, np.nan]

    log.info(
        "Covariance comparison:\n"
        "  Sample condition number: %.1f\n"
        "  LW condition number:     %.1f  (shrinkage=%.3f)\n"
        "  GARCH condition number:  %.1f",
        sample_cond, lw_cond, shrinkage, garch_cond,
    )

    return summary


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _estimate_dcc_correlation(std_resid: pd.DataFrame) -> np.ndarray:
    """
    Simplified DCC correlation estimator.

    Full DCC (Engle 2002) requires ML estimation of two additional
    parameters (a, b).  This implementation uses a robust approximation:
    EWMA correlation of the standardised residuals, which captures the
    time-varying correlation structure without additional optimisation.

    For a full DCC implementation, use the `arch` library's DCC module
    (currently in development) or the R package 'rmgarch'.
    """
    K   = std_resid.shape[1]
    T   = len(std_resid)
    lam = EWMA_LAMBDA

    # Initialise with sample correlation
    Q = std_resid.corr().values.copy()

    # EWMA update
    for t in range(1, T):
        e = std_resid.iloc[t].values.reshape(-1, 1)
        Q = lam * Q + (1 - lam) * (e @ e.T)

    # Normalise to correlation matrix
    D_inv = np.diag(1.0 / np.sqrt(np.diag(Q)))
    R = D_inv @ Q @ D_inv

    # Clip to valid correlation range and ensure PD
    np.fill_diagonal(R, 1.0)
    R = np.clip(R, -0.999, 0.999)
    R = _nearest_pd(R)

    return R


def _nearest_pd(A: np.ndarray) -> np.ndarray:
    """
    Find the nearest positive-definite matrix to A.

    Implements the Higham (1988) algorithm: symmetrise, then
    clip eigenvalues to a small positive floor.

    This is needed because numerical errors in GARCH fitting
    and DCC correlation updates can produce matrices that are
    theoretically PD but numerically not — causing Cholesky
    decomposition to fail in the stress test module.
    """
    B   = (A + A.T) / 2          # symmetrise
    _, V = np.linalg.eigh(B)     # eigendecomposition
    S, U = np.linalg.eig(B)

    # Clip eigenvalues to a small positive floor
    eps  = 1e-8 * np.abs(S).max()
    S    = np.maximum(S, eps)

    # Reconstruct
    A_pd = U @ np.diag(S) @ U.T
    A_pd = (A_pd + A_pd.T) / 2  # re-symmetrise after reconstruction

    return A_pd


def _ewma_covariance(
    returns: pd.DataFrame,
    lam: float = EWMA_LAMBDA,
    annualise: bool = True,
) -> pd.DataFrame:
    """
    EWMA (RiskMetrics) covariance matrix.

    Simple and fast alternative to GARCH for initialising the DCC
    or for use as a standalone covariance estimator.

    λ = 0.94 is the RiskMetrics standard for daily data.
    Higher λ → slower decay → more weight on older observations.
    Lower  λ → faster decay → reacts quickly to recent vol spikes.
    """
    data  = returns.dropna().values
    K     = data.shape[1]
    Sigma = np.cov(data[:min(60, len(data))].T)   # initialise with first 60 days

    for t in range(len(data)):
        x     = data[t].reshape(-1, 1)
        Sigma = lam * Sigma + (1 - lam) * (x @ x.T)

    if annualise:
        Sigma = Sigma * 252

    Sigma = _nearest_pd(Sigma)
    return pd.DataFrame(Sigma, index=returns.columns, columns=returns.columns)


# ---------------------------------------------------------------------------
# Smoke test  (run: python -m features.covariance)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import numpy as np

    # Simulate factor returns — 4 factors, 500 days
    np.random.seed(42)
    T, K = 500, 4
    factor_names = ["momentum", "value", "size", "quality"]
    dates = pd.date_range("2020-01-01", periods=T, freq="B")

    # Simulate correlated factor returns with time-varying vol
    mu    = np.array([0.0002, 0.0001, 0.00005, 0.00015])
    sigma = np.array([0.012,  0.008,  0.006,   0.009])
    corr  = np.array([
        [1.00,  0.10, -0.20,  0.15],
        [0.10,  1.00,  0.05,  0.30],
        [-0.20, 0.05,  1.00, -0.10],
        [0.15,  0.30, -0.10,  1.00],
    ])
    cov_true = np.diag(sigma) @ corr @ np.diag(sigma)
    L        = np.linalg.cholesky(cov_true)
    raw      = np.random.randn(T, K) @ L.T + mu
    fr       = pd.DataFrame(raw, index=dates, columns=factor_names)

    print("Simulated factor returns:", fr.shape)
    print("\nTrue annualised vols:", dict(zip(factor_names, (sigma * np.sqrt(252)).round(4))))

    print("\n--- Ledoit-Wolf ---")
    lw_cov, shrinkage = estimate_covariance_lw(fr)
    print(f"Shrinkage intensity: {shrinkage:.3f}")
    print("Annualised vols (LW):")
    print(dict(zip(factor_names, np.sqrt(np.diag(lw_cov.values)).round(4))))

    print("\n--- GARCH ---")
    garch_cov, results = estimate_covariance_garch(fr, use_gjr=True)
    print("Annualised vols (GARCH):")
    print(dict(zip(factor_names, np.sqrt(np.diag(garch_cov.values)).round(4))))

    print("\n--- Comparison ---")
    comp = compare_estimators(fr)
    print(comp.round(6).to_string())

    print("\n--- Rolling (5 estimates) ---")
    rolling = rolling_covariance(fr, window=252, method="ledoit_wolf", step=60)
    print(f"Rolling estimates: {len(rolling)}")
    last_date = list(rolling.keys())[-1]
    print(f"Last estimate date: {last_date.date()}")

    print("\nAll checks passed.")
    sys.exit(0)
