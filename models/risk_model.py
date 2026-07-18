"""
models/risk_model.py
====================
Portfolio risk decomposition for the factor-risk-model.

This is the module that ties the whole project together.  It takes the three
outputs of the features layer and assembles the fundamental factor model risk
identity:

    Σ_portfolio = B · Σ_F · B' + Δ

where
    B    = factor exposure matrix        (N stocks × K factors)   ← factor_construction.py
    Σ_F  = factor covariance matrix      (K × K)                  ← covariance.py
    Δ    = diagonal specific-risk matrix (N × N, diagonal only)   ← factor_returns.estimate_specific_risk()

From that it produces the numbers a risk desk actually reports:
  - total / systematic (factor) / idiosyncratic (specific) risk split
  - the portfolio's net exposure to each factor (x = B'w)
  - Marginal Contribution To Risk (MCTR) per stock
  - per-factor contribution to total variance
  - a PCA sanity check on the specific returns (they should be ~idiosyncratic:
    no single principal component should dominate — if one does, the factor
    set is missing a systematic driver)

Design note
-----------
Everything is aligned defensively: B, Σ_F, Δ and the weight vector rarely share
exactly the same tickers/factors, so every function intersects indices before
doing linear algebra.  This is deliberate — silent misalignment is the classic
source of wrong risk numbers.

Statistical models used
-----------------------
  Fundamental factor model  — Σ_p = B·Σ_F·B' + Δ
  PCA                       — latent structure check on specific returns

Dependencies
------------
    pip install pandas numpy scikit-learn
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class RiskDecomposition:
    """Structured result of a portfolio risk decomposition (all vols annualised)."""
    total_vol: float
    factor_vol: float
    specific_vol: float
    pct_factor: float                 # share of *variance* from factors
    pct_specific: float               # share of *variance* from specific risk
    factor_exposures: pd.Series       # x = B'w, portfolio net exposure per factor
    factor_var_contrib: pd.Series     # each factor's contribution to total variance
    mctr: pd.Series                   # marginal contribution to risk, per stock
    risk_contrib: pd.Series           # w_i * MCTR_i, sums to total_vol

    def summary(self) -> str:
        lines = [
            "Portfolio risk decomposition (annualised)",
            "-" * 44,
            f"  Total volatility     : {self.total_vol:8.4%}",
            f"  Factor  (systematic) : {self.factor_vol:8.4%}  ({self.pct_factor:5.1%} of variance)",
            f"  Specific (idio)      : {self.specific_vol:8.4%}  ({self.pct_specific:5.1%} of variance)",
            "",
            "  Net factor exposures (x = B'w):",
        ]
        for f, v in self.factor_exposures.items():
            lines.append(f"    {f:<10s} {v:+.3f}")
        lines.append("")
        lines.append("  Top risk contributors (w_i · MCTR_i):")
        for tkr, v in self.risk_contrib.sort_values(ascending=False).head(5).items():
            lines.append(f"    {tkr:<8s} {v:8.4%}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Covariance assembly
# ---------------------------------------------------------------------------

def build_asset_covariance(
    exposures: pd.DataFrame,
    factor_cov: pd.DataFrame,
    specific_var: pd.Series,
) -> pd.DataFrame:
    """
    Assemble the (N × N) asset covariance matrix from the factor model.

        Σ = B · Σ_F · B' + Δ

    Parameters
    ----------
    exposures : pd.DataFrame
        Factor exposure matrix B, shape (N × K).  One row per stock, one column
        per factor.  This is a single date's slice from
        factor_construction.build_factor_exposures() -> exposures[date].
    factor_cov : pd.DataFrame
        Factor covariance Σ_F, shape (K × K), annualised.
        Output of covariance.estimate_covariance_lw / _garch.
    specific_var : pd.Series
        Annualised specific *variance* per stock (the diagonal of Δ).
        Output of factor_returns.estimate_specific_risk().

    Returns
    -------
    pd.DataFrame
        Asset covariance matrix Σ, shape (N × N), aligned to the stocks that
        are present in BOTH `exposures` and `specific_var`.
    """
    # Align factors between B and Σ_F.
    factors = [f for f in exposures.columns if f in factor_cov.index]
    if not factors:
        raise ValueError("No common factors between exposures and factor_cov.")

    # Align stocks between B and Δ, drop any stock with an unusable exposure/var.
    B = exposures[factors].dropna(how="any")
    common = [t for t in B.index if t in specific_var.index and np.isfinite(specific_var.get(t, np.nan))]
    if len(common) < 2:
        raise ValueError("Fewer than 2 stocks with both exposures and specific variance.")

    B = B.loc[common]
    Sigma_F = factor_cov.loc[factors, factors]
    delta = specific_var.loc[common].astype(float)

    systematic = B.values @ Sigma_F.values @ B.values.T
    Sigma = systematic + np.diag(delta.values)
    Sigma = (Sigma + Sigma.T) / 2.0  # enforce symmetry against float noise

    return pd.DataFrame(Sigma, index=common, columns=common)


# ---------------------------------------------------------------------------
# Risk decomposition
# ---------------------------------------------------------------------------

def decompose_portfolio_risk(
    weights: pd.Series,
    exposures: pd.DataFrame,
    factor_cov: pd.DataFrame,
    specific_var: pd.Series,
) -> RiskDecomposition:
    """
    Full factor-model risk decomposition of a portfolio.

    Parameters
    ----------
    weights : pd.Series
        Portfolio weights indexed by ticker.  Need not sum to 1 (a long-short
        book can sum to 0); the maths is identical.
    exposures : pd.DataFrame
        Factor exposure matrix B (N × K) for the same date as the weights.
    factor_cov : pd.DataFrame
        Factor covariance Σ_F (K × K), annualised.
    specific_var : pd.Series
        Annualised specific variance per stock (diagonal of Δ).

    Returns
    -------
    RiskDecomposition
    """
    factors = [f for f in exposures.columns if f in factor_cov.index]
    B_all = exposures[factors].dropna(how="any")

    # Common investable set: has a weight, an exposure row, and a specific var.
    common = [
        t for t in weights.index
        if t in B_all.index
        and t in specific_var.index
        and np.isfinite(specific_var.get(t, np.nan))
    ]
    if len(common) < 2:
        raise ValueError("Fewer than 2 stocks common to weights, exposures and specific_var.")

    w = weights.loc[common].astype(float)
    B = B_all.loc[common]
    Sigma_F = factor_cov.loc[factors, factors]
    delta = specific_var.loc[common].astype(float)

    # Portfolio net factor exposures  x = B' w
    x = pd.Series(B.values.T @ w.values, index=factors)

    # Variance split
    factor_var = float(x.values @ Sigma_F.values @ x.values)
    specific_var_p = float(np.sum((w.values ** 2) * delta.values))
    total_var = factor_var + specific_var_p

    total_var = max(total_var, 0.0)
    total_vol = np.sqrt(total_var)

    pct_factor = factor_var / total_var if total_var > 0 else np.nan
    pct_specific = specific_var_p / total_var if total_var > 0 else np.nan

    # Per-factor contribution to total *variance*:
    #   contribution_k = x_k * (Σ_F x)_k
    sigma_f_x = Sigma_F.values @ x.values
    factor_var_contrib = pd.Series(x.values * sigma_f_x, index=factors)

    # Full asset covariance for MCTR.
    Sigma = build_asset_covariance(B, Sigma_F, delta)
    w_aligned = w.loc[Sigma.index]
    cov_w = Sigma.values @ w_aligned.values
    if total_vol > 0:
        mctr = pd.Series(cov_w / total_vol, index=Sigma.index)          # ∂σ_p/∂w_i
    else:
        mctr = pd.Series(np.zeros(len(Sigma.index)), index=Sigma.index)
    risk_contrib = w_aligned * mctr                                     # sums to σ_p

    return RiskDecomposition(
        total_vol=total_vol,
        factor_vol=np.sqrt(max(factor_var, 0.0)),
        specific_vol=np.sqrt(max(specific_var_p, 0.0)),
        pct_factor=pct_factor,
        pct_specific=pct_specific,
        factor_exposures=x,
        factor_var_contrib=factor_var_contrib,
        mctr=mctr,
        risk_contrib=risk_contrib,
    )


def marginal_contribution_to_risk(
    weights: pd.Series,
    asset_cov: pd.DataFrame,
) -> pd.DataFrame:
    """
    Marginal and total contribution to risk from a pre-built asset covariance.

    MCTR_i        = (Σ w)_i / σ_p        — sensitivity of portfolio vol to w_i
    contribution_i = w_i · MCTR_i         — Euler allocation, sums to σ_p

    Returns a DataFrame indexed by ticker with columns
    [weight, mctr, risk_contribution, pct_of_risk].
    """
    common = [t for t in weights.index if t in asset_cov.index]
    w = weights.loc[common].astype(float)
    Sigma = asset_cov.loc[common, common]

    port_var = float(w.values @ Sigma.values @ w.values)
    port_vol = np.sqrt(max(port_var, 0.0))

    cov_w = Sigma.values @ w.values
    mctr = cov_w / port_vol if port_vol > 0 else np.zeros_like(cov_w)
    contrib = w.values * mctr

    out = pd.DataFrame({
        "weight": w.values,
        "mctr": mctr,
        "risk_contribution": contrib,
        "pct_of_risk": contrib / port_vol if port_vol > 0 else np.nan,
    }, index=common)
    return out.sort_values("risk_contribution", ascending=False)


# ---------------------------------------------------------------------------
# PCA sanity check on specific returns
# ---------------------------------------------------------------------------

def pca_on_residuals(
    specific_returns: pd.DataFrame,
    n_components: int = 5,
    min_obs: int = 60,
) -> pd.DataFrame:
    """
    Run PCA on the specific (residual) return matrix as a model-quality check.

    The fundamental factor model assumes specific returns are *idiosyncratic* —
    uncorrelated across stocks (that is what makes Δ diagonal).  If a PCA of the
    residuals shows one component explaining a large share of variance, that
    assumption is violated: there is a systematic factor the model has missed.

    A healthy result: the first PC explains only a little more than the rest,
    i.e. the residual variance is spread roughly evenly.

    Parameters
    ----------
    specific_returns : pd.DataFrame
        Wide residual matrix (dates × tickers) from factor_returns.build_factor_returns().
    n_components : int
        Number of principal components to report.
    min_obs : int
        Minimum non-NaN observations required for a ticker to be included.

    Returns
    -------
    pd.DataFrame
        One row per component: [component, explained_variance_ratio, cumulative].
    """
    from sklearn.decomposition import PCA

    # Keep tickers with enough history, then drop remaining NaN rows.
    good = specific_returns.columns[specific_returns.notna().sum() >= min_obs]
    data = specific_returns[good].dropna(how="any")

    if data.shape[0] < 10 or data.shape[1] < 2:
        log.warning("pca_on_residuals: not enough clean data (shape=%s).", data.shape)
        return pd.DataFrame(columns=["component", "explained_variance_ratio", "cumulative"])

    k = int(min(n_components, data.shape[1], data.shape[0] - 1))
    pca = PCA(n_components=k)
    pca.fit(data.values)

    evr = pca.explained_variance_ratio_
    out = pd.DataFrame({
        "component": [f"PC{i + 1}" for i in range(k)],
        "explained_variance_ratio": evr,
        "cumulative": np.cumsum(evr),
    })

    top = evr[0] if len(evr) else np.nan
    if top > 0.30:
        log.warning(
            "pca_on_residuals: PC1 explains %.1f%% of residual variance — the "
            "residuals are NOT purely idiosyncratic; consider adding a factor "
            "(e.g. sector or a market factor).", 100 * top,
        )
    else:
        log.info("pca_on_residuals: PC1 explains %.1f%% — residuals look idiosyncratic.", 100 * top)

    return out


# ---------------------------------------------------------------------------
# Smoke test  (run: python -m models.risk_model)  — no network required
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    rng = np.random.default_rng(0)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    factors = ["momentum", "value", "size", "quality"]
    tickers = [f"STK{i:02d}" for i in range(25)]
    K, N = len(factors), len(tickers)

    # Synthetic exposures B (N × K), z-score-like.
    B = pd.DataFrame(rng.standard_normal((N, K)), index=tickers, columns=factors)

    # Synthetic annualised factor covariance Σ_F (K × K), PD.
    A = rng.standard_normal((K, K))
    Sigma_F = pd.DataFrame(A @ A.T / 50.0, index=factors, columns=factors)

    # Synthetic annualised specific variance (diagonal of Δ).
    spec = pd.Series(0.04 + 0.02 * rng.random(N), index=tickers)

    # Equal-weight long-only portfolio.
    w = pd.Series(np.ones(N) / N, index=tickers)

    print("--- build_asset_covariance ---")
    Sigma = build_asset_covariance(B, Sigma_F, spec)
    print(f"Σ shape: {Sigma.shape}, symmetric: {np.allclose(Sigma.values, Sigma.values.T)}, "
          f"PD: {np.all(np.linalg.eigvalsh(Sigma.values) > 0)}")

    print("\n--- decompose_portfolio_risk ---")
    rd = decompose_portfolio_risk(w, B, Sigma_F, spec)
    print(rd.summary())

    # Sanity: factor variance + specific variance == total variance
    assert abs(rd.factor_vol**2 + rd.specific_vol**2 - rd.total_vol**2) < 1e-9
    # Sanity: Euler risk contributions sum to total vol
    assert abs(rd.risk_contrib.sum() - rd.total_vol) < 1e-8

    print("\n--- marginal_contribution_to_risk ---")
    mctr = marginal_contribution_to_risk(w, Sigma)
    print(mctr.head().round(6).to_string())
    assert abs(mctr["risk_contribution"].sum() - rd.total_vol) < 1e-8

    print("\n--- pca_on_residuals ---")
    resid = pd.DataFrame(rng.standard_normal((300, N)) * 0.01,
                         index=pd.date_range("2021-01-01", periods=300, freq="B"),
                         columns=tickers)
    print(pca_on_residuals(resid).round(4).to_string(index=False))

    print("\nAll checks passed.")
    sys.exit(0)
