"""
backtest/stress_test.py
=======================
Portfolio stress testing for the factor-risk-model.

Three complementary views of tail risk:

  1. Monte Carlo VaR / CVaR
     Draw many correlated factor-return shocks from the (Cholesky-decomposed)
     factor covariance, propagate them through the portfolio's factor exposures
     plus its specific risk, and read the loss distribution's tails.
     VaR_q  = the q-quantile loss.
     CVaR_q = the average loss *beyond* VaR_q (a.k.a. Expected Shortfall) — the
              coherent risk measure regulators and serious risk desks prefer.

  2. Historical scenario replay
     Apply the factor moves observed in named historical episodes (2008 GFC,
     2020 COVID crash, 2022 rate shock) to today's portfolio and report the
     implied P&L.  This answers "what would this book have done in 2008?".

  3. Factor attribution of a shock
     Decompose any factor-shock P&L into the contribution of each factor, so you
     can see *which* exposure is driving the loss.

Everything keys off the same factor-model objects the rest of the project
produces: the factor covariance Σ_F, the exposure matrix B, and the specific
variances Δ.

Statistical models used
-----------------------
  Cholesky-based Monte Carlo   — correlated shock generation
  VaR / CVaR (Expected Shortfall)
  Scenario analysis / factor attribution

Dependencies
------------
    pip install pandas numpy scipy
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Illustrative factor shocks (in annualised-return space) for named episodes.
# These are stylised defaults; override with your own calibrated numbers.
HISTORICAL_SCENARIOS: dict[str, dict[str, float]] = {
    "2008_GFC":       {"momentum": -0.35, "value": -0.20, "size": -0.15, "quality": +0.10},
    "2020_COVID":     {"momentum": +0.05, "value": -0.30, "size": -0.20, "quality": +0.15},
    "2022_rate_shock":{"momentum": -0.15, "value": +0.20, "size": -0.10, "quality": -0.05},
}


@dataclass
class VaRResult:
    var_95: float
    var_99: float
    cvar_95: float
    cvar_99: float
    mean_pnl: float
    n_sims: int

    def summary(self) -> str:
        return (
            f"Monte Carlo tail risk ({self.n_sims:,} sims, horizon-scaled)\n"
            f"  mean P&L : {self.mean_pnl:+.4%}\n"
            f"  VaR  95% : {self.var_95:.4%}     CVaR 95% : {self.cvar_95:.4%}\n"
            f"  VaR  99% : {self.var_99:.4%}     CVaR 99% : {self.cvar_99:.4%}"
        )


# ---------------------------------------------------------------------------
# Monte Carlo VaR / CVaR
# ---------------------------------------------------------------------------

def monte_carlo_var(
    weights: pd.Series,
    exposures: pd.DataFrame,
    factor_cov: pd.DataFrame,
    specific_var: pd.Series,
    n_sims: int = 10_000,
    horizon_days: int = 1,
    seed: int = 0,
) -> VaRResult:
    """
    Monte Carlo VaR/CVaR under the factor model.

    Portfolio return  r_p = xᵀ f + Σ_i w_i u_i
    where x = Bᵀw are the portfolio's factor exposures, f ~ N(0, Σ_F) are the
    factor shocks (drawn via Cholesky), and u_i ~ N(0, Δ_ii) are independent
    specific shocks.

    Covariances are assumed annualised (as produced by covariance.py); we scale
    to the requested horizon by (horizon_days / 252).

    Returns
    -------
    VaRResult   (VaR/CVaR reported as positive loss magnitudes)
    """
    rng = np.random.default_rng(seed)

    factors = [f for f in exposures.columns if f in factor_cov.index]
    B = exposures[factors].dropna(how="any")
    common = [t for t in weights.index if t in B.index
              and t in specific_var.index and np.isfinite(specific_var.get(t, np.nan))]
    if len(common) < 2:
        raise ValueError("Fewer than 2 assets common to weights/exposures/specific_var.")

    w = weights.loc[common].values.astype(float)
    B = B.loc[common]
    x = B.values.T @ w                                   # portfolio factor exposures
    scale = horizon_days / 252.0

    # Factor shocks via Cholesky of (horizon-scaled) factor covariance.
    Sigma_F = factor_cov.loc[factors, factors].values * scale
    Sigma_F = (Sigma_F + Sigma_F.T) / 2.0
    L = _safe_cholesky(Sigma_F)
    f = rng.standard_normal((n_sims, len(factors))) @ L.T          # (sims × K)
    factor_pnl = f @ x                                             # (sims,)

    # Specific shocks (independent across names).
    spec_sd = np.sqrt(specific_var.loc[common].values * scale)
    u = rng.standard_normal((n_sims, len(common))) * spec_sd
    specific_pnl = u @ w

    pnl = factor_pnl + specific_pnl
    losses = -pnl

    var_95 = float(np.quantile(losses, 0.95))
    var_99 = float(np.quantile(losses, 0.99))
    cvar_95 = float(losses[losses >= var_95].mean())
    cvar_99 = float(losses[losses >= var_99].mean())

    res = VaRResult(var_95, var_99, cvar_95, cvar_99, float(pnl.mean()), n_sims)
    log.info("monte_carlo_var:\n%s", res.summary())
    return res


# ---------------------------------------------------------------------------
# Historical scenario replay
# ---------------------------------------------------------------------------

def historical_scenarios(
    weights: pd.Series,
    exposures: pd.DataFrame,
    scenarios: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    """
    Apply named historical factor shocks to the portfolio and report P&L.

    Parameters
    ----------
    weights : pd.Series
        Portfolio weights.
    exposures : pd.DataFrame
        Factor exposure matrix B (N × K).
    scenarios : dict | None
        {scenario_name: {factor: shock}}.  Defaults to HISTORICAL_SCENARIOS.

    Returns
    -------
    pd.DataFrame
        Indexed by scenario, columns = [<factor P&L per factor…>, total_pnl],
        sorted by total_pnl ascending (worst first).
    """
    scenarios = scenarios or HISTORICAL_SCENARIOS
    factors = list(exposures.columns)

    common = [t for t in weights.index if t in exposures.index]
    w = weights.loc[common]
    B = exposures.loc[common, factors].fillna(0.0)
    x = pd.Series(B.values.T @ w.values, index=factors)   # portfolio factor exposures

    rows = []
    for name, shock in scenarios.items():
        contrib = {f: x.get(f, 0.0) * shock.get(f, 0.0) for f in factors}
        row = {f: contrib[f] for f in factors}
        row["total_pnl"] = sum(contrib.values())
        row["scenario"] = name
        rows.append(row)

    out = pd.DataFrame(rows).set_index("scenario").sort_values("total_pnl")
    log.info("historical_scenarios: worst = %s (%.2f%%)",
             out.index[0], 100 * out["total_pnl"].iloc[0])
    return out


def factor_attribution(
    weights: pd.Series,
    exposures: pd.DataFrame,
    factor_shock: dict[str, float],
) -> pd.Series:
    """
    Attribute a single factor-shock P&L to each factor.

        pnl_k = (Bᵀw)_k · shock_k

    Returns a Series indexed by factor with a "total" entry appended — useful
    for a waterfall chart of a stress event.
    """
    factors = list(exposures.columns)
    common = [t for t in weights.index if t in exposures.index]
    w = weights.loc[common]
    B = exposures.loc[common, factors].fillna(0.0)
    x = pd.Series(B.values.T @ w.values, index=factors)

    attrib = pd.Series({f: x.get(f, 0.0) * factor_shock.get(f, 0.0) for f in factors})
    attrib["total"] = attrib.sum()
    return attrib


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _safe_cholesky(Sigma: np.ndarray) -> np.ndarray:
    """Cholesky factor, repairing tiny non-PD-ness by flooring eigenvalues."""
    try:
        return np.linalg.cholesky(Sigma)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(Sigma)
        vals = np.maximum(vals, 1e-12)
        repaired = (vecs * vals) @ vecs.T
        return np.linalg.cholesky((repaired + repaired.T) / 2.0)


# ---------------------------------------------------------------------------
# Smoke test  (run: python -m backtest.stress_test)  — no network required
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    rng = np.random.default_rng(5)

    factors = ["momentum", "value", "size", "quality"]
    tickers = [f"STK{i:02d}" for i in range(30)]
    N, K = len(tickers), len(factors)

    B = pd.DataFrame(rng.standard_normal((N, K)), index=tickers, columns=factors)
    A = rng.standard_normal((K, K))
    Sigma_F = pd.DataFrame((A @ A.T) / 40.0, index=factors, columns=factors)
    spec = pd.Series(0.03 + 0.02 * rng.random(N), index=tickers)
    w = pd.Series(np.ones(N) / N, index=tickers)

    print("--- Monte Carlo VaR/CVaR ---")
    var = monte_carlo_var(w, B, Sigma_F, spec, n_sims=10_000, horizon_days=21, seed=1)
    print(var.summary())
    assert var.cvar_99 >= var.var_99 >= var.var_95 > 0

    print("\n--- Historical scenarios ---")
    hs = historical_scenarios(w, B)
    print(hs.round(4).to_string())

    print("\n--- Factor attribution (2008 GFC) ---")
    attr = factor_attribution(w, B, HISTORICAL_SCENARIOS["2008_GFC"])
    print(attr.round(4).to_string())
    assert abs(attr["total"] - attr.drop("total").sum()) < 1e-9

    print("\nAll checks passed.")
    sys.exit(0)
