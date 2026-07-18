"""
backtest/portfolio.py
=====================
Mean-variance portfolio optimisation for the factor-risk-model.

Given expected returns (alpha) and the factor-model asset covariance
Σ = B·Σ_F·B' + Δ (from models.risk_model.build_asset_covariance), this module
solves a constrained mean-variance problem with cvxpy:

    maximise    wᵀ μ  −  (λ/2) · wᵀ Σ w  −  κ · ||w − w_prev||₁
    subject to  Σ w = 1              (fully invested; optional)
                w_min ≤ w ≤ w_max    (position limits)
                |Bᵀ w − x_target| ≤ x_tol   (factor-exposure constraints, optional)

The third term in the objective is a linear (L1) transaction-cost / turnover
penalty against the previous weights — the single most important thing that
separates a backtest that looks good on paper from one that survives real costs.

Factor-exposure constraints are the feature a factor-risk desk cares about:
they let you, e.g., build a portfolio that is momentum-neutral, or cap size
exposure, expressed directly in factor space via B.

Statistical / numerical models used
------------------------------------
  Convex quadratic programming (cvxpy)  — constrained mean-variance optimisation

Dependencies
------------
    pip install pandas numpy cvxpy
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class OptimisationResult:
    weights: pd.Series
    expected_return: float
    expected_vol: float
    turnover: float
    status: str
    factor_exposures: pd.Series | None = None

    def summary(self) -> str:
        s = [
            f"status            : {self.status}",
            f"expected return   : {self.expected_return:+.4%}",
            f"expected vol      : {self.expected_vol:.4%}",
            f"turnover (L1/2)   : {self.turnover:.4%}",
            f"gross / net       : {self.weights.abs().sum():.3f} / {self.weights.sum():+.3f}",
        ]
        if self.factor_exposures is not None:
            s.append("factor exposures  : " +
                     ", ".join(f"{k}={v:+.2f}" for k, v in self.factor_exposures.items()))
        return "\n".join(s)


def optimise_mean_variance(
    expected_returns: pd.Series,
    asset_cov: pd.DataFrame,
    risk_aversion: float = 5.0,
    prev_weights: pd.Series | None = None,
    tcost_bps: float = 10.0,
    long_only: bool = True,
    fully_invested: bool = True,
    max_weight: float = 0.10,
    exposures: pd.DataFrame | None = None,
    factor_bounds: dict[str, tuple[float, float]] | None = None,
) -> OptimisationResult:
    """
    Solve the constrained mean-variance problem.

    Parameters
    ----------
    expected_returns : pd.Series
        Expected return (alpha) per ticker.  Can come from models.alpha_model.
    asset_cov : pd.DataFrame
        Asset covariance Σ (N × N), from models.risk_model.build_asset_covariance().
    risk_aversion : float
        λ in the objective.  Higher → more weight on risk, less on return.
    prev_weights : pd.Series | None
        Previous portfolio weights, for the turnover penalty.  If None, assumes
        starting from cash (all zeros).
    tcost_bps : float
        Linear transaction cost in basis points per unit of turnover (one-way).
        κ = tcost_bps / 10_000.
    long_only : bool
        If True, w ≥ 0.  If False, allow shorts (bounded by −max_weight).
    fully_invested : bool
        If True, Σ w = 1.  If False (market-neutral style), Σ w = 0 with a gross
        cap of 1.
    max_weight : float
        Per-name cap (and, for long-short, floor at −max_weight).
    exposures : pd.DataFrame | None
        Factor exposure matrix B (N × K) for factor-exposure constraints.
    factor_bounds : dict[str, (lo, hi)] | None
        Per-factor bounds on portfolio net exposure Bᵀw.  Requires `exposures`.

    Returns
    -------
    OptimisationResult
    """
    import cvxpy as cp

    # Align everything to a common ticker set.
    common = [t for t in expected_returns.index if t in asset_cov.index]
    common = [t for t in common if np.isfinite(expected_returns[t])]
    if len(common) < 2:
        raise ValueError("Need >= 2 aligned assets to optimise.")

    mu = expected_returns.loc[common].values.astype(float)
    Sigma = asset_cov.loc[common, common].values.astype(float)
    Sigma = (Sigma + Sigma.T) / 2.0
    n = len(common)

    if prev_weights is None:
        w_prev = np.zeros(n)
    else:
        w_prev = prev_weights.reindex(common).fillna(0.0).values

    kappa = tcost_bps / 10_000.0
    w = cp.Variable(n)

    objective = mu @ w - 0.5 * risk_aversion * cp.quad_form(w, cp.psd_wrap(Sigma)) \
        - kappa * cp.norm1(w - w_prev)

    constraints = []
    if fully_invested:
        constraints.append(cp.sum(w) == 1)
    else:
        constraints.append(cp.sum(w) == 0)
        constraints.append(cp.norm1(w) <= 1)   # gross cap

    if long_only:
        constraints.append(w >= 0)
        constraints.append(w <= max_weight)
    else:
        constraints.append(w <= max_weight)
        constraints.append(w >= -max_weight)

    # Factor-exposure constraints:  lo ≤ (Bᵀ w)_k ≤ hi
    if exposures is not None and factor_bounds:
        B = exposures.reindex(common).dropna(how="any")
        common_b = B.index.tolist()
        if len(common_b) == n:
            for factor, (lo, hi) in factor_bounds.items():
                if factor in B.columns:
                    expo = B[factor].values @ w
                    constraints += [expo >= lo, expo <= hi]
        else:
            log.warning("optimise_mean_variance: exposures missing for some assets — "
                        "factor constraints skipped.")

    prob = cp.Problem(cp.Maximize(objective), constraints)
    prob.solve()

    if w.value is None:
        raise RuntimeError(f"Optimiser failed with status: {prob.status}")

    w_opt = pd.Series(np.asarray(w.value).ravel(), index=common)
    w_opt[w_opt.abs() < 1e-6] = 0.0

    exp_ret = float(mu @ w_opt.values)
    exp_vol = float(np.sqrt(max(w_opt.values @ Sigma @ w_opt.values, 0.0)))
    turnover = float(0.5 * np.abs(w_opt.values - w_prev).sum())

    factor_expo = None
    if exposures is not None:
        B = exposures.reindex(common).dropna(how="any")
        if len(B) == n:
            factor_expo = pd.Series(B.values.T @ w_opt.values, index=B.columns)

    return OptimisationResult(
        weights=w_opt,
        expected_return=exp_ret,
        expected_vol=exp_vol,
        turnover=turnover,
        status=prob.status,
        factor_exposures=factor_expo,
    )


def equal_weight(tickers: list[str]) -> pd.Series:
    """Trivial 1/N benchmark portfolio."""
    if not tickers:
        return pd.Series(dtype=float)
    return pd.Series(1.0 / len(tickers), index=tickers)


# ---------------------------------------------------------------------------
# Smoke test  (run: python -m backtest.portfolio)  — no network required
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    rng = np.random.default_rng(11)

    factors = ["momentum", "value", "size", "quality"]
    tickers = [f"STK{i:02d}" for i in range(20)]
    N, K = len(tickers), len(factors)

    B = pd.DataFrame(rng.standard_normal((N, K)), index=tickers, columns=factors)
    A = rng.standard_normal((N, N))
    Sigma = pd.DataFrame((A @ A.T) / N * 0.1 + np.eye(N) * 0.03,
                         index=tickers, columns=tickers)
    alpha = pd.Series(rng.standard_normal(N) * 0.01, index=tickers)

    try:
        print("--- long-only, fully invested ---")
        res = optimise_mean_variance(alpha, Sigma, risk_aversion=8.0, max_weight=0.15)
        print(res.summary())
        assert abs(res.weights.sum() - 1.0) < 1e-4
        assert (res.weights >= -1e-6).all()

        print("\n--- momentum-neutral constraint ---")
        res2 = optimise_mean_variance(
            alpha, Sigma, risk_aversion=8.0, max_weight=0.15,
            exposures=B, factor_bounds={"momentum": (-0.05, 0.05)},
        )
        print(res2.summary())
        assert abs(res2.factor_exposures["momentum"]) <= 0.051 + 1e-6

        print("\n--- with turnover penalty ---")
        res3 = optimise_mean_variance(alpha, Sigma, prev_weights=res.weights, tcost_bps=50.0)
        print(res3.summary())
    except ImportError as exc:
        print(f"Skipping (missing dependency): {exc}")
        sys.exit(0)

    print("\nAll checks passed.")
    sys.exit(0)
