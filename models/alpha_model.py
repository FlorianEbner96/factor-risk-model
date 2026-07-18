"""
models/alpha_model.py
=====================
Idiosyncratic alpha model for the factor-risk-model.

The risk model explains systematic risk.  What is left over — the specific
returns ε_i(t) — is by construction orthogonal to the factor exposures.  The
question this module asks is whether there is any *predictable* structure left
in those residuals that a small non-linear model can capture where a linear
model cannot.

    features  : the stock's factor exposures at date t   (momentum, value, size, quality)
    target    : the stock's specific return over t → t+1  (the residual, not the raw return)

Two models are compared under an identical, strictly out-of-sample protocol:
  1. OLS benchmark      — the linear baseline.
  2. MLP (32 → 16 → 1)  — two hidden layers, ReLU, dropout 0.3, the non-linear
                          challenger.

Evaluation is walk-forward: train on an expanding history of rebalancing dates,
predict the next date, never peeking ahead.  We report out-of-sample IC (rank
correlation of prediction vs realised residual) and MSE for each model — IC is
what actually matters for a tradable signal.

Why predict the *residual* and not the raw return?
--------------------------------------------------
Predicting raw returns just re-discovers the factors.  Predicting the residual
isolates genuinely new, non-factor alpha — the only part worth trading on top of
a factor book.

Statistical models used
-----------------------
  OLS              — linear benchmark
  MLP + dropout    — non-linear residual-alpha model (PyTorch)
  Spearman IC      — out-of-sample signal quality metric

Dependencies
------------
    pip install pandas numpy scipy scikit-learn torch
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

log = logging.getLogger(__name__)

FACTOR_FEATURES = ["momentum", "value", "size", "quality"]


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------

def prepare_alpha_dataset(
    exposures_panel: pd.DataFrame,
    specific_returns: pd.DataFrame,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """
    Join factor exposures (features) to next-period specific returns (target).

    Parameters
    ----------
    exposures_panel : pd.DataFrame
        Long-form panel [date, ticker, momentum, value, size, quality] from
        factor_construction.build_factor_exposures().
    specific_returns : pd.DataFrame
        Wide residual matrix (rebal_date × ticker) from
        factor_returns.build_factor_returns().  The value at (date, ticker) is
        the residual realised over the period *starting* at `date`, so it is the
        correct forward target for features known at `date`.
    features : list[str] | None
        Feature column names.  Defaults to the four factor exposures.

    Returns
    -------
    pd.DataFrame
        Tidy dataset [date, ticker, <features…>, target], sorted by date.
    """
    features = features or [f for f in FACTOR_FEATURES if f in exposures_panel.columns]

    # Long-form target: (date, ticker) -> specific return.
    tgt = (
        specific_returns
        .reset_index()
        .melt(id_vars=specific_returns.index.name or "index",
              var_name="ticker", value_name="target")
        .rename(columns={specific_returns.index.name or "index": "date"})
    )
    tgt["date"] = pd.to_datetime(tgt["date"])

    panel = exposures_panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])

    data = panel.merge(tgt, on=["date", "ticker"], how="inner")
    data = data.dropna(subset=features + ["target"]).sort_values("date").reset_index(drop=True)
    log.info("prepare_alpha_dataset: %d rows, %d features, %d dates.",
             len(data), len(features), data["date"].nunique())
    return data


# ---------------------------------------------------------------------------
# PyTorch MLP
# ---------------------------------------------------------------------------

def _build_mlp(n_features: int, dropout: float = 0.3):
    """Construct the 32 → 16 → 1 MLP with ReLU activations and dropout."""
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(n_features, 32),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(16, 1),
    )


def _train_mlp(X: np.ndarray, y: np.ndarray, dropout: float, epochs: int, seed: int):
    """Train the MLP on standardised features; return (model, x_mean, x_std)."""
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)

    x_mean, x_std = X.mean(axis=0), X.std(axis=0) + 1e-8
    Xs = (X - x_mean) / x_std

    Xt = torch.tensor(Xs, dtype=torch.float32)
    yt = torch.tensor(y.reshape(-1, 1), dtype=torch.float32)

    model = _build_mlp(X.shape[1], dropout=dropout)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.MSELoss()

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(Xt)
        loss = loss_fn(pred, yt)
        loss.backward()
        opt.step()

    return model, x_mean, x_std


def _predict_mlp(model, x_mean, x_std, X: np.ndarray) -> np.ndarray:
    import torch

    model.eval()
    Xs = (X - x_mean) / x_std
    with torch.no_grad():
        pred = model(torch.tensor(Xs, dtype=torch.float32)).numpy().ravel()
    return pred


# ---------------------------------------------------------------------------
# Walk-forward evaluation
# ---------------------------------------------------------------------------

@dataclass
class WalkForwardResult:
    predictions: pd.DataFrame          # [date, ticker, target, pred_ols, pred_mlp]
    per_date_ic: pd.DataFrame          # [date, ic_ols, ic_mlp]
    summary: pd.DataFrame              # model × [mean_ic, ic_ir, hit_rate, mse]

    def __str__(self) -> str:
        return "Walk-forward alpha evaluation\n" + self.summary.to_string()


def walk_forward_validate(
    dataset: pd.DataFrame,
    features: list[str] | None = None,
    min_train_dates: int = 24,
    dropout: float = 0.3,
    epochs: int = 300,
    seed: int = 0,
) -> WalkForwardResult:
    """
    Expanding-window walk-forward comparison of OLS vs the MLP.

    For each rebalancing date d beyond the burn-in:
        train on all rows with date < d, predict the cross-section at date d.
    Predictions are pooled and scored by out-of-sample IC (Spearman rank
    correlation between prediction and realised residual) at each date.

    Parameters
    ----------
    dataset : pd.DataFrame
        Output of prepare_alpha_dataset().
    features : list[str] | None
        Feature columns (defaults to the factor exposures present).
    min_train_dates : int
        Number of initial dates used purely for training before scoring starts.
    dropout : float
        MLP dropout probability (spec: 0.3).
    epochs : int
        Training epochs per refit.
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    WalkForwardResult
    """
    features = features or [f for f in FACTOR_FEATURES if f in dataset.columns]
    dates = sorted(dataset["date"].unique())
    if len(dates) <= min_train_dates + 1:
        raise ValueError(
            f"Need > {min_train_dates + 1} distinct dates, got {len(dates)}."
        )

    try:
        import torch  # noqa: F401
        have_torch = True
    except ImportError:
        have_torch = False
        log.warning("PyTorch not installed — MLP disabled, reporting OLS only. "
                    "Install with: pip install torch")

    pred_rows, ic_rows = [], []

    for d in dates[min_train_dates:]:
        train = dataset[dataset["date"] < d]
        test = dataset[dataset["date"] == d]
        if len(train) < 50 or len(test) < 8:
            continue

        Xtr, ytr = train[features].values, train["target"].values
        Xte, yte = test[features].values, test["target"].values

        # OLS benchmark (closed form with intercept).
        beta = _ols_fit(Xtr, ytr)
        pred_ols = _ols_predict(Xte, beta)

        # MLP challenger.
        if have_torch:
            model, xm, xs = _train_mlp(Xtr, ytr, dropout=dropout, epochs=epochs, seed=seed)
            pred_mlp = _predict_mlp(model, xm, xs, Xte)
        else:
            pred_mlp = np.full(len(yte), np.nan)

        for tkr, tgt, po, pm in zip(test["ticker"].values, yte, pred_ols, pred_mlp):
            pred_rows.append({"date": d, "ticker": tkr, "target": tgt,
                              "pred_ols": po, "pred_mlp": pm})

        ic_rows.append({
            "date": d,
            "ic_ols": _safe_ic(pred_ols, yte),
            "ic_mlp": _safe_ic(pred_mlp, yte),
        })

    predictions = pd.DataFrame(pred_rows)
    per_date_ic = pd.DataFrame(ic_rows)
    summary = _summarise(predictions, per_date_ic, have_torch)

    log.info("walk_forward_validate:\n%s", summary.to_string())
    return WalkForwardResult(predictions=predictions, per_date_ic=per_date_ic, summary=summary)


# ---------------------------------------------------------------------------
# OLS benchmark helpers
# ---------------------------------------------------------------------------

def _ols_fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    Xa = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(Xa, y, rcond=None)
    return beta


def _ols_predict(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    Xa = np.column_stack([np.ones(len(X)), X])
    return Xa @ beta


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _safe_ic(pred: np.ndarray, actual: np.ndarray) -> float:
    """Spearman rank IC, robust to NaNs and degenerate cross-sections."""
    mask = np.isfinite(pred) & np.isfinite(actual)
    if mask.sum() < 5 or np.std(pred[mask]) == 0:
        return np.nan
    ic, _ = stats.spearmanr(pred[mask], actual[mask])
    return ic


def _summarise(predictions: pd.DataFrame, ic: pd.DataFrame, have_torch: bool) -> pd.DataFrame:
    rows = []
    models = [("ols", "pred_ols", "ic_ols")]
    if have_torch:
        models.append(("mlp", "pred_mlp", "ic_mlp"))

    for name, pcol, iccol in models:
        ics = ic[iccol].dropna()
        if predictions.empty:
            mse = np.nan
        else:
            err = (predictions[pcol] - predictions["target"]).dropna()
            mse = float((err ** 2).mean()) if len(err) else np.nan
        mean_ic = ics.mean() if len(ics) else np.nan
        std_ic = ics.std() if len(ics) else np.nan
        rows.append({
            "model": name,
            "mean_ic": round(mean_ic, 4) if pd.notna(mean_ic) else np.nan,
            "ic_ir": round(mean_ic / std_ic, 3) if std_ic and std_ic > 0 else np.nan,
            "hit_rate_pct": round(100 * (ics > 0).mean(), 1) if len(ics) else np.nan,
            "mse": mse,
        })
    return pd.DataFrame(rows).set_index("model")


# ---------------------------------------------------------------------------
# Smoke test  (run: python -m models.alpha_model)  — no network required
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    rng = np.random.default_rng(3)

    # Build a synthetic panel where the residual has a mild NON-LINEAR dependence
    # on the features, so the MLP has a real chance to beat OLS.
    dates = pd.date_range("2019-01-31", periods=48, freq="ME")
    tickers = [f"STK{i:02d}" for i in range(40)]
    rows_panel, resid = [], {}
    for d in dates:
        z = rng.standard_normal((len(tickers), 4))
        # non-linear signal: interaction + squared term, plus noise
        signal = 0.02 * (z[:, 0] * z[:, 1]) + 0.015 * (z[:, 2] ** 2 - 1)
        eps = signal + 0.05 * rng.standard_normal(len(tickers))
        for i, tkr in enumerate(tickers):
            rows_panel.append({"date": d, "ticker": tkr,
                               "momentum": z[i, 0], "value": z[i, 1],
                               "size": z[i, 2], "quality": z[i, 3]})
        resid[d] = pd.Series(eps, index=tickers)

    panel = pd.DataFrame(rows_panel)
    spec = pd.DataFrame(resid).T
    spec.index.name = "date"

    ds = prepare_alpha_dataset(panel, spec)
    print(f"Dataset: {ds.shape}")

    res = walk_forward_validate(ds, min_train_dates=18, epochs=150, seed=1)
    print("\n" + str(res))

    assert not res.summary.empty
    print("\nAll checks passed.")
    sys.exit(0)
