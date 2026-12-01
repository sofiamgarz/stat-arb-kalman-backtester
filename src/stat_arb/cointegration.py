from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CointegrationReport:
    ols_beta: float
    ols_alpha: float
    adf_stat: float
    is_cointegrated_5pct: bool
    half_life_days: float
    hurst_exponent: float


def fit_ols_pair(x: np.ndarray, y: np.ndarray) -> tuple[float, float, np.ndarray]:
    """OLS regression y = beta * x + alpha + eps."""
    design = np.column_stack([x, np.ones_like(x)])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    beta, alpha = float(coef[0]), float(coef[1])
    resid = y - (beta * x + alpha)
    return beta, alpha, resid


def adf_test_statistic(series: np.ndarray, max_lags: int = 1) -> float:
    """Augmented Dickey-Fuller t-statistic with intercept and `max_lags` differenced lags."""
    s = np.asarray(series, dtype=np.float64)
    ds = np.diff(s)
    n = len(ds) - max_lags
    y = ds[max_lags:]

    cols = [np.ones(n), s[max_lags : max_lags + n]]
    for lag in range(1, max_lags + 1):
        cols.append(ds[max_lags - lag : max_lags - lag + n])
    x_mat = np.column_stack(cols)

    coef, *_ = np.linalg.lstsq(x_mat, y, rcond=None)
    resid = y - x_mat @ coef
    dof = max(1, n - x_mat.shape[1])
    sigma2 = float(np.dot(resid, resid)) / dof
    cov = sigma2 * np.linalg.pinv(x_mat.T @ x_mat)
    se_gamma = math.sqrt(max(float(cov[1, 1]), 1e-18))
    return float(coef[1] / se_gamma)


def estimate_half_life(spread: np.ndarray) -> float:
    """Estimate Ornstein-Uhlenbeck mean-reversion half-life via AR(1) regression."""
    s_prev = spread[:-1]
    ds = np.diff(spread)
    design = np.column_stack([s_prev, np.ones_like(s_prev)])
    coef, *_ = np.linalg.lstsq(design, ds, rcond=None)
    lam = float(coef[0])
    if lam >= -1e-9:
        return float("inf")
    return float(-math.log(2.0) / lam)


def estimate_hurst(series: np.ndarray, max_lag: int = 20) -> float:
    """Variance-ratio Hurst exponent estimate (< 0.5 indicates mean reversion)."""
    lags = np.arange(2, max_lag + 1)
    tau = [float(np.std(series[lag:] - series[:-lag])) for lag in lags]
    slope = float(np.polyfit(np.log(lags), np.log(np.maximum(tau, 1e-12)), 1)[0])
    return slope


def engle_granger_diagnostics(x: np.ndarray, y: np.ndarray) -> CointegrationReport:
    """Run two-step Engle-Granger cointegration test with MacKinnon 5% critical value (-3.34)."""
    beta, alpha, resid = fit_ols_pair(x, y)
    adf = adf_test_statistic(resid, max_lags=1)
    hl = estimate_half_life(resid)
    hurst = estimate_hurst(resid)
    return CointegrationReport(
        ols_beta=round(beta, 5),
        ols_alpha=round(alpha, 5),
        adf_stat=round(adf, 4),
        is_cointegrated_5pct=(adf < -3.34),
        half_life_days=round(hl, 2),
        hurst_exponent=round(hurst, 4),
    )
