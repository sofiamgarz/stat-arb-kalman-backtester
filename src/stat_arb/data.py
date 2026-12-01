from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PairDataset:
    dates: pd.DatetimeIndex
    x: np.ndarray
    y: np.ndarray
    true_beta: np.ndarray
    true_alpha: np.ndarray


def generate_cointegrated_pair(
    n_days: int = 750,
    seed: int = 42,
    regime_shift: bool = True,
) -> PairDataset:
    """Simulate a realistic cointegrated equity pair with OU spread and optional beta drift."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)

    # Geometric random walk for leg X
    x_rets = rng.normal(0.0002, 0.012, size=n_days)
    x = 100.0 * np.exp(np.cumsum(x_rets))

    # Time-varying hedge ratio (smooth drift + mid-sample regime shift)
    t = np.linspace(0.0, 1.0, n_days)
    if regime_shift:
        beta = 1.25 + 0.35 * np.tanh(8.0 * (t - 0.5)) + 0.08 * np.sin(2.0 * math.pi * t)
    else:
        beta = np.full(n_days, 1.35, dtype=np.float64)
    alpha = np.full(n_days, 10.0, dtype=np.float64)

    # Mean-reverting Ornstein-Uhlenbeck spread (half-life ~ 12 trading days)
    theta = math.log(2.0) / 12.0
    phi = math.exp(-theta)
    sigma_eps = 1.15 * math.sqrt(1.0 - phi * phi)
    spread = np.zeros(n_days, dtype=np.float64)
    for i in range(1, n_days):
        spread[i] = phi * spread[i - 1] + sigma_eps * rng.standard_normal()

    y = alpha + beta * x + spread
    return PairDataset(dates=dates, x=x, y=y, true_beta=beta, true_alpha=alpha)
