from __future__ import annotations

import numpy as np

from stat_arb.backtest import BacktestConfig, backtest_pairs_strategy
from stat_arb.cointegration import engle_granger_diagnostics
from stat_arb.data import generate_cointegrated_pair
from stat_arb.kalman import run_kalman_hedge_filter


def test_cointegration_diagnostics_detect_stationary_spread() -> None:
    pair = generate_cointegrated_pair(n_days=600, seed=42, regime_shift=False)
    diag = engle_granger_diagnostics(pair.x, pair.y)
    assert diag.is_cointegrated_5pct is True
    assert abs(diag.ols_beta - 1.35) < 0.05
    assert 4.0 < diag.half_life_days < 35.0
    assert diag.hurst_exponent < 0.45


def test_kalman_tracks_drifting_beta_and_is_strictly_causal() -> None:
    pair = generate_cointegrated_pair(n_days=500, seed=101, regime_shift=True)
    kf1 = run_kalman_hedge_filter(pair.x, pair.y, delta=2e-5, obs_var=0.8)

    # Check tracking accuracy after warmup
    rmse = float(np.sqrt(np.mean((kf1.betas[80:] - pair.true_beta[80:]) ** 2)))
    assert rmse < 0.12

    # Causality check: perturbing future prices after t=250 must not affect estimates at t<=250
    y_mut = pair.y.copy()
    y_mut[251:] += 500.0
    kf2 = run_kalman_hedge_filter(pair.x, y_mut, delta=2e-5, obs_var=0.8)
    assert np.allclose(kf1.betas[:251], kf2.betas[:251], atol=1e-15)
    assert np.allclose(kf1.z_scores[:251], kf2.z_scores[:251], atol=1e-15)


def test_backtest_cost_drag_and_zero_signal_behavior() -> None:
    pair = generate_cointegrated_pair(n_days=400, seed=7, regime_shift=False)
    kf = run_kalman_hedge_filter(pair.x, pair.y)

    zero_bt = backtest_pairs_strategy(
        pair.x, pair.y, kf.betas, np.zeros_like(kf.z_scores), BacktestConfig(entry_z=2.0)
    )
    assert zero_bt.num_trades == 0
    assert np.allclose(zero_bt.equity_curve, 1.0)

    bt0 = backtest_pairs_strategy(
        pair.x, pair.y, kf.betas, kf.z_scores, BacktestConfig(cost_bps_per_leg=0.0)
    )
    bt5 = backtest_pairs_strategy(
        pair.x, pair.y, kf.betas, kf.z_scores, BacktestConfig(cost_bps_per_leg=5.0)
    )
    assert bt5.ann_return < bt0.ann_return
    assert bt5.total_cost_paid > 0.0
