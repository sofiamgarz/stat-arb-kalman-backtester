from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stat_arb.backtest import BacktestConfig, backtest_pairs_strategy
from stat_arb.cointegration import engle_granger_diagnostics, fit_ols_pair
from stat_arb.data import generate_cointegrated_pair
from stat_arb.kalman import run_kalman_hedge_filter


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    (root / "data").mkdir(exist_ok=True)
    (root / "figures").mkdir(exist_ok=True)

    # 1. Stationary pair export for R cross-verification
    stat_pair = generate_cointegrated_pair(n_days=600, seed=42, regime_shift=False)
    pd.DataFrame({"x": stat_pair.x, "y": stat_pair.y}).to_csv(
        root / "data" / "sample_pair.csv", index=False
    )
    diag = engle_granger_diagnostics(stat_pair.x, stat_pair.y)
    print(
        f"Stationary Pair | OLS beta={diag.ols_beta:.5f} | OLS alpha={diag.ols_alpha:.5f} | "
        f"ADF={diag.adf_stat:.4f} (coint={diag.is_cointegrated_5pct}) | "
        f"Half-Life={diag.half_life_days:.2f}d | Hurst={diag.hurst_exponent:.3f}"
    )

    # 2. Regime-shift pair: Static OLS (train first 200 days) vs Online Kalman Filter
    pair = generate_cointegrated_pair(n_days=750, seed=101, regime_shift=True)
    split = 200
    ols_beta, ols_alpha, train_resid = fit_ols_pair(pair.x[:split], pair.y[:split])
    ols_spread = pair.y - (ols_beta * pair.x + ols_alpha)
    ols_z = (ols_spread - float(np.mean(train_resid))) / max(float(np.std(train_resid)), 1e-9)
    ols_betas = np.full(len(pair.x), ols_beta)

    kf = run_kalman_hedge_filter(pair.x, pair.y, delta=1e-5, obs_var=0.6)

    cfg = BacktestConfig(
        entry_z=1.35, exit_z=0.2, stop_z=4.5, cost_bps_per_leg=3.0, warmup_days=200
    )
    bt_ols = backtest_pairs_strategy(pair.x, pair.y, ols_betas, ols_z, cfg)
    bt_kf = backtest_pairs_strategy(pair.x, pair.y, kf.betas, kf.z_scores, cfg)

    print(
        f"Static OLS   | AnnRet={bt_ols.ann_return * 100:.2f}% | Sharpe={bt_ols.sharpe:.2f} | "
        f"MaxDD={bt_ols.max_drawdown * 100:.2f}% | Trades={bt_ols.num_trades}"
    )
    print(
        f"Kalman Filter| AnnRet={bt_kf.ann_return * 100:.2f}% | Sharpe={bt_kf.sharpe:.2f} | "
        f"MaxDD={bt_kf.max_drawdown * 100:.2f}% | Trades={bt_kf.num_trades} | "
        f"WinRate={bt_kf.win_rate * 100:.1f}%"
    )

    fig, axes = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True)
    axes[0].plot(pair.dates, pair.true_beta, "k--", label="True Time-Varying $\\beta_t$")
    axes[0].plot(pair.dates, kf.betas, color="#2563eb", label="Kalman Filtered $\\hat{\\beta}_t$")
    axes[0].axhline(
        ols_beta, color="#dc2626", linestyle=":", label=f"Static OLS $\\beta$ ({ols_beta:.2f})"
    )
    axes[0].set_ylabel("Hedge Ratio $\\beta_t$")
    axes[0].set_title("Dynamic Hedge Ratio Tracking Under Regime Shift")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        pair.dates,
        bt_kf.equity_curve,
        color="#059669",
        label=f"Kalman Filter (Sharpe={bt_kf.sharpe:.2f})",
    )
    axes[1].plot(
        pair.dates,
        bt_ols.equity_curve,
        color="#dc2626",
        label=f"Static OLS (Sharpe={bt_ols.sharpe:.2f})",
    )
    axes[1].set_ylabel("Cumulative Equity")
    axes[1].set_title("Net-of-Cost Equity Curve (3 bps/leg)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(root / "figures" / "kalman_vs_ols.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
