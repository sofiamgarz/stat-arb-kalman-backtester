from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BacktestConfig:
    entry_z: float = 1.6
    exit_z: float = 0.25
    stop_z: float = 4.0
    max_hold_days: int = 30
    cost_bps_per_leg: float = 3.0
    warmup_days: int = 30


@dataclass(frozen=True)
class BacktestResult:
    equity_curve: np.ndarray
    daily_returns: np.ndarray
    positions: np.ndarray
    ann_return: float
    ann_volatility: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    num_trades: int
    win_rate: float
    total_cost_paid: float


def backtest_pairs_strategy(
    x: np.ndarray,
    y: np.ndarray,
    betas: np.ndarray,
    z_scores: np.ndarray,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Event-driven pairs trading backtester with entry/exit/stop-loss and bps costs.

    Position +1 means long 1 unit of Y and short beta units of X (spread expected to rise);
    Position -1 means short 1 unit of Y and long beta units of X (spread expected to revert down).
    """
    cfg = config or BacktestConfig()
    n = len(x)
    cost_rate = cfg.cost_bps_per_leg / 10_000.0

    positions = np.zeros(n, dtype=np.int64)
    daily_rets = np.zeros(n, dtype=np.float64)

    pos = 0
    entry_beta = 1.0
    hold_days = 0
    trade_pnl = 0.0
    trade_pnls: list[float] = []
    total_cost = 0.0

    for t in range(1, n):
        # 1. Realize mark-to-market PnL from holding position from t-1 -> t
        notional = abs(y[t - 1]) + abs(entry_beta * x[t - 1])
        day_pnl = 0.0
        if pos != 0:
            dy = y[t] - y[t - 1]
            dx = x[t] - x[t - 1]
            day_pnl = pos * (dy - entry_beta * dx) / max(notional, 1e-9)
            trade_pnl += day_pnl
            hold_days += 1

        # 2. Decide next-day position based strictly on z_scores[t]
        new_pos = pos
        if t >= cfg.warmup_days:
            z = float(z_scores[t])
            if pos == 0:
                if z > cfg.entry_z:
                    new_pos = -1
                    entry_beta = float(betas[t])
                    hold_days = 0
                    trade_pnl = 0.0
                elif z < -cfg.entry_z:
                    new_pos = 1
                    entry_beta = float(betas[t])
                    hold_days = 0
                    trade_pnl = 0.0
            else:
                reverted = (pos == -1 and z <= cfg.exit_z) or (pos == 1 and z >= -cfg.exit_z)
                stopped = abs(z) >= cfg.stop_z or hold_days >= cfg.max_hold_days
                if reverted or stopped:
                    new_pos = 0
                    trade_pnls.append(trade_pnl)
                    hold_days = 0

        # 3. Apply transaction cost on position transitions (both legs)
        tx_cost = 0.0
        if new_pos != pos:
            legs_traded = abs(new_pos - pos) * 2.0
            tx_cost = legs_traded * cost_rate
            total_cost += tx_cost

        daily_rets[t] = day_pnl - tx_cost
        pos = new_pos
        positions[t] = pos

    if pos != 0:
        trade_pnls.append(trade_pnl)

    equity = np.cumprod(1.0 + daily_rets)
    active_rets = daily_rets[cfg.warmup_days :]
    ann_ret = float(np.mean(active_rets) * 252.0)
    ann_vol = float(np.std(active_rets, ddof=1) * np.sqrt(252.0))
    sharpe = ann_ret / max(ann_vol, 1e-12)

    down = active_rets[active_rets < 0.0]
    down_vol = float(np.std(down, ddof=1) * np.sqrt(252.0)) if len(down) > 1 else 1e-12
    sortino = ann_ret / max(down_vol, 1e-12)

    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / peak
    max_dd = float(np.min(dd))
    calmar = ann_ret / max(abs(max_dd), 1e-12)

    n_trades = len(trade_pnls)
    win_rate = sum(1 for p in trade_pnls if p > 0.0) / n_trades if n_trades > 0 else 0.0

    return BacktestResult(
        equity_curve=equity,
        daily_returns=daily_rets,
        positions=positions,
        ann_return=round(ann_ret, 4),
        ann_volatility=round(ann_vol, 4),
        sharpe=round(sharpe, 3),
        sortino=round(sortino, 3),
        calmar=round(calmar, 3),
        max_drawdown=round(max_dd, 4),
        num_trades=n_trades,
        win_rate=round(win_rate, 4),
        total_cost_paid=round(total_cost, 4),
    )
