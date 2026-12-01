# Statistical Arbitrage & Dynamic Kalman Filter Pairs Backtester

A quantitative pairs-trading research framework implementing **Engle–Granger cointegration diagnostics**, **Ornstein–Uhlenbeck half-life** and **Hurst exponent** estimation, a **strictly causal online Kalman Filter** for dynamic hedge-ratio tracking ($\beta_t, \alpha_t$), an event-driven backtester with transaction costs and stop-losses, and a **companion base-R verification script**.

## Python ↔ R Exact Cross-Verification

Running `benchmarks/compare_ols_vs_kalman.py` and `Rscript scripts/cointegration_check.R data/sample_pair.csv` produces identical statistics to the last displayed decimal place:

| Metric | Python (`src/stat_arb/cointegration.py`) | R (`scripts/cointegration_check.R`) |
| :--- | :---: | :---: |
| **OLS Hedge Ratio ($\hat{\beta}$)** | `1.37725` | `1.37725` |
| **OLS Intercept ($\hat{\alpha}$)** | `7.15550` | `7.15550` |
| **ADF $t$-Statistic (1 lag)** | `-4.5404` *(cointegrated at 5%)* | `-4.5404` |
| **OU Mean-Reversion Half-Life** | `12.35 days` | `12.35 days` |

## Static OLS vs. Online Kalman Filter Under Hedge-Ratio Regime Shift

When the true hedge ratio $\beta_t$ drifts across a mid-sample regime shift (`3 bps/leg` transaction cost):

| Strategy | Annualized Return | Max Drawdown | Trades | Behavior Under Regime Shift |
| :--- | :---: | :---: | :---: | :--- |
| **Static OLS** | `-15.66%` | `-32.73%` | 200 | Repeatedly enters/stops out on permanently shifted spread |
| **Online Kalman Filter** | `-4.55%` | `-10.43%` | 9 | Adapts $\hat{\beta}_t$ online, slashing drawdown by >3x and avoiding whipsaw |

![Kalman vs OLS under Regime Shift](figures/kalman_vs_ols.png)

## Quickstart

```bash
pip install -r requirements.txt
pytest -v
PYTHONPATH=src python benchmarks/compare_ols_vs_kalman.py
Rscript scripts/cointegration_check.R data/sample_pair.csv
```
