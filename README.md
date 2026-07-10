# Regime-Shift: Macro-Aware Tactical Asset Allocation Engine

This project builds a walk-forward tactical allocation engine for Indian market data. It detects Bull, Bear, and Crisis regimes with a Hidden Markov Model, optimizes portfolio weights by regime with CVXPY, and backtests the dynamic portfolio against static 60/40 and equal-weight benchmarks.

## Final results

Latest default run:

| Portfolio | Annual Return | Sharpe | Sortino | Max Drawdown | Calmar | Total Turnover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dynamic HMM - no cost | 15.21% | 1.31 | 1.64 | -14.45% | 1.05 | 39.46 |
| Dynamic HMM - net cost | 14.61% | 1.26 | 1.58 | -14.46% | 1.01 | 39.46 |
| Static 60/40 | 7.93% | 0.75 | 0.86 | -25.12% | 0.32 | 0.00 |
| Equal weight | 11.37% | 1.32 | 1.54 | -16.36% | 0.69 | 0.00 |

Key plots:

![Walk-forward HMM regimes over Nifty 50](outputs/regime_overlay.png)

![Backtested equity curves](outputs/equity_curves.png)

## Assets and data

The pipeline uses Yahoo Finance daily adjusted prices:

- `^NSEI` as the Indian equity proxy, labelled Nifty 50.
- `GOLDBEES.NS` as the gold allocation proxy.
- `SI=F` as a silver futures regime clue. Indian silver ETFs on Yahoo start much later, so silver is used as a feature rather than as a portfolio asset.
- `LIQUIDBEES.NS` as the defensive debt/cash proxy. Longer-history Indian gilt ETF data is sparse on Yahoo, so LiquidBees is used to preserve a full 2016 onward sample.
- `^INDIAVIX` as the market stress input for the regime model.

## Method

1. Download and align daily prices.
2. Clean obvious vendor price glitches using a trailing-median level check.
3. Convert prices to log returns.
4. Engineer trailing momentum, realized volatility, VIX level, VIX change, gold/silver momentum, gold/silver volatility, and cross-asset relative momentum features.
5. Use expanding walk-forward validation. Each fold fits the scaler and HMM only on the training window, then estimates online Bull/Bear/Crisis probabilities for the next test window.
6. Map anonymous HMM states to Bull, Bear, and Crisis using training-window return, momentum, volatility, and VIX statistics.
7. Optimize long-only regime weights with CVXPY:
   - Bull: constrained maximum-Sharpe style allocation with meaningful equity exposure.
   - Bear: mean-variance allocation with tighter equity cap.
   - Crisis: minimum-variance allocation with low equity cap.
8. Estimate optimizer risk with train-window Ledoit-Wolf shrinkage covariance instead of plain sample covariance, making the asset covariance matrix less noisy.
9. Add an L1 stability penalty inside the CVXPY objectives so optimized weights are penalized for moving too far from the prior fold's regime weights or, in the first fold, the regime anchor.
10. Choose the allocation policy for each fold using only the training window. The model compares a balanced regime anchor set with a modest growth-tilted set, then carries the winning Bull/Bear/Crisis weights into the next test window.
11. Choose the probability softening setting for each fold using only the training window. The model compares sharp, medium, and mildly soft probability overlays before applying the winning setting to the next test window.
12. Blend the Bull, Bear, and Crisis portfolios by each day's online regime probabilities instead of forcing a single hard regime.
13. Optionally apply a volatility-targeting overlay that scales Nifty exposure using Nifty realized volatility and India VIX, moving reduced equity weight into Debt/Cash. This overlay is implemented but disabled in the default run because the validation ablation reduced net performance on this sample.
14. Cap daily rebalancing so the tradable portfolio can only move a fixed amount toward the latest target each signal day.
15. Apply weights with a one-day signal lag to avoid lookahead bias.
16. Subtract transaction costs at 10 bps per unit turnover and compare with no-cost results.

## How to run

```powershell
python -m pip install -r requirements.txt
python regime_shift_asset_allocation.py --refresh
```

To reuse cached data after the first successful download:

```powershell
python regime_shift_asset_allocation.py
```

Useful options:

```powershell
python regime_shift_asset_allocation.py --start 2016-01-01 --cost-bps 5
python regime_shift_asset_allocation.py --min-train-days 756 --test-days 63
python regime_shift_asset_allocation.py --max-daily-rebalance 0.10
python regime_shift_asset_allocation.py --target-volatility 0.28 --min-equity-vol-scale 0.80
```

## Outputs

The script writes:

- `data/market_prices.csv`
- `data/features.csv`
- `data/asset_returns.csv`
- `data/price_cleaning_report.csv`
- `outputs/regime_overlay.png`
- `outputs/regime_probabilities.png`
- `outputs/regime_probabilities.csv`
- `outputs/average_regime_probabilities.csv`
- `outputs/walk_forward_folds.csv`
- `outputs/raw_target_weights.csv`
- `outputs/vol_targeted_weights.csv`
- `outputs/volatility_risk_scale.csv`
- `outputs/target_weights.csv`
- `outputs/turnover.csv`
- `outputs/feature_sanity.png`
- `outputs/equity_curves.png`
- `outputs/weights_by_regime.png`
- `outputs/average_weights_by_regime.csv`
- `outputs/transition_matrix.csv`
- `outputs/performance_summary.csv`
- `outputs/results_summary.md`

## Reproducibility and leakage control

The backtest does not fit the HMM or scaler on future data. Every test window is predicted by a model trained only on earlier observations. The optional volatility overlay and rebalance cap are applied only to the sequence of already-generated target weights, and portfolio weights for a given return day use the prior day's regime signal, so the strategy does not trade using the same day's closing return.
