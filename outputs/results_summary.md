# Project Results Summary

Run start date: 2016-01-01
Run end date: latest available from Yahoo Finance
Transaction cost: 10.0 bps per unit turnover
Max daily rebalance cap: 10.00%
Volatility targeting: implemented as an optional overlay, disabled in default run
Covariance estimator: Ledoit-Wolf shrinkage, train-window only
Probability softening: train-selected per fold from sharp, medium, and soft settings

## Walk-forward regime counts

| regime | value |
| --- | --- |
| Bull | 686 |
| Bear | 797 |
| Crisis | 426 |

## Average online regime probabilities

| index | value |
| --- | --- |
| Bull | 0.3577702554455818 |
| Bear | 0.41852163938446985 |
| Crisis | 0.22370810516994838 |

## Latest transition probability matrix

| index | Bull | Bear | Crisis |
| --- | --- | --- | --- |
| Bull | 0.9611 | 0.0339 | 0.0049 |
| Bear | 0.0406 | 0.9505 | 0.0089 |
| Crisis | 0.0224 | 0.0069 | 0.9707 |

## Performance

| index | Annual Return | Annual Volatility | Sharpe | Sortino | Max Drawdown | Calmar | Total Turnover | Average Daily Turnover | Max Daily Turnover |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dynamic HMM - no cost | 0.1521 | 0.1078 | 1.3129 | 1.639 | -0.1445 | 1.0525 | 39.4625 | 0.0207 | 0.1 |
| Dynamic HMM - net cost | 0.1461 | 0.1078 | 1.2648 | 1.5805 | -0.1446 | 1.0108 | 39.4625 | 0.0207 | 0.1 |
| Static 60/40 | 0.0793 | 0.1018 | 0.7495 | 0.863 | -0.2512 | 0.3155 | 0.0 | 0.0 | 0.0 |
| Equal weight | 0.1137 | 0.0817 | 1.3178 | 1.5361 | -0.1636 | 0.6949 | 0.0 | 0.0 | 0.0 |
