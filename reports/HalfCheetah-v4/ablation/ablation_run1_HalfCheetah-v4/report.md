# HalfCheetah-v4 - PPO Ablation Report

- Generated at: 2026-04-14 23:52:06
- Metric: avg_return_100

## Key Findings

1. Best clip_coef: 0.300 (final mean 2308.77).
2. Best gae_lambda: 0.950 (final mean 1905.49).
3. Best entropy_coef: 0.005 (final mean 2246.69).

## Figures

![Clip Sweep](figures/clip_sweep.png)

![Lambda Sweep](figures/lambda_sweep.png)

![Entropy Sweep](figures/entropy_sweep.png)

![Top Configs](figures/top_configs.png)

## Clip Summary

| rank_by_final | value | n_runs | final_mean | final_std | best_mean | drawdown_mean |
| --- | --- | --- | --- | --- | --- | --- |
| 2.000 | 0.100 | 3.000 | 1966.888 | 421.657 | 1978.850 | -11.962 |
| 3.000 | 0.200 | 3.000 | 1905.495 | 514.001 | 1923.894 | -18.399 |
| 1.000 | 0.300 | 3.000 | 2308.768 | 727.541 | 2409.843 | -101.075 |

## Lambda Summary

| rank_by_final | value | n_runs | final_mean | final_std | best_mean | drawdown_mean |
| --- | --- | --- | --- | --- | --- | --- |
| 2.000 | 0.900 | 3.000 | 1526.290 | 21.657 | 1535.052 | -8.762 |
| 1.000 | 0.950 | 3.000 | 1905.495 | 514.001 | 1923.894 | -18.399 |
| 3.000 | 0.980 | 3.000 | 1495.871 | 249.395 | 1529.789 | -33.917 |

## Entropy Summary

| rank_by_final | value | n_runs | final_mean | final_std | best_mean | drawdown_mean |
| --- | --- | --- | --- | --- | --- | --- |
| 3.000 | 0.000 | 3.000 | 1923.829 | 833.056 | 2102.119 | -178.289 |
| 1.000 | 0.005 | 3.000 | 2246.692 | 1095.196 | 2316.370 | -69.678 |
| 2.000 | 0.010 | 3.000 | 2128.582 | 848.317 | 2147.550 | -18.968 |
