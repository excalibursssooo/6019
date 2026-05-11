# HalfCheetah-v4 - Multi-Algorithm Comparison Report

- Generated at: 2026-04-12 19:43:06
- Metric: avg_return_100
- Included algos: reinforce, a2c, ppo, random

## Key Findings

1. Best algorithm by final mean return: PPO (2490.15).
2. Comparison uses run filter: prefix=seed_, regex=^seed_\d+$.

## Figures

![Learning Curves](figures/compare_curves.png)

![Statistics](figures/algo_statistics.png)

## Summary Table

| rank_by_final | algo | n_runs | final_mean | final_std | best_mean | drawdown_mean | tail_kl_mean | tail_clip_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | ppo | 5.000 | 2490.154 | 532.097 | 2547.933 | -57.779 | 0.010 | 0.194 |
| 2 | reinforce | 5.000 | 1045.090 | 238.787 | 1134.882 | -89.792 | 0.002 | nan |
| 3 | a2c | 5.000 | 889.208 | 713.765 | 1262.700 | -373.491 | 27969.152 | nan |
| 4 | random | 1.000 | -295.036 | 0.000 | 0.000 | -295.036 | nan | nan |
