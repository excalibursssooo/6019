# HalfCheetah-v4 - Multi-Algorithm Comparison Report

- Generated at: 2026-04-01 20:56:37
- Metric: avg_return_100
- Included algos: reinforce, a2c, ppo

## Key Findings

1. Best algorithm by final mean return: PPO (2068.99).
2. Comparison uses run filter: prefix=seed_, regex=^seed_\d+$.

## Figures

![Learning Curves](figures/compare_curves.png)

![Statistics](figures/algo_statistics.png)

## Summary Table

| rank_by_final | algo | n_runs | final_mean | final_std | best_mean | drawdown_mean | tail_kl_mean | tail_clip_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | ppo | 5.000 | 2068.992 | 438.103 | 2090.552 | -21.560 | 0.010 | 0.163 |
| 2 | a2c | 5.000 | 1049.786 | 143.015 | 1061.646 | -11.860 | 0.000 | nan |
| 3 | reinforce | 5.000 | 819.481 | 59.892 | 861.435 | -41.954 | 0.001 | nan |
