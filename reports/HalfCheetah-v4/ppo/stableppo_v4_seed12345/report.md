# HalfCheetah-v4 - PPO (avg_return_100)

- Generated at: 2026-04-01 11:29:46
- Env: HalfCheetah-v4
- Algo: ppo
- Metric: avg_return_100
- Runs: 5
- Run filter: prefix=seed_, regex=^seed_\d+$

## Key Findings

1. Best single-run peak: seed_5 (2445.12).
2. Best final performance: seed_5 (2445.12).
3. Largest late-stage drawdown: seed_2 (-49.12).
4. Group tail mean return (across steps): 1981.24.

## Figures

![Learning Curve](figures/learning_curve.png)

![Seed Performance](figures/seed_performance.png)

![Stability Indicators](figures/stability_indicators.png)

## Per-run Summary
| rank_by_last | run | best_return | last_return | drawdown | tail_mean_return | tail_mean_kl | tail_mean_clip_frac |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | seed_5 | 2445.115 | 2445.115 | 0.000 | 2260.041 | 0.007 | 0.154 |
| 2 | seed_2 | 2403.949 | 2354.825 | -49.123 | 2363.798 | 0.019 | 0.159 |
| 3 | seed_1 | 2328.130 | 2290.536 | -37.594 | 2211.329 | 0.008 | 0.162 |
| 4 | seed_4 | 2012.685 | 2012.685 | 0.000 | 1819.019 | 0.007 | 0.159 |
| 5 | seed_3 | 1262.882 | 1241.799 | -21.083 | 1252.000 | 0.008 | 0.183 |
