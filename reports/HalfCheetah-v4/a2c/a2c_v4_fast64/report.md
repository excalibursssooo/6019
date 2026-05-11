# HalfCheetah-v4 - A2C (avg_return_100)

- Generated at: 2026-04-02 20:06:02
- Env: HalfCheetah-v4
- Algo: a2c
- Metric: avg_return_100
- Runs: 5
- Run filter: prefix=seed_, regex=^seed_\d+$

## Key Findings

1. Best single-run peak: seed_1 (1610.47).
2. Best final performance: seed_1 (1451.11).
3. Largest late-stage drawdown: seed_4 (-1620.66).
4. Group tail mean return (across steps): 882.21.

## Figures

![Learning Curve](figures/learning_curve.png)

![Seed Performance](figures/seed_performance.png)

![Stability Indicators](figures/stability_indicators.png)

## Per-run Summary
| rank_by_last | run | best_return | last_return | drawdown | tail_mean_return | tail_mean_kl |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | seed_1 | 1610.469 | 1451.111 | -159.358 | 1548.663 | -0.000 |
| 2 | seed_5 | 1304.086 | 1216.723 | -87.363 | 1226.949 | 0.000 |
| 3 | seed_3 | 1160.428 | 1160.428 | 0.000 | 1105.771 | 0.000 |
| 4 | seed_2 | 1138.782 | 1138.709 | -0.073 | 1027.880 | 0.000 |
| 5 | seed_4 | 1099.732 | -520.930 | -1620.662 | -498.221 | 139845.761 |
