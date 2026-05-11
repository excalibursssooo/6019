# 高级策略梯度在连续控制中的实现

本项目在 MuJoCo 连续控制环境中实现并对比三类 Model-Free 方法：REINFORCE（带 Baseline）、A2C、PPO（带 GAE），并提供随机策略（Random Policy）作为性能下界基线。当前实现重点强化了 PPO 在长程训练中的稳定性，支持直接复现实验。

## PPO 相比 REINFORCE 解决的三个核心痛点

1. 更新不稳定：REINFORCE 的一次更新可能过大，PPO 通过 clipping 限制策略比率，显著降低策略崩溃概率。
2. 样本效率低：REINFORCE 常依赖完整回报且利用率较低，PPO 结合 GAE 和多轮小批训练，更充分利用采样数据。
3. 方差过高：REINFORCE 梯度方差大，PPO 使用 critic + advantage 估计 + entropy regularization，在收敛速度和稳定性上更优。

## 已实现能力

1. 向量化采样：支持并行环境 rollout。
2. 连续动作策略：Tanh-squashed Gaussian 策略，动作天然有界，避免硬裁剪引入的策略比率偏差。
3. 稳定性技巧：观测归一化、正交初始化、梯度裁剪、KL 监控、Entropy bonus、Time-limit timeout bootstrap。
4. 算法覆盖：REINFORCE+Baseline、A2C、PPO+GAE、Random Policy Baseline。
5. 实验管线：多随机种子、消融实验、均值+标准差学习曲线、短程 smoke test。
6. 日志系统：TensorBoard + JSONL 指标记录。

## 关键修复（2026-04）

1. 修复了动作与 old_log_prob 不一致导致的 PPO ratio/KL 失真问题。
2. 在截断轨迹上加入 timeout bootstrap（使用 final_observation 估值），降低 MuJoCo time-limit 对 GAE 的系统偏差。
3. PPO KL early-stop 使用更稳健阈值：当 `approx_kl > 1.5 * target_kl` 时提前停止本轮更新。
4. 训练入口支持可选学习率退火（`--anneal-lr`），默认关闭。

## 项目结构

```text
6019/
    rl_continuous/
        algorithms/
            common.py
            reinforce.py
            a2c.py
            ppo.py
        envs/
            vector_env.py
        models/
            actor_critic.py
        utils/
            logger.py
            nn_utils.py
            running_stats.py
            seeding.py
        config.py
    scripts/
        train.py
        generate_report.py
        report_compare.py
        report_ablation.py
        report_bundle.py
        multi_seed.py
        compare_algorithms.py
        ablation.py
        plot_results.py
        record_video.py
        record_compare.py
    docs/
        theory.md
    reports/
    runs/
    requirements.txt
```

## 安装

```bash
pip install -r requirements.txt
```

说明：MuJoCo 相关依赖由 `gymnasium[mujoco]` 提供；若本机缺失系统级依赖，请按 Gymnasium 官方文档补齐。

## 快速开始

建议先在 `HalfCheetah-v4` 复现实验（与当前脚本默认参数一致），再切换到 v5。

### 0) 先做短程自检（推荐）

```bash
python scripts/train.py \
    --algo ppo \
    --env-id HalfCheetah-v4 \
    --total-steps 40960 \
    --num-envs 8 \
    --rollout-steps 256 \
    --normalize-adv \
    --run-name smoke_test
```

### 1) 单次训练（PPO）

```bash
python scripts/train.py 
    --algo ppo 
    --env-id HalfCheetah-v4 
    --total-steps 1000000 
    --num-envs 8 
    --rollout-steps 256 
    --normalize-adv 
    --run-name seed_1_final_fix
```

### 2) 多种子训练

```bash
python scripts/multi_seed.py 
    --algo ppo 
    --env-id HalfCheetah-v4 
    --seeds 1 2 3 4 5 
    --total-steps 3000000 
    --fresh-runs
```

若观察到个别 seed 在后期明显回撤，可使用稳定预设（已启用 value clipping + KL 自适应学习率）：

```bash
python scripts/multi_seed.py \
    --algo ppo \
    --env-id HalfCheetah-v4 \
    --seeds 1 2 3 4 5 \
    --total-steps 3000000 \
    --fresh-runs \
    --auto-report \
    --report-name stableppo_v4_seed12345
```

说明：

1. `multi_seed.py` 现在默认对 `algo=ppo` 启用 `stable-ppo`，默认对 `algo=a2c` 启用 `fast-a2c`。
2. 若要关闭默认预设，可使用 `--no-stable-ppo` 或 `--no-fast-a2c`。
3. `--fresh-runs` 会在每个 seed 开始前清理同名历史目录，避免 `metrics.jsonl` 追加旧记录导致分析偏差。

### 2.1) 基于已有结果单独生成报告

当实验已经跑完时，可直接从 `runs` 生成图文报告：

```bash
python scripts/generate_report.py \
    --root runs \
    --env-id HalfCheetah-v4 \
    --algo ppo \
    --metric avg_return_100 \
    --run-prefix seed_ \
    --run-regex "^seed_\\d+$" \
    --report-dir reports \
    --report-name stableppo_v4_seed12345
```

输出目录示例：

1. `reports/HalfCheetah-v4/ppo/stableppo_v4_seed12345/report.md`
2. `reports/HalfCheetah-v4/ppo/stableppo_v4_seed12345/summary.csv`
3. `reports/HalfCheetah-v4/ppo/stableppo_v4_seed12345/figures/learning_curve.png`
4. `reports/HalfCheetah-v4/ppo/stableppo_v4_seed12345/figures/seed_performance.png`
5. `reports/HalfCheetah-v4/ppo/stableppo_v4_seed12345/figures/stability_indicators.png`

### 3) 四策略对比（含随机基线）

```bash
python scripts/compare_algorithms.py 
    --env-id HalfCheetah-v4 
    --seeds 1 2 3 4 5
    --report-name-prefix compare_run2
    --total-steps 3000000
```

说明：

1. `compare_algorithms.py` 现在默认启用 `fast-a2c` 和 `auto-report`。
2. 若要关闭，可使用 `--no-fast-a2c` 或 `--no-auto-report`。
3. `fast-a2c` 会仅对 A2C 启用加速预设（`learning_rate=7e-4`、`entropy_coef=0.005`、`value_coef=0.3`，并启用 `--anneal-lr`），用于缓解 A2C 在连续控制任务上的前期增长偏慢问题。
4. 对比流程会自动包含 `random` 随机策略基线，基线日志路径为 `runs/<env>/random/seed_<n>/metrics.jsonl`。

对比报告输出：

1. `reports/HalfCheetah-v4/comparison/compare_run1_HalfCheetah-v4/report.md`
2. `reports/HalfCheetah-v4/comparison/compare_run1_HalfCheetah-v4/summary.csv`
3. `reports/HalfCheetah-v4/comparison/compare_run1_HalfCheetah-v4/figures/compare_curves.png`
4. `reports/HalfCheetah-v4/comparison/compare_run1_HalfCheetah-v4/figures/algo_statistics.png`

### 4) 消融实验（clip、lambda 与 entropy）

```bash
python scripts/ablation.py 
    --env-id HalfCheetah-v4 
    --seeds 1 2 3 
    --clip-values 0.1 0.2 0.3 
    --lambda-values 0.90 0.95 0.98 
    --entropy-values 0.0 0.005 0.01 
    --log-dir runs_ablation 
    --auto-report 
    --report-name-prefix ablation_run1
```

说明：消融实验建议使用独立目录 `runs_ablation`（脚本默认值也是该目录），以避免与常规训练结果混合。

消融报告输出：

1. `reports/HalfCheetah-v4/ablation/ablation_run1_HalfCheetah-v4/report.md`
2. `reports/HalfCheetah-v4/ablation/ablation_run1_HalfCheetah-v4/clip_summary.csv`
3. `reports/HalfCheetah-v4/ablation/ablation_run1_HalfCheetah-v4/lambda_summary.csv`
4. `reports/HalfCheetah-v4/ablation/ablation_run1_HalfCheetah-v4/figures/clip_sweep.png`
5. `reports/HalfCheetah-v4/ablation/ablation_run1_HalfCheetah-v4/figures/lambda_sweep.png`
6. `reports/HalfCheetah-v4/ablation/ablation_run1_HalfCheetah-v4/figures/entropy_sweep.png`
7. `reports/HalfCheetah-v4/ablation/ablation_run1_HalfCheetah-v4/figures/top_configs.png`
8. `reports/HalfCheetah-v4/ablation/ablation_run1_HalfCheetah-v4/entropy_summary.csv`

### 4.1) 一键生成三类报告并写总索引

```bash
python scripts/report_bundle.py \
    --root runs \
    --env-id HalfCheetah-v4 \
    --metric avg_return_100 \
    --report-dir reports \
    --tag final_showcase
```

索引输出：

1. `reports/HalfCheetah-v4/index_final_showcase.md`

### 5) 绘图（均值 + 标准差阴影）

```bash
python scripts/plot_results.py 
    --root runs 
    --env-id HalfCheetah-v4 
    --algo ppo 
    --metric avg_return_100 
    --output figures/ppo_halfcheetah_curve.png
```

### 6) 录制高清 MP4（叠加实时 Reward）

先训练并保存 checkpoint（会自动保存 `latest`）：

```bash
python scripts/train.py 
    --algo ppo 
    --env-id HalfCheetah-v4 
    --total-steps 2000000 
    --num-envs 8 
    --rollout-steps 256 
    --normalize-adv 
    --run-name seed_1_final_fix 
    --save-model
```

再录制视频（默认 1280x720、MP4 H.264，并叠加累积奖励）：

```bash
python scripts/record_video.py 
    --algo ppo 
    --env-id HalfCheetah-v4 
    --checkpoint runs/HalfCheetah-v4/ppo/seed_1_final_fix/checkpoints/ppo_latest.pt \
    --output videos/halfcheetah_ppo_demo.mp4 
    --episodes 1 
    --max-steps 1000 
    --fps 60 
    --slow-mo 2.0
```

说明：

1. 脚本会优先加载 checkpoint 中保存的 observation normalization 统计量，保证评估与训练分布一致。
2. 默认使用 deterministic 动作；若希望展示随机探索效果，可加 `--stochastic`。
3. 若想更高清，可调 `--width 1920 --height 1080`（取决于机器性能）。
4. 若想慢放，可加 `--slow-mo 2.0`（约 2 倍慢放）；`--slow-mo` 需大于等于 1.0。

### 7) 自动选取 best checkpoint 并录制 before/after 对比视频

脚本会自动读取 `metrics.jsonl`，按 `--metric`（默认 `avg_return_100`）选取最佳 checkpoint。
默认 `before` 取最早保存的 checkpoint，`after` 取最佳 checkpoint，并一次生成两段 MP4。

```bash
python scripts/record_compare.py 
    --algo ppo 
    --env-id HalfCheetah-v4 
    --run-name seed_1_final_fix 
    --metric avg_return_100 
    --before-mode earliest 
    --episodes 1 
    --max-steps 1000 
    --fps 60 
    --slow-mo 3.0 
    --width 1920 
    --height 1080 
    --output-dir videos
```

输出：

1. `videos/<env>_<algo>_<run>_before_step_<step>.mp4`
2. `videos/<env>_<algo>_<run>_after_step_<step>.mp4`
3. `videos/<env>_<algo>_<run>_compare_summary.json`

## 关键超参数建议

1. PPO 默认：`learning_rate=3e-4`，`clip_coef=0.2`，`gae_lambda=0.95`，`update_epochs=10`，`target_kl=0.08`。
2. PPO 稳态（推荐多 seed 长训）：`learning_rate=2e-4`，`clip_coef=0.15`，`target_kl=0.06`，`vf_clip_coef=0.2`，`adaptive_kl_lr=True`。
3. `adaptive_kl_lr`：当 `approx_kl` 过高时自动降学习率，过低时缓慢恢复，可抑制后期策略步长过大引发的坍塌。
4. A2C：可先对齐 PPO 的网络与 rollout，再降低 `update_epochs` 到 1（A2C 本质单次更新）。
5. REINFORCE：建议增大 batch 时间跨度，且使用 value baseline 抑制方差。
6. 熵系数：Hopper 容易塌缩时可尝试从 `0.0` 调到 `0.005~0.02`。
7. 学习率退火：建议在后期微调时开启 `--anneal-lr`，若前期学习变慢可关闭。

## 理论文档

详细推导见 `docs/theory.md`，包含：

1. Policy Gradient 定理与 baseline 无偏性。
2. GAE 的展开式与 $\lambda$ 偏差-方差权衡。
3. PPO clipped objective 的稳定性直觉。

## 结果产物说明

1. `runs/<env>/<algo>/<run>/metrics.jsonl`：结构化训练日志。
2. TensorBoard 目录与 `metrics.jsonl` 同路径。
3. `figures/*.png`：学习曲线图。
4. PPO 重点监控字段：`avg_return_100`、`approx_kl`、`clip_frac`、`value_loss`。

## 常见训练崩溃排查清单

1. 回报中后期持续下跌：先看 `approx_kl` 与 `clip_frac`。若长期 `approx_kl > 0.15` 且 `clip_frac > 0.6`，优先降低学习率或 `clip_coef`。
2. 策略几乎不更新：若长期 `clip_frac < 0.05` 且回报停滞，可适当提高学习率或增加 `update_epochs`。
3. 价值函数震荡：适当降低 `value_coef`，或降低 `value_lr`（REINFORCE 使用独立 critic 学习率）。
4. 收敛慢：增加并行环境数、增大 rollout 长度、启用 observation normalization。
5. 环境版本提示：`HalfCheetah-v4` 的 deprecation warning 不影响训练，可按需切换到 `HalfCheetah-v5`。