from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import shutil
import sys

import numpy as np
from gymnasium.spaces import Box

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl_continuous.envs.vector_env import make_vector_env
from rl_continuous.utils.logger import ExperimentLogger
from rl_continuous.utils.seeding import set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate random policy baseline on MuJoCo continuous tasks")
    parser.add_argument("--env-id", type=str, default="HalfCheetah-v4")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--total-steps", type=int, default=3_000_000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--run-name", type=str, default="seed_1")
    parser.add_argument("--log-dir", type=str, default="runs")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--reset-log-dir", action="store_true")
    parser.add_argument("--no-normalize-obs", action="store_true")
    return parser.parse_args()


def train_random_policy() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    normalize_obs = not args.no_normalize_obs
    env = make_vector_env(
        env_id=args.env_id,
        num_envs=args.num_envs,
        seed=args.seed,
        normalize_obs=normalize_obs,
    )

    if not isinstance(env.single_action_space, Box):
        raise TypeError("Only continuous Box action spaces are supported")

    action_low = env.single_action_space.low.astype(np.float32)
    action_high = env.single_action_space.high.astype(np.float32)

    run_dir = Path(args.log_dir) / args.env_id / "random" / args.run_name
    if args.reset_log_dir and run_dir.exists():
        shutil.rmtree(run_dir)
    logger = ExperimentLogger(str(run_dir))

    obs, _ = env.reset(seed=args.seed)
    del obs

    ep_returns = np.zeros(args.num_envs, dtype=np.float32)
    completed_returns: deque[float] = deque(maxlen=100)
    rng = np.random.default_rng(args.seed)

    steps_per_update = args.num_envs * args.rollout_steps
    num_updates = max(1, args.total_steps // steps_per_update)

    print(
        f"[random] env={args.env_id} seed={args.seed} "
        f"updates={num_updates} steps_per_update={steps_per_update} total_steps={args.total_steps}",
        flush=True,
    )

    for update in range(1, num_updates + 1):
        for _ in range(args.rollout_steps):
            actions = rng.uniform(
                low=action_low,
                high=action_high,
                size=(args.num_envs, *action_low.shape),
            ).astype(np.float32)

            _, rewards, terminated, truncated, _ = env.step(actions)
            episode_done = np.logical_or(terminated, truncated)

            ep_returns += rewards
            finished = np.where(episode_done)[0]
            for idx in finished:
                completed_returns.append(float(ep_returns[idx]))
                ep_returns[idx] = 0.0

        global_step = update * steps_per_update
        avg_return_100 = float(np.mean(list(completed_returns))) if completed_returns else 0.0

        metrics = {
            "global_step": float(global_step),
            "avg_return_100": avg_return_100,
            "update": float(update),
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
        }
        logger.log_metrics(metrics, global_step)

        if update % args.log_interval == 0:
            print(
                f"[random] update={update}/{num_updates} step={global_step} avg_return_100={avg_return_100:.2f}",
                flush=True,
            )

    logger.close()
    env.close()


if __name__ == "__main__":
    train_random_policy()
