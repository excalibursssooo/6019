from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
import torch
from gymnasium.spaces import Box

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl_continuous.algorithms.a2c import A2CAgent
from rl_continuous.algorithms.common import RolloutBuffer
from rl_continuous.algorithms.ppo import PPOAgent
from rl_continuous.algorithms.reinforce import ReinforceAgent
from rl_continuous.envs.vector_env import make_vector_env
from rl_continuous.utils.logger import ExperimentLogger
from rl_continuous.utils.seeding import set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RL agents on MuJoCo continuous tasks")
    parser.add_argument("--algo", type=str, default="ppo", choices=["reinforce", "a2c", "ppo"])
    parser.add_argument("--env-id", type=str, default="HalfCheetah-v4")
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--value-lr", type=float, default=1e-3)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--update-epochs", type=int, default=10)
    parser.add_argument("--minibatch-size", type=int, default=1024)
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--target-kl", type=float, default=0.08)
    parser.add_argument("--vf-clip-coef", type=float, default=0.2)
    parser.add_argument("--adaptive-kl-lr", action="store_true")
    parser.add_argument("--kl-lr-down", type=float, default=0.8)
    parser.add_argument("--kl-lr-up", type=float, default=1.02)
    parser.add_argument("--min-lr", type=float, default=5e-5)
    parser.add_argument("--anneal-lr", action="store_true")
    parser.add_argument("--anneal-start-frac", type=float, default=0.6)
    parser.add_argument("--anneal-final-mult", type=float, default=0.2)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--normalize-adv", action="store_true")
    parser.add_argument("--no-normalize-obs", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--run-name", type=str, default="debug")
    parser.add_argument("--log-dir", type=str, default="runs")
    parser.add_argument("--reset-log-dir", action="store_true")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-model", action="store_true")
    return parser.parse_args()


def set_agent_lr(agent: Any, algo: str, actor_lr: float, critic_lr: float) -> None:
    if algo == "reinforce":
        for group in agent.actor_opt.param_groups:
            group["lr"] = actor_lr
        for group in agent.critic_opt.param_groups:
            group["lr"] = critic_lr
        return

    for group in agent.opt.param_groups:
        group["lr"] = actor_lr


def maybe_timeout_bootstrap_values(
    infos: dict[str, Any] | Any,
    truncated: np.ndarray,
    agent: Any,
) -> tuple[np.ndarray, np.ndarray]:
    trunc_idx = np.where(truncated > 0)[0]
    if trunc_idx.size == 0 or not isinstance(infos, dict):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)

    final_obs = infos.get("final_observation")
    if final_obs is None:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)

    obs_batch: list[np.ndarray] = []
    valid_idx: list[int] = []
    for idx in trunc_idx.tolist():
        obs_i = final_obs[idx]
        if obs_i is None:
            continue
        obs_batch.append(np.asarray(obs_i, dtype=np.float32))
        valid_idx.append(idx)

    if not obs_batch:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)

    timeout_values = agent.value(np.asarray(obs_batch, dtype=np.float32)).astype(np.float32)
    return np.asarray(valid_idx, dtype=np.int64), timeout_values


def make_agent(
    args: argparse.Namespace,
    obs_dim: int,
    act_dim: int,
    action_low: np.ndarray,
    action_high: np.ndarray,
    device: torch.device,
):
    if args.algo == "reinforce":
        return ReinforceAgent(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_size=args.hidden_size,
            action_low=action_low,
            action_high=action_high,
            actor_lr=args.learning_rate,
            critic_lr=args.value_lr,
            gamma=args.gamma,
            entropy_coef=args.entropy_coef,
            max_grad_norm=args.max_grad_norm,
            device=device,
        )

    if args.algo == "a2c":
        return A2CAgent(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_size=args.hidden_size,
            action_low=action_low,
            action_high=action_high,
            learning_rate=args.learning_rate,
            value_coef=args.value_coef,
            entropy_coef=args.entropy_coef,
            max_grad_norm=args.max_grad_norm,
            normalize_adv=args.normalize_adv,
            device=device,
        )

    return PPOAgent(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_size=args.hidden_size,
        action_low=action_low,
        action_high=action_high,
        learning_rate=args.learning_rate,
        clip_coef=args.clip_coef,
        update_epochs=args.update_epochs,
        minibatch_size=args.minibatch_size,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        max_grad_norm=args.max_grad_norm,
        target_kl=args.target_kl,
        normalize_adv=args.normalize_adv,
        vf_clip_coef=args.vf_clip_coef,
        adaptive_kl_lr=args.adaptive_kl_lr,
        kl_lr_down=args.kl_lr_down,
        kl_lr_up=args.kl_lr_up,
        min_learning_rate=args.min_lr,
        device=device,
    )


def with_obs_norm_payload(
    env: Any,
    payload: dict[str, Any],
) -> dict[str, Any]:
    if not hasattr(env, "obs_rms"):
        return payload

    obs_rms = env.obs_rms
    payload["obs_norm"] = {
        "mean": np.asarray(obs_rms.mean, dtype=np.float32),
        "var": np.asarray(obs_rms.var, dtype=np.float32),
        "count": float(obs_rms.count),
    }
    return payload


def maybe_save_model_with_meta(
    agent,
    model_dir: Path,
    step: int,
    algo: str,
    env: Any,
    env_id: str,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = model_dir / f"{algo}_step_{step}.pt"

    if hasattr(agent, "ac"):
        model_state = {"ac": agent.ac.state_dict()}
    else:
        model_state = {
            "actor": agent.actor.state_dict(),
            "critic": agent.critic.state_dict(),
        }

    payload = {
        "algo": algo,
        "env_id": env_id,
        "step": int(step),
        "model_state": model_state,
    }
    payload = with_obs_norm_payload(env, payload)
    torch.save(payload, ckpt_path)

    latest_path = model_dir / f"{algo}_latest.pt"
    torch.save(payload, latest_path)


def train() -> None:
    args = parse_args()
    if args.anneal_lr:
        if not (0.0 <= args.anneal_start_frac < 1.0):
            raise ValueError("--anneal-start-frac must be in [0, 1)")
        if not (0.0 < args.anneal_final_mult <= 1.0):
            raise ValueError("--anneal-final-mult must be in (0, 1]")
    set_global_seed(args.seed)

    device = torch.device(args.device)
    normalize_obs = not args.no_normalize_obs
    env = make_vector_env(
        env_id=args.env_id,
        num_envs=args.num_envs,
        seed=args.seed,
        normalize_obs=normalize_obs,
    )

    obs_shape = env.single_observation_space.shape
    act_shape = env.single_action_space.shape
    if obs_shape is None or act_shape is None:
        raise ValueError("Environment shape cannot be None")

    obs_dim = obs_shape[0]
    act_dim = act_shape[0]
    if not isinstance(env.single_action_space, Box):
        raise TypeError("Only continuous Box action spaces are supported")
    action_low = env.single_action_space.low.astype(np.float32)
    action_high = env.single_action_space.high.astype(np.float32)
    agent: Any = make_agent(
        args,
        obs_dim=obs_dim,
        act_dim=act_dim,
        action_low=action_low,
        action_high=action_high,
        device=device,
    )

    run_dir = Path(args.log_dir) / args.env_id / args.algo / args.run_name
    if args.reset_log_dir and run_dir.exists():
        shutil.rmtree(run_dir)
    logger = ExperimentLogger(str(run_dir))

    obs, _ = env.reset(seed=args.seed)
    done = np.zeros(args.num_envs, dtype=np.float32)

    ep_returns = np.zeros(args.num_envs, dtype=np.float32)
    completed_returns: deque[float] = deque(maxlen=100)

    steps_per_update = args.num_envs * args.rollout_steps
    num_updates = max(1, args.total_steps // steps_per_update)
    anneal_lr = args.anneal_lr

    print(
        f"[train] algo={args.algo} env={args.env_id} seed={args.seed} "
        f"updates={num_updates} steps_per_update={steps_per_update} total_steps={args.total_steps}",
        flush=True,
    )

    for update in range(1, num_updates + 1):
        if anneal_lr:
            progress = (update - 1.0) / max(1.0, float(num_updates - 1))
            if progress < args.anneal_start_frac:
                frac = 1.0
            else:
                decay_progress = (progress - args.anneal_start_frac) / (1.0 - args.anneal_start_frac)
                frac = 1.0 - decay_progress * (1.0 - args.anneal_final_mult)
            set_agent_lr(
                agent=agent,
                algo=args.algo,
                actor_lr=args.learning_rate * frac,
                critic_lr=args.value_lr * frac,
            )

        rollout_obs = np.zeros((args.rollout_steps, args.num_envs, obs_dim), dtype=np.float32)
        rollout_actions = np.zeros((args.rollout_steps, args.num_envs, act_dim), dtype=np.float32)
        rollout_rewards = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
        rollout_dones = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
        rollout_log_probs = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
        rollout_values = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)

        for t in range(args.rollout_steps):
            rollout_obs[t] = obs
            rollout_dones[t] = done

            actions, log_probs, _, values = agent.act(obs)

            next_obs, rewards, terminated, truncated, infos = env.step(actions)

            # Episode statistics should close on either termination or truncation.
            episode_done = np.logical_or(terminated, truncated).astype(np.float32)

            # For bootstrapped methods, add timeout bootstrap target then close the episode.
            if args.algo != "reinforce":
                trunc_idx, timeout_values = maybe_timeout_bootstrap_values(
                    infos=infos,
                    truncated=truncated,
                    agent=agent,
                )
                if trunc_idx.size > 0:
                    rewards = rewards.copy()
                    rewards[trunc_idx] += args.gamma * timeout_values

            done = episode_done

            rollout_actions[t] = actions
            rollout_rewards[t] = rewards
            rollout_log_probs[t] = log_probs
            rollout_values[t] = values

            ep_returns += rewards
            finished = np.where(episode_done > 0.0)[0]
            for idx in finished:
                completed_returns.append(float(ep_returns[idx]))
                ep_returns[idx] = 0.0

            obs = next_obs

        if args.algo == "reinforce":
            train_metrics = agent.update(
                obs=rollout_obs,
                actions=rollout_actions,
                log_probs_old=rollout_log_probs,
                rewards=rollout_rewards,
                dones=rollout_dones,
            )
        else:
            buffer = RolloutBuffer(
                rollout_steps=args.rollout_steps,
                num_envs=args.num_envs,
                obs_dim=obs_dim,
                act_dim=act_dim,
                device=device,
            )
            buffer.obs = rollout_obs
            buffer.actions = rollout_actions
            buffer.rewards = rollout_rewards
            buffer.dones = rollout_dones
            buffer.values = rollout_values
            buffer.log_probs = rollout_log_probs

            last_value = agent.value(obs)
            buffer.compute_gae(
                last_value=last_value,
                last_done=done,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
            )
            train_metrics = agent.update(buffer.to_torch())

        global_step = update * steps_per_update
        avg_return_100 = float(np.mean(list(completed_returns))) if completed_returns else 0.0

        train_metrics.update(
            {
                "global_step": float(global_step),
                "avg_return_100": avg_return_100,
                "update": float(update),
            }
        )
        logger.log_metrics(train_metrics, global_step)

        if update % args.log_interval == 0:
            print(
                f"update={update}/{num_updates} "
                f"step={global_step} "
                f"avg_return_100={avg_return_100:.2f} "
                f"loss={train_metrics.get('loss', train_metrics.get('policy_loss', 0.0)):.4f}"
            ,
                flush=True,
            )

        if args.save_model and update % max(1, args.log_interval * 5) == 0:
            maybe_save_model_with_meta(
                agent,
                run_dir / "checkpoints",
                global_step,
                args.algo,
                env,
                args.env_id,
            )

    if args.save_model:
        maybe_save_model_with_meta(
            agent,
            run_dir / "checkpoints",
            global_step,
            args.algo,
            env,
            args.env_id,
        )

    logger.close()
    env.close()


if __name__ == "__main__":
    train()
