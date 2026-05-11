from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainConfig:
    algo: str = "ppo"
    env_id: str = "HalfCheetah-v4"
    total_steps: int = 1_000_000
    num_envs: int = 8
    rollout_steps: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95
    learning_rate: float = 3e-4
    value_lr: float = 3e-4
    entropy_coef: float = 0.0
    value_coef: float = 0.5
    clip_coef: float = 0.2
    update_epochs: int = 10
    minibatch_size: int = 1024
    max_grad_norm: float = 0.5
    target_kl: float = 0.08
    vf_clip_coef: float = 0.2
    adaptive_kl_lr: bool = False
    kl_lr_down: float = 0.8
    kl_lr_up: float = 1.02
    min_lr: float = 5e-5
    normalize_adv: bool = True
    normalize_obs: bool = True
    hidden_size: int = 256
    log_interval: int = 10
    eval_interval: int = 50
    eval_episodes: int = 5
    seed: int = 1
    device: str = "cpu"
    run_name: str = "default"
    log_dir: str = "runs"


@dataclass
class ReinforceConfig:
    gamma: float = 0.99
    learning_rate: float = 3e-4
    value_lr: float = 1e-3
    entropy_coef: float = 0.0
    max_grad_norm: float = 0.5


@dataclass
class A2CConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    learning_rate: float = 3e-4
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 0.5


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    learning_rate: float = 3e-4
    clip_coef: float = 0.2
    update_epochs: int = 10
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float = 0.08
    vf_clip_coef: float = 0.2
    adaptive_kl_lr: bool = False
    kl_lr_down: float = 0.8
    kl_lr_up: float = 1.02
    min_lr: float = 5e-5
    normalize_adv: bool = True
