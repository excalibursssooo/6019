from __future__ import annotations

import numpy as np
import torch


class RolloutBuffer:
    """Vectorized rollout buffer for on-policy algorithms."""

    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
    ) -> None:
        self.rollout_steps = rollout_steps
        self.num_envs = num_envs
        self.device = device

        self.obs = np.zeros((rollout_steps, num_envs, obs_dim), dtype=np.float32)
        self.actions = np.zeros((rollout_steps, num_envs, act_dim), dtype=np.float32)
        self.rewards = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.dones = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.values = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.log_probs = np.zeros((rollout_steps, num_envs), dtype=np.float32)

        self.advantages = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.returns = np.zeros((rollout_steps, num_envs), dtype=np.float32)

    def add(
        self,
        t: int,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        value: np.ndarray,
        log_prob: np.ndarray,
    ) -> None:
        self.obs[t] = obs
        self.actions[t] = action
        self.rewards[t] = reward
        self.dones[t] = done
        self.values[t] = value
        self.log_probs[t] = log_prob

    def compute_gae(
        self,
        last_value: np.ndarray,
        last_done: np.ndarray,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        adv = np.zeros(self.num_envs, dtype=np.float32)
        for t in reversed(range(self.rollout_steps)):
            if t == self.rollout_steps - 1:
                next_non_terminal = 1.0 - last_done
                next_values = last_value
            else:
                next_non_terminal = 1.0 - self.dones[t + 1]
                next_values = self.values[t + 1]
            delta = self.rewards[t] + gamma * next_values * next_non_terminal - self.values[t]
            adv = delta + gamma * gae_lambda * next_non_terminal * adv
            self.advantages[t] = adv
        self.returns = self.advantages + self.values

    def to_torch(self) -> dict[str, torch.Tensor]:
        return {
            "obs": torch.as_tensor(self.obs, dtype=torch.float32, device=self.device),
            "actions": torch.as_tensor(self.actions, dtype=torch.float32, device=self.device),
            "rewards": torch.as_tensor(self.rewards, dtype=torch.float32, device=self.device),
            "dones": torch.as_tensor(self.dones, dtype=torch.float32, device=self.device),
            "values": torch.as_tensor(self.values, dtype=torch.float32, device=self.device),
            "log_probs": torch.as_tensor(self.log_probs, dtype=torch.float32, device=self.device),
            "advantages": torch.as_tensor(self.advantages, dtype=torch.float32, device=self.device),
            "returns": torch.as_tensor(self.returns, dtype=torch.float32, device=self.device),
        }


def flatten_batch(x: torch.Tensor) -> torch.Tensor:
    """Flatten [T, N, ...] -> [T*N, ...]."""
    return x.reshape(-1, *x.shape[2:]) if x.dim() > 2 else x.reshape(-1)
