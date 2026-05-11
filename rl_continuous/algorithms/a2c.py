from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.optim import Adam

from rl_continuous.algorithms.common import flatten_batch
from rl_continuous.models.actor_critic import SharedActorCritic
from rl_continuous.utils.nn_utils import clip_grad


class A2CAgent:
    """Synchronous Advantage Actor-Critic with vectorized rollouts."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_size: int,
        action_low: np.ndarray,
        action_high: np.ndarray,
        learning_rate: float,
        value_coef: float,
        entropy_coef: float,
        max_grad_norm: float,
        normalize_adv: bool,
        device: torch.device,
    ) -> None:
        self.device = device
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.normalize_adv = normalize_adv

        action_low_t = torch.as_tensor(action_low, dtype=torch.float32)
        action_high_t = torch.as_tensor(action_high, dtype=torch.float32)
        self.ac = SharedActorCritic(
            obs_dim,
            act_dim,
            hidden_size,
            action_low=action_low_t,
            action_high=action_high_t,
        ).to(device)
        self.opt = Adam(self.ac.parameters(), lr=learning_rate)

    @torch.no_grad()
    def act(self, obs: np.ndarray):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        action_t, log_prob_t, entropy_t, value_t = self.ac.sample_action(obs_t)
        return (
            action_t.cpu().numpy(),
            log_prob_t.cpu().numpy(),
            entropy_t.cpu().numpy(),
            value_t.cpu().numpy(),
        )

    @torch.no_grad()
    def value(self, obs: np.ndarray) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        _, value_t = self.ac(obs_t)
        return value_t.cpu().numpy()

    @torch.no_grad()
    def log_prob(self, obs: np.ndarray, actions: np.ndarray) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        log_prob_t, _, _ = self.ac.evaluate_actions(obs_t, actions_t)
        return log_prob_t.cpu().numpy()

    def update(
        self,
        batch: dict[str, torch.Tensor],
    ) -> dict[str, float]:
        obs = flatten_batch(batch["obs"])
        actions = flatten_batch(batch["actions"])
        returns = flatten_batch(batch["returns"])
        advantages = flatten_batch(batch["advantages"])

        if self.normalize_adv:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        log_probs, entropy, values = self.ac.evaluate_actions(obs, actions)

        policy_loss = -(log_probs * advantages.detach()).mean()
        value_loss = nn.functional.mse_loss(values, returns)
        entropy_loss = entropy.mean()

        total_loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_loss

        self.opt.zero_grad(set_to_none=True)
        total_loss.backward()
        grad_norm = clip_grad(self.ac.parameters(), self.max_grad_norm)
        self.opt.step()

        with torch.no_grad():
            approx_kl = (batch["log_probs"].reshape(-1) - log_probs).mean().item()

        return {
            "loss": float(total_loss.item()),
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(entropy_loss.item()),
            "grad_norm": float(grad_norm),
            "approx_kl": float(approx_kl),
            "avg_advantage": float(advantages.mean().item()),
        }
