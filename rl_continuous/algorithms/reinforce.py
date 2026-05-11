from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.optim import Adam

from rl_continuous.models.actor_critic import GaussianActor, ValueCritic
from rl_continuous.utils.nn_utils import clip_grad


class ReinforceAgent:
    """REINFORCE with value baseline."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_size: int,
        action_low: np.ndarray,
        action_high: np.ndarray,
        actor_lr: float,
        critic_lr: float,
        gamma: float,
        entropy_coef: float,
        max_grad_norm: float,
        device: torch.device,
    ) -> None:
        self.device = device
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm

        action_low_t = torch.as_tensor(action_low, dtype=torch.float32)
        action_high_t = torch.as_tensor(action_high, dtype=torch.float32)
        self.actor = GaussianActor(
            obs_dim,
            act_dim,
            hidden_size,
            action_low=action_low_t,
            action_high=action_high_t,
        ).to(device)
        self.critic = ValueCritic(obs_dim, hidden_size).to(device)

        self.actor_opt = Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_opt = Adam(self.critic.parameters(), lr=critic_lr)

    @torch.no_grad()
    def act(self, obs: np.ndarray):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        action_t, log_prob_t, entropy_t = self.actor.sample_action(obs_t)
        value_t = self.critic(obs_t)
        return (
            action_t.cpu().numpy(),
            log_prob_t.cpu().numpy(),
            entropy_t.cpu().numpy(),
            value_t.cpu().numpy(),
        )

    @staticmethod
    def _discounted_returns(rewards: np.ndarray, dones: np.ndarray, gamma: float) -> np.ndarray:
        # rewards, dones: [T, N]
        t_steps, num_envs = rewards.shape
        returns = np.zeros((t_steps, num_envs), dtype=np.float32)
        running = np.zeros(num_envs, dtype=np.float32)
        for t in reversed(range(t_steps)):
            running = rewards[t] + gamma * running * (1.0 - dones[t])
            returns[t] = running
        return returns

    @torch.no_grad()
    def log_prob(self, obs: np.ndarray, actions: np.ndarray) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        log_prob_t, _ = self.actor.evaluate_actions(obs_t, actions_t)
        return log_prob_t.cpu().numpy()

    def update(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        log_probs_old: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
    ) -> dict[str, float]:
        returns_np = self._discounted_returns(rewards, dones, self.gamma)

        obs_t = torch.as_tensor(obs.reshape(-1, obs.shape[-1]), dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions.reshape(-1, actions.shape[-1]), dtype=torch.float32, device=self.device)
        returns_t = torch.as_tensor(returns_np.reshape(-1), dtype=torch.float32, device=self.device)

        values_t = self.critic(obs_t)
        advantages_t = returns_t - values_t.detach()

        new_log_probs_t, entropy_t = self.actor.evaluate_actions(obs_t, actions_t)
        policy_loss = -(new_log_probs_t * advantages_t).mean() - self.entropy_coef * entropy_t.mean()

        value_loss = nn.functional.mse_loss(values_t, returns_t)

        self.actor_opt.zero_grad(set_to_none=True)
        policy_loss.backward()
        actor_grad_norm = clip_grad(self.actor.parameters(), self.max_grad_norm)
        self.actor_opt.step()

        self.critic_opt.zero_grad(set_to_none=True)
        value_loss.backward()
        critic_grad_norm = clip_grad(self.critic.parameters(), self.max_grad_norm)
        self.critic_opt.step()

        with torch.no_grad():
            approx_kl = (log_probs_old.reshape(-1) - new_log_probs_t.cpu().numpy()).mean()

        return {
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(entropy_t.mean().item()),
            "actor_grad_norm": float(actor_grad_norm),
            "critic_grad_norm": float(critic_grad_norm),
            "approx_kl": float(approx_kl),
            "avg_return_target": float(returns_t.mean().item()),
        }
