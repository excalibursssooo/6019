from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.optim import Adam

from rl_continuous.algorithms.common import flatten_batch
from rl_continuous.models.actor_critic import SharedActorCritic
from rl_continuous.utils.nn_utils import clip_grad


class PPOAgent:
    """PPO with clipped surrogate objective and GAE."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_size: int,
        action_low: np.ndarray,
        action_high: np.ndarray,
        learning_rate: float,
        clip_coef: float,
        update_epochs: int,
        minibatch_size: int,
        value_coef: float,
        entropy_coef: float,
        max_grad_norm: float,
        target_kl: float,
        normalize_adv: bool,
        vf_clip_coef: float,
        adaptive_kl_lr: bool,
        kl_lr_down: float,
        kl_lr_up: float,
        min_learning_rate: float,
        device: torch.device,
    ) -> None:
        self.device = device
        self.clip_coef = clip_coef
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl
        self.normalize_adv = normalize_adv
        self.vf_clip_coef = vf_clip_coef
        self.adaptive_kl_lr = adaptive_kl_lr
        self.kl_lr_down = kl_lr_down
        self.kl_lr_up = kl_lr_up
        self.min_learning_rate = min_learning_rate
        self.initial_learning_rate = learning_rate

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

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        obs = flatten_batch(batch["obs"])
        actions = flatten_batch(batch["actions"])
        old_log_probs = flatten_batch(batch["log_probs"])
        old_values = flatten_batch(batch["values"])
        returns = flatten_batch(batch["returns"])
        advantages = flatten_batch(batch["advantages"])

        if self.normalize_adv:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_size = obs.shape[0]
        batch_inds = np.arange(total_size)

        approx_kl_value = 0.0
        clip_frac_value = 0.0
        loss_value = 0.0
        pg_loss_value = 0.0
        v_loss_value = 0.0
        entropy_value = 0.0
        grad_norm_value = 0.0

        for _ in range(self.update_epochs):
            np.random.shuffle(batch_inds)
            for start in range(0, total_size, self.minibatch_size):
                end = start + self.minibatch_size
                mb_inds = batch_inds[start:end]

                mb_obs = obs[mb_inds]
                mb_actions = actions[mb_inds]
                mb_old_log_probs = old_log_probs[mb_inds]
                mb_old_values = old_values[mb_inds]
                mb_returns = returns[mb_inds]
                mb_advantages = advantages[mb_inds]

                new_log_probs, entropy, values = self.ac.evaluate_actions(mb_obs, mb_actions)
                log_ratio = new_log_probs - mb_old_log_probs
                ratio = torch.exp(log_ratio)

                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(
                    ratio,
                    1.0 - self.clip_coef,
                    1.0 + self.clip_coef,
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                if self.vf_clip_coef > 0.0:
                    value_pred_clipped = mb_old_values + torch.clamp(
                        values - mb_old_values,
                        -self.vf_clip_coef,
                        self.vf_clip_coef,
                    )
                    value_losses = (values - mb_returns).pow(2)
                    value_losses_clipped = (value_pred_clipped - mb_returns).pow(2)
                    value_loss = 0.5 * torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = 0.5 * (values - mb_returns).pow(2).mean()
                entropy_loss = entropy.mean()

                loss = pg_loss + self.value_coef * value_loss - self.entropy_coef * entropy_loss

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = clip_grad(self.ac.parameters(), self.max_grad_norm)
                self.opt.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > self.clip_coef).float().mean()

                approx_kl_value = float(approx_kl.item())
                clip_frac_value = float(clip_frac.item())
                loss_value = float(loss.item())
                pg_loss_value = float(pg_loss.item())
                v_loss_value = float(value_loss.item())
                entropy_value = float(entropy_loss.item())
                grad_norm_value = float(grad_norm)

                if self.target_kl > 0.0 and approx_kl_value > (1.5 * self.target_kl):
                    break

            if self.target_kl > 0.0 and approx_kl_value > (1.5 * self.target_kl):
                break

        current_lr = float(self.opt.param_groups[0]["lr"])
        if self.adaptive_kl_lr and self.target_kl > 0.0:
            if approx_kl_value > (1.5 * self.target_kl):
                current_lr = max(self.min_learning_rate, current_lr * self.kl_lr_down)
            elif approx_kl_value < (0.5 * self.target_kl):
                current_lr = min(self.initial_learning_rate, current_lr * self.kl_lr_up)

            for group in self.opt.param_groups:
                group["lr"] = current_lr

        return {
            "loss": loss_value,
            "policy_loss": pg_loss_value,
            "value_loss": v_loss_value,
            "entropy": entropy_value,
            "grad_norm": grad_norm_value,
            "approx_kl": approx_kl_value,
            "clip_frac": clip_frac_value,
            "actor_lr": current_lr,
            "avg_advantage": float(advantages.mean().item()),
        }
