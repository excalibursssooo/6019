from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Normal

from rl_continuous.utils.nn_utils import orthogonal_init


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_size: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GaussianActor(nn.Module):
    """Gaussian policy for continuous action spaces."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_size: int = 256,
        action_low: torch.Tensor | None = None,
        action_high: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.mu_net = MLP(obs_dim, hidden_size, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

        if action_low is None or action_high is None:
            scale = torch.ones(act_dim, dtype=torch.float32)
            bias = torch.zeros(act_dim, dtype=torch.float32)
        else:
            scale = (action_high - action_low) / 2.0
            bias = (action_high + action_low) / 2.0
        self.register_buffer("action_scale", scale)
        self.register_buffer("action_bias", bias)

        self.apply(lambda m: orthogonal_init(m, gain=nn.init.calculate_gain("tanh")))
        orthogonal_init(self.mu_net.net[-1], gain=0.01)

    def distribution(self, obs: torch.Tensor) -> Normal:
        # obs shape: [batch, obs_dim]
        mu = self.mu_net(obs)
        std = torch.exp(torch.clamp(self.log_std, min=-5.0, max=2.0)).expand_as(mu)
        return Normal(mu, std)

    @staticmethod
    def _atanh(x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (torch.log1p(x) - torch.log1p(-x))

    def _raw_to_action(self, raw_action: torch.Tensor) -> torch.Tensor:
        return torch.tanh(raw_action) * self.action_scale + self.action_bias

    def _action_to_raw(self, action: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        normed = (action - self.action_bias) / (self.action_scale + eps)
        normed = torch.clamp(normed, -1.0 + eps, 1.0 - eps)
        return self._atanh(normed)

    def _squashed_log_prob(self, dist: Normal, raw_action: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        tanh_raw = torch.tanh(raw_action)
        log_prob = dist.log_prob(raw_action) - torch.log(self.action_scale * (1.0 - tanh_raw.pow(2)) + eps)
        return log_prob.sum(dim=-1)

    def sample_action(self, obs: torch.Tensor):
        dist = self.distribution(obs)
        raw_action = dist.rsample()
        action = self._raw_to_action(raw_action)
        log_prob = self._squashed_log_prob(dist, raw_action)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, entropy

    def deterministic_action(self, obs: torch.Tensor) -> torch.Tensor:
        dist = self.distribution(obs)
        return self._raw_to_action(dist.mean)

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        dist = self.distribution(obs)
        raw_action = self._action_to_raw(actions)
        log_prob = self._squashed_log_prob(dist, raw_action)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy


class ValueCritic(nn.Module):
    def __init__(self, obs_dim: int, hidden_size: int = 256) -> None:
        super().__init__()
        self.v_net = MLP(obs_dim, hidden_size, 1)
        self.apply(lambda m: orthogonal_init(m, gain=nn.init.calculate_gain("tanh")))
        orthogonal_init(self.v_net.net[-1], gain=1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # return shape: [batch]
        return self.v_net(obs).squeeze(-1)


class SharedActorCritic(nn.Module):
    """Optional shared backbone for actor and critic."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_size: int = 256,
        action_low: torch.Tensor | None = None,
        action_high: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.mu_head = nn.Linear(hidden_size, act_dim)
        self.v_head = nn.Linear(hidden_size, 1)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

        if action_low is None or action_high is None:
            scale = torch.ones(act_dim, dtype=torch.float32)
            bias = torch.zeros(act_dim, dtype=torch.float32)
        else:
            scale = (action_high - action_low) / 2.0
            bias = (action_high + action_low) / 2.0
        self.register_buffer("action_scale", scale)
        self.register_buffer("action_bias", bias)

        self.apply(lambda m: orthogonal_init(m, gain=nn.init.calculate_gain("tanh")))
        orthogonal_init(self.mu_head, gain=0.01)
        orthogonal_init(self.v_head, gain=1.0)

    def forward(self, obs: torch.Tensor):
        # obs shape: [batch, obs_dim]
        feat = self.backbone(obs)
        mu = self.mu_head(feat)
        value = self.v_head(feat).squeeze(-1)
        std = torch.exp(torch.clamp(self.log_std, min=-5.0, max=2.0)).expand_as(mu)
        dist = Normal(mu, std)
        return dist, value

    @staticmethod
    def _atanh(x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (torch.log1p(x) - torch.log1p(-x))

    def _raw_to_action(self, raw_action: torch.Tensor) -> torch.Tensor:
        return torch.tanh(raw_action) * self.action_scale + self.action_bias

    def _action_to_raw(self, action: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        normed = (action - self.action_bias) / (self.action_scale + eps)
        normed = torch.clamp(normed, -1.0 + eps, 1.0 - eps)
        return self._atanh(normed)

    def _squashed_log_prob(self, dist: Normal, raw_action: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        tanh_raw = torch.tanh(raw_action)
        log_prob = dist.log_prob(raw_action) - torch.log(self.action_scale * (1.0 - tanh_raw.pow(2)) + eps)
        return log_prob.sum(dim=-1)

    def sample_action(self, obs: torch.Tensor):
        dist, value = self.forward(obs)
        raw_action = dist.rsample()
        action = self._raw_to_action(raw_action)
        log_prob = self._squashed_log_prob(dist, raw_action)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, entropy, value

    def deterministic_action(self, obs: torch.Tensor):
        dist, value = self.forward(obs)
        action = self._raw_to_action(dist.mean)
        return action, value

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        dist, value = self.forward(obs)
        raw_action = self._action_to_raw(actions)
        log_prob = self._squashed_log_prob(dist, raw_action)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, value
