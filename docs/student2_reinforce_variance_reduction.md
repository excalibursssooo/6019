# Student 2: REINFORCE Implementation and Variance Reduction

## 1. Scope and Responsibility

My responsibility was to implement REINFORCE for continuous control and make it stable enough for fair comparison with A2C and PPO under the same training protocol.

The implementation uses REINFORCE with a value baseline, separate actor/critic optimizers, and explicit variance-reduction and stabilization techniques.

## 2. Core Training Logic

The training loop collects vectorized rollouts and updates REINFORCE once per rollout window. The core sequence is:

1. Collect `(obs, action, reward, done, log_prob)` from parallel environments.
2. Compute discounted reward-to-go.
3. Compute advantages with a learned baseline: `A = G - V(s)`.
4. Update actor with policy gradient objective and entropy bonus.
5. Update critic with MSE to reward-to-go targets.
6. Apply gradient clipping to both actor and critic.

Representative training entry snippet:

```python
if args.algo == "reinforce":
	train_metrics = agent.update(
		obs=rollout_obs,
		actions=rollout_actions,
		log_probs_old=rollout_log_probs,
		rewards=rollout_rewards,
		dones=rollout_dones,
	)
```

## 3. Representative Code Blocks

### 3.1 Discounted Return Computation

This is the reward-to-go computation used by REINFORCE. The done mask prevents return leakage across episode boundaries.

```python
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
```

### 3.2 REINFORCE Update with Value Baseline

This update block shows the main variance-reduction path: baseline subtraction, entropy regularization, and gradient clipping.

```python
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
```

### 3.3 Continuous Action Policy (Gaussian + Tanh Squash)

The policy is Gaussian in latent space, then squashed and mapped to action bounds.

```python
def distribution(self, obs: torch.Tensor) -> Normal:
	mu = self.mu_net(obs)
	std = torch.exp(torch.clamp(self.log_std, min=-5.0, max=2.0)).expand_as(mu)
	return Normal(mu, std)

def _raw_to_action(self, raw_action: torch.Tensor) -> torch.Tensor:
	return torch.tanh(raw_action) * self.action_scale + self.action_bias

def _squashed_log_prob(self, dist: Normal, raw_action: torch.Tensor) -> torch.Tensor:
	eps = 1e-6
	tanh_raw = torch.tanh(raw_action)
	log_prob = dist.log_prob(raw_action) - torch.log(self.action_scale * (1.0 - tanh_raw.pow(2)) + eps)
	return log_prob.sum(dim=-1)
```

## 4. Variance Reduction Techniques Used

1. Value baseline (`A = G - V(s)`) to reduce policy gradient variance.
2. Reward-to-go targets instead of full-trajectory scalar return.
3. Entropy bonus to avoid premature policy collapse.
4. Gradient clipping for both actor and critic.
5. Numerically stable continuous-action log-probability with clamped log-std and squash correction.

## 5. Mathematical Formulation

Policy gradient objective with baseline:

$$
\nabla_\theta J(\theta) \approx \mathbb{E}[\nabla_\theta \log \pi_\theta(a_t|s_t) \hat A_t],
\quad \hat A_t = G_t - V_\phi(s_t)
$$

Training losses:

$$
\mathcal{L}_{policy}= -\mathbb{E}[\log\pi_\theta(a_t|s_t)\hat A_t] - \beta\,\mathbb{E}[\mathcal{H}(\pi_\theta(\cdot|s_t))]
$$

$$
\mathcal{L}_{value}=\mathbb{E}[(V_\phi(s_t)-G_t)^2]
$$
