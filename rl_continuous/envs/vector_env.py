from __future__ import annotations

from collections.abc import Callable

import gymnasium as gym
import numpy as np

from rl_continuous.utils.running_stats import RunningMeanStd


class VecObsNormWrapper:
    """Normalize vectorized observations with running statistics."""

    def __init__(self, vec_env: gym.vector.VectorEnv, clip_obs: float = 10.0) -> None:
        self.vec_env = vec_env
        self.clip_obs = clip_obs
        obs_shape = self.vec_env.single_observation_space.shape
        assert obs_shape is not None
        self.obs_rms = RunningMeanStd(shape=obs_shape)
        self.training = True

    @property
    def num_envs(self) -> int:
        return self.vec_env.num_envs

    @property
    def single_observation_space(self):
        return self.vec_env.single_observation_space

    @property
    def single_action_space(self):
        return self.vec_env.single_action_space

    def train(self) -> None:
        self.training = True

    def eval(self) -> None:
        self.training = False

    def _normalize(self, obs: np.ndarray) -> np.ndarray:
        obs_norm = (obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + 1e-8)
        return np.clip(obs_norm, -self.clip_obs, self.clip_obs).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.vec_env.reset(**kwargs)
        if self.training:
            self.obs_rms.update(obs)
        return self._normalize(obs), info

    def step(self, actions: np.ndarray):
        obs, rewards, terminated, truncated, infos = self.vec_env.step(actions)
        if self.training:
            self.obs_rms.update(obs)
        return self._normalize(obs), rewards, terminated, truncated, infos

    def close(self) -> None:
        self.vec_env.close()


def _make_env(env_id: str, seed: int, idx: int) -> Callable[[], gym.Env]:
    def thunk() -> gym.Env:
        env = gym.make(env_id)
        env.reset(seed=seed + idx)
        env.action_space.seed(seed + idx)
        env.observation_space.seed(seed + idx)
        return env

    return thunk


def make_vector_env(
    env_id: str,
    num_envs: int,
    seed: int,
    normalize_obs: bool = True,
    async_mode: bool = False,
):
    env_fns = [_make_env(env_id, seed, i) for i in range(num_envs)]
    vec_cls = gym.vector.AsyncVectorEnv if async_mode else gym.vector.SyncVectorEnv
    vec_env = vec_cls(env_fns)
    if normalize_obs:
        return VecObsNormWrapper(vec_env)
    return vec_env
