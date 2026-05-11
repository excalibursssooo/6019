from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import gymnasium as gym
from gymnasium.spaces import Box
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl_continuous.models.actor_critic import GaussianActor, SharedActorCritic
from rl_continuous.utils.seeding import set_global_seed


def open_mp4_writer(output_path: Path, fps: int) -> Any:
    """Open an MP4 writer with an explicit FFMPEG backend.

    Forcing the backend prevents imageio from selecting an incompatible plugin
    (for example TIFF) that does not accept video arguments such as fps.
    """
    try:
        return imageio.get_writer(
            str(output_path),
            format="FFMPEG",
            mode="I",
            fps=fps,
            codec="libx264",
            macro_block_size=1,
            ffmpeg_params=["-pix_fmt", "yuv420p"],
        )
    except Exception as exc:  # pragma: no cover - backend availability depends on runtime
        raise RuntimeError(
            "Failed to initialize MP4 writer with FFMPEG backend. "
            "Please ensure imageio-ffmpeg is installed in the active environment."
        ) from exc


class FrozenObsNormalizer:
    def __init__(self, mean: np.ndarray, var: np.ndarray, clip_obs: float = 10.0) -> None:
        self.mean = mean.astype(np.float32)
        self.var = var.astype(np.float32)
        self.clip_obs = clip_obs

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        norm = (obs - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(norm, -self.clip_obs, self.clip_obs).astype(np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record MuJoCo policy rollout to MP4 with reward overlay")
    parser.add_argument("--algo", type=str, default="ppo", choices=["reinforce", "a2c", "ppo"])
    parser.add_argument("--env-id", type=str, default="HalfCheetah-v5")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, default="videos/halfcheetah_demo.mp4")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument(
        "--slow-mo",
        type=float,
        default=1.0,
        help="Playback slowdown factor (>=1.0). Example: 2.0 means ~2x slower.",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--camera-name", type=str, default="")
    parser.add_argument("--camera-id", type=int, default=-1)
    return parser.parse_args()


def make_env(args: argparse.Namespace) -> gym.Env:
    kwargs: dict[str, Any] = {"render_mode": "rgb_array"}
    if args.width > 0:
        kwargs["width"] = args.width
    if args.height > 0:
        kwargs["height"] = args.height
    if args.camera_name:
        kwargs["camera_name"] = args.camera_name
    elif args.camera_id >= 0:
        kwargs["camera_id"] = args.camera_id

    try:
        return gym.make(args.env_id, **kwargs)
    except TypeError:
        # Fallback for envs that do not expose width/height/camera kwargs.
        return gym.make(args.env_id, render_mode="rgb_array")


def build_model(
    algo: str,
    obs_dim: int,
    act_dim: int,
    hidden_size: int,
    action_low: np.ndarray,
    action_high: np.ndarray,
    device: torch.device,
) -> torch.nn.Module:
    action_low_t = torch.as_tensor(action_low, dtype=torch.float32)
    action_high_t = torch.as_tensor(action_high, dtype=torch.float32)

    if algo == "reinforce":
        model = GaussianActor(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_size=hidden_size,
            action_low=action_low_t,
            action_high=action_high_t,
        )
    else:
        model = SharedActorCritic(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_size=hidden_size,
            action_low=action_low_t,
            action_high=action_high_t,
        )

    return model.to(device)


def unpack_checkpoint(ckpt_obj: Any, algo: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    # New format: payload with model_state + optional obs_norm.
    if isinstance(ckpt_obj, dict) and "model_state" in ckpt_obj:
        model_state = ckpt_obj["model_state"]
        obs_norm = ckpt_obj.get("obs_norm")
        return model_state, obs_norm

    # Legacy format from earlier versions.
    if isinstance(ckpt_obj, dict) and ("ac" in ckpt_obj or "actor" in ckpt_obj or "critic" in ckpt_obj):
        return ckpt_obj, None

    # Very old format: direct state_dict for shared actor-critic.
    if isinstance(ckpt_obj, dict):
        if algo in {"ppo", "a2c"}:
            return {"ac": ckpt_obj}, None
        return {"actor": ckpt_obj}, None

    raise ValueError("Unsupported checkpoint format")


def load_weights(model: torch.nn.Module, algo: str, model_state: dict[str, Any]) -> None:
    if algo == "reinforce":
        if not isinstance(model, GaussianActor):
            raise TypeError("Expected GaussianActor for REINFORCE")
        actor_sd = model_state.get("actor")
        if actor_sd is None:
            raise KeyError("REINFORCE checkpoint missing actor weights")
        model.load_state_dict(actor_sd)
        return

    if not isinstance(model, SharedActorCritic):
        raise TypeError("Expected SharedActorCritic for A2C/PPO")

    ac_sd = model_state.get("ac")
    if ac_sd is None:
        # Some old checkpoints directly stored actor-critic keys.
        ac_sd = model_state
    model.load_state_dict(ac_sd)


def select_action(
    model: torch.nn.Module,
    algo: str,
    obs: np.ndarray,
    device: torch.device,
    stochastic: bool,
) -> np.ndarray:
    obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=device)

    with torch.no_grad():
        if algo == "reinforce":
            assert isinstance(model, GaussianActor)
            if stochastic:
                action_t, _, _ = model.sample_action(obs_t)
            else:
                action_t = model.deterministic_action(obs_t)
        else:
            assert isinstance(model, SharedActorCritic)
            if stochastic:
                action_t, _, _, _ = model.sample_action(obs_t)
            else:
                action_t, _ = model.deterministic_action(obs_t)

    return action_t.squeeze(0).cpu().numpy().astype(np.float32)


def overlay_frame(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    x = 16
    y = 16
    line_h = 22
    for idx, text in enumerate(lines):
        ty = y + idx * line_h
        draw.text((x + 1, ty + 1), text, fill=(0, 0, 0), font=font)
        draw.text((x, ty), text, fill=(255, 255, 255), font=font)

    return np.asarray(image)


def main() -> None:
    args = parse_args()
    if args.slow_mo < 1.0:
        raise ValueError("--slow-mo must be >= 1.0")
    set_global_seed(args.seed)

    device = torch.device(args.device)
    env = make_env(args)

    obs_shape = env.observation_space.shape
    act_shape = env.action_space.shape
    if obs_shape is None or act_shape is None:
        raise ValueError("Environment shape cannot be None")

    obs_dim = obs_shape[0]
    act_dim = act_shape[0]
    if not isinstance(env.action_space, Box):
        raise TypeError("Only continuous Box action spaces are supported")
    model = build_model(
        algo=args.algo,
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_size=args.hidden_size,
        action_low=env.action_space.low.astype(np.float32),
        action_high=env.action_space.high.astype(np.float32),
        device=device,
    )

    ckpt = torch.load(args.checkpoint, map_location=device)
    if isinstance(ckpt, dict):
        ckpt_env_id = ckpt.get("env_id")
        if isinstance(ckpt_env_id, str) and ckpt_env_id != args.env_id:
            print(
                f"warning: checkpoint env_id={ckpt_env_id} but current env_id={args.env_id}. "
                "This may reduce performance in playback."
            )
    model_state, obs_norm_state = unpack_checkpoint(ckpt, args.algo)
    load_weights(model, args.algo, model_state)
    model.eval()

    obs_norm = None
    if isinstance(obs_norm_state, dict) and "mean" in obs_norm_state and "var" in obs_norm_state:
        obs_norm = FrozenObsNormalizer(
            mean=np.asarray(obs_norm_state["mean"], dtype=np.float32),
            var=np.asarray(obs_norm_state["var"], dtype=np.float32),
        )

    output_path = Path(args.output)
    if output_path.suffix.lower() != ".mp4":
        output_path = output_path.with_suffix(".mp4")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    returns: list[float] = []
    with open_mp4_writer(output_path=output_path, fps=args.fps) as writer:
        writer_obj: Any = writer
        frame_repeat_accumulator = 0.0
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + ep)
            episode_return = 0.0

            for step in range(1, args.max_steps + 1):
                policy_obs = obs.astype(np.float32)
                if obs_norm is not None:
                    policy_obs = obs_norm.normalize(policy_obs)

                action = select_action(
                    model=model,
                    algo=args.algo,
                    obs=policy_obs,
                    device=device,
                    stochastic=args.stochastic,
                )

                obs, reward, terminated, truncated, _ = env.step(action)
                episode_return += float(reward)

                render_out = env.render()
                if render_out is None:
                    continue
                if isinstance(render_out, list):
                    if not render_out:
                        continue
                    frame = np.asarray(render_out[-1], dtype=np.uint8)
                else:
                    frame = np.asarray(render_out, dtype=np.uint8)

                frame = overlay_frame(
                    frame,
                    [
                        f"Env: {args.env_id}",
                        f"Algo: {args.algo.upper()}",
                        f"Episode: {ep + 1}/{args.episodes}",
                        f"Step: {step}",
                        f"Reward (cumulative): {episode_return:.2f}",
                    ],
                )
                # Slow motion is implemented by repeating each rendered frame.
                frame_repeat_accumulator += args.slow_mo
                repeat_count = int(frame_repeat_accumulator)
                frame_repeat_accumulator -= repeat_count
                if repeat_count < 1:
                    repeat_count = 1
                for _ in range(repeat_count):
                    writer_obj.append_data(frame)

                if terminated or truncated:
                    break

            returns.append(episode_return)
            print(f"episode={ep + 1}/{args.episodes} return={episode_return:.2f}")

    env.close()

    mean_return = float(np.mean(returns)) if returns else 0.0
    print(f"saved={output_path}")
    print(f"episodes={len(returns)} mean_return={mean_return:.2f}")


if __name__ == "__main__":
    main()
