from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-pick best checkpoint and record before/after comparison videos"
    )
    parser.add_argument("--algo", type=str, default="ppo", choices=["reinforce", "a2c", "ppo"])
    parser.add_argument("--env-id", type=str, default="HalfCheetah-v5")
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--log-dir", type=str, default="runs")
    parser.add_argument("--metric", type=str, default="avg_return_100")
    parser.add_argument("--before-mode", type=str, default="earliest", choices=["earliest", "worst"])
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument(
        "--slow-mo",
        type=float,
        default=1.0,
        help="Playback slowdown factor passed to record_video (>=1.0).",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--camera-name", type=str, default="")
    parser.add_argument("--camera-id", type=int, default=-1)
    parser.add_argument("--output-dir", type=str, default="videos")
    return parser.parse_args()


def load_metrics(metrics_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def parse_step_from_name(path: Path, algo: str) -> int | None:
    m = re.match(rf"{re.escape(algo)}_step_(\d+)\.pt$", path.name)
    if m is None:
        return None
    return int(m.group(1))


def get_checkpoint_index(ckpt_dir: Path, algo: str) -> dict[int, Path]:
    mapping: dict[int, Path] = {}
    for p in ckpt_dir.glob(f"{algo}_step_*.pt"):
        step = parse_step_from_name(p, algo)
        if step is None:
            continue
        mapping[step] = p
    return mapping


def select_metric_row(rows: list[dict[str, Any]], metric: str, mode: str) -> dict[str, Any]:
    valid: list[dict[str, Any]] = []
    for row in rows:
        value = row.get(metric)
        step = row.get("global_step")
        if isinstance(value, (int, float)) and isinstance(step, (int, float)):
            valid.append(row)

    if not valid:
        raise ValueError(f"No valid rows for metric={metric}")

    if mode == "best":
        return max(valid, key=lambda x: float(x[metric]))
    return min(valid, key=lambda x: float(x[metric]))


def nearest_step(target_step: int, available_steps: list[int]) -> int:
    if not available_steps:
        raise ValueError("No available checkpoints")
    return min(available_steps, key=lambda s: (abs(s - target_step), s))


def build_record_command(
    record_script: Path,
    algo: str,
    env_id: str,
    checkpoint: Path,
    output: Path,
    episodes: int,
    max_steps: int,
    fps: int,
    slow_mo: float,
    width: int,
    height: int,
    seed: int,
    hidden_size: int,
    device: str,
    stochastic: bool,
    camera_name: str,
    camera_id: int,
) -> list[str]:
    cmd = [
        sys.executable,
        str(record_script),
        "--algo",
        algo,
        "--env-id",
        env_id,
        "--checkpoint",
        str(checkpoint),
        "--output",
        str(output),
        "--episodes",
        str(episodes),
        "--max-steps",
        str(max_steps),
        "--fps",
        str(fps),
        "--slow-mo",
        str(slow_mo),
        "--width",
        str(width),
        "--height",
        str(height),
        "--seed",
        str(seed),
        "--hidden-size",
        str(hidden_size),
        "--device",
        device,
    ]
    if stochastic:
        cmd.append("--stochastic")
    if camera_name:
        cmd.extend(["--camera-name", camera_name])
    elif camera_id >= 0:
        cmd.extend(["--camera-id", str(camera_id)])
    return cmd


def main() -> None:
    args = parse_args()

    run_dir = Path(args.log_dir) / args.env_id / args.algo / args.run_name
    metrics_path = run_dir / "metrics.jsonl"
    ckpt_dir = run_dir / "checkpoints"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics not found: {metrics_path}")
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint dir not found: {ckpt_dir}")

    ckpt_by_step = get_checkpoint_index(ckpt_dir, args.algo)
    if not ckpt_by_step:
        raise FileNotFoundError(f"No step checkpoints found in {ckpt_dir}")
    available_steps = sorted(ckpt_by_step.keys())

    rows = load_metrics(metrics_path)
    best_row = select_metric_row(rows, metric=args.metric, mode="best")
    before_mode = "worst" if args.before_mode == "worst" else "best"
    before_row = select_metric_row(rows, metric=args.metric, mode=before_mode)

    best_target_step = int(float(best_row["global_step"]))
    best_step = nearest_step(best_target_step, available_steps)

    if args.before_mode == "earliest":
        before_step = available_steps[0]
    else:
        before_target_step = int(float(before_row["global_step"]))
        before_step = nearest_step(before_target_step, available_steps)

    if before_step == best_step and len(available_steps) > 1:
        before_step = available_steps[0]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    before_video = output_dir / f"{args.env_id}_{args.algo}_{args.run_name}_before_step_{before_step}.mp4"
    after_video = output_dir / f"{args.env_id}_{args.algo}_{args.run_name}_after_step_{best_step}.mp4"

    record_script = PROJECT_ROOT / "scripts" / "record_video.py"

    before_cmd = build_record_command(
        record_script=record_script,
        algo=args.algo,
        env_id=args.env_id,
        checkpoint=ckpt_by_step[before_step],
        output=before_video,
        episodes=args.episodes,
        max_steps=args.max_steps,
        fps=args.fps,
        slow_mo=args.slow_mo,
        width=args.width,
        height=args.height,
        seed=args.seed,
        hidden_size=args.hidden_size,
        device=args.device,
        stochastic=args.stochastic,
        camera_name=args.camera_name,
        camera_id=args.camera_id,
    )
    after_cmd = build_record_command(
        record_script=record_script,
        algo=args.algo,
        env_id=args.env_id,
        checkpoint=ckpt_by_step[best_step],
        output=after_video,
        episodes=args.episodes,
        max_steps=args.max_steps,
        fps=args.fps,
        slow_mo=args.slow_mo,
        width=args.width,
        height=args.height,
        seed=args.seed,
        hidden_size=args.hidden_size,
        device=args.device,
        stochastic=args.stochastic,
        camera_name=args.camera_name,
        camera_id=args.camera_id,
    )

    print("[compare] before checkpoint:", ckpt_by_step[before_step])
    print("[compare] after checkpoint:", ckpt_by_step[best_step])
    print("[compare] before video:", before_video)
    print("[compare] after video:", after_video)

    try:
        subprocess.run(before_cmd, check=True, cwd=str(PROJECT_ROOT))
        subprocess.run(after_cmd, check=True, cwd=str(PROJECT_ROOT))
    except subprocess.CalledProcessError as exc:
        cmd = " ".join(exc.cmd)
        raise RuntimeError(
            "Video recording failed while executing: "
            f"{cmd}. "
            "Please verify ffmpeg backend availability (imageio-ffmpeg) and output path suffix (.mp4)."
        ) from exc

    summary = {
        "env_id": args.env_id,
        "algo": args.algo,
        "run_name": args.run_name,
        "metric": args.metric,
        "before_mode": args.before_mode,
        "before_step": before_step,
        "best_step": best_step,
        "before_checkpoint": str(ckpt_by_step[before_step]),
        "after_checkpoint": str(ckpt_by_step[best_step]),
        "before_video": str(before_video),
        "after_video": str(after_video),
        "best_metric_value": float(best_row[args.metric]),
        "best_metric_step": int(float(best_row["global_step"])),
    }
    summary_path = output_dir / f"{args.env_id}_{args.algo}_{args.run_name}_compare_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[compare] summary:", summary_path)


if __name__ == "__main__":
    main()
