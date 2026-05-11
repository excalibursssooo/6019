from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "train.py"
REPORT_SCRIPT = PROJECT_ROOT / "scripts" / "report_ablation.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ablations for PPO (clip, lambda, entropy)")
    parser.add_argument("--env-id", type=str, default="HalfCheetah-v4")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--clip-values", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    parser.add_argument("--lambda-values", type=float, nargs="+", default=[0.90, 0.95, 0.98])
    parser.add_argument("--entropy-values", type=float, nargs="+", default=[0.0, 0.005, 0.01])
    parser.add_argument("--total-steps", type=int, default=2_000_000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--log-dir", type=str, default="runs_ablation")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--auto-report", action="store_true")
    parser.add_argument("--report-dir", type=str, default="reports")
    parser.add_argument("--report-name-prefix", type=str, default="ablation")
    parser.add_argument("--report-metric", type=str, default="avg_return_100")
    parser.add_argument(
        "--studies",
        type=str,
        nargs="+",
        choices=["clip", "lambda", "entropy"],
        default=["clip", "lambda", "entropy"],
        help="Select which ablation studies to run.",
    )
    return parser.parse_args()


def run_cmd(cmd: list[str]) -> None:
    print(" ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))


def run_clip_ablation(args: argparse.Namespace) -> None:
    for eps in args.clip_values:
        for seed in args.seeds:
            run_name = f"ablate_clip_{eps}_seed_{seed}"
            cmd = [
                sys.executable,
                str(TRAIN_SCRIPT),
                "--algo",
                "ppo",
                "--env-id",
                args.env_id,
                "--seed",
                str(seed),
                "--total-steps",
                str(args.total_steps),
                "--num-envs",
                str(args.num_envs),
                "--rollout-steps",
                str(args.rollout_steps),
                "--clip-coef",
                str(eps),
                "--log-dir",
                args.log_dir,
                "--run-name",
                run_name,
                "--device",
                args.device,
                "--normalize-adv",
            ]
            run_cmd(cmd)


def run_lambda_ablation(args: argparse.Namespace) -> None:
    for lam in args.lambda_values:
        for seed in args.seeds:
            run_name = f"ablate_lambda_{lam}_seed_{seed}"
            cmd = [
                sys.executable,
                str(TRAIN_SCRIPT),
                "--algo",
                "ppo",
                "--env-id",
                args.env_id,
                "--seed",
                str(seed),
                "--total-steps",
                str(args.total_steps),
                "--num-envs",
                str(args.num_envs),
                "--rollout-steps",
                str(args.rollout_steps),
                "--gae-lambda",
                str(lam),
                "--log-dir",
                args.log_dir,
                "--run-name",
                run_name,
                "--device",
                args.device,
                "--normalize-adv",
            ]
            run_cmd(cmd)


def run_entropy_ablation(args: argparse.Namespace) -> None:
    for ent in args.entropy_values:
        for seed in args.seeds:
            run_name = f"ablate_entropy_{ent}_seed_{seed}"
            cmd = [
                sys.executable,
                str(TRAIN_SCRIPT),
                "--algo",
                "ppo",
                "--env-id",
                args.env_id,
                "--seed",
                str(seed),
                "--total-steps",
                str(args.total_steps),
                "--num-envs",
                str(args.num_envs),
                "--rollout-steps",
                str(args.rollout_steps),
                "--entropy-coef",
                str(ent),
                "--log-dir",
                args.log_dir,
                "--run-name",
                run_name,
                "--device",
                args.device,
                "--normalize-adv",
            ]
            run_cmd(cmd)


def generate_report(args: argparse.Namespace, report_name: str) -> None:
    cmd = [
        sys.executable,
        str(REPORT_SCRIPT),
        "--root",
        args.log_dir,
        "--env-id",
        args.env_id,
        "--algo",
        "ppo",
        "--metric",
        args.report_metric,
        "--report-dir",
        args.report_dir,
        "--report-name",
        report_name,
    ]
    run_cmd(cmd)


def main() -> None:
    args = parse_args()
    if "clip" in args.studies:
        run_clip_ablation(args)
    if "lambda" in args.studies:
        run_lambda_ablation(args)
    if "entropy" in args.studies:
        run_entropy_ablation(args)
    if args.auto_report:
        generate_report(args, report_name=f"{args.report_name_prefix}_{args.env_id}")


if __name__ == "__main__":
    main()
