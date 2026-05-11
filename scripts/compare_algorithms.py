from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MULTI_SEED_SCRIPT = PROJECT_ROOT / "scripts" / "multi_seed.py"
REPORT_COMPARE_SCRIPT = PROJECT_ROOT / "scripts" / "report_compare.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run REINFORCE/A2C/PPO/Random multi-seed comparison")
    parser.add_argument("--env-id", type=str, default="HalfCheetah-v4")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--total-steps", type=int, default=2_000_000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--log-dir", type=str, default="runs")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--fast-a2c",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable fast A2C preset by default. Use --no-fast-a2c to disable.",
    )
    parser.add_argument(
        "--auto-report",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate comparison report by default. Use --no-auto-report to disable.",
    )
    parser.add_argument("--report-dir", type=str, default="reports")
    parser.add_argument("--report-name-prefix", type=str, default="compare")
    parser.add_argument("--report-metric", type=str, default="avg_return_100")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    algos = ["reinforce", "a2c", "ppo", "random"]
    for algo in algos:
        cmd = [
            sys.executable,
            str(MULTI_SEED_SCRIPT),
            "--algo",
            algo,
            "--env-id",
            args.env_id,
            "--total-steps",
            str(args.total_steps),
            "--num-envs",
            str(args.num_envs),
            "--rollout-steps",
            str(args.rollout_steps),
            "--log-dir",
            args.log_dir,
            "--device",
            args.device,
            "--seeds",
            *[str(s) for s in args.seeds],
        ]
        if args.fast_a2c and algo == "a2c":
            cmd.append("--fast-a2c")
        print(" ".join(cmd))
        subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))

    if args.auto_report:
        report_cmd = [
            sys.executable,
            str(REPORT_COMPARE_SCRIPT),
            "--root",
            args.log_dir,
            "--env-id",
            args.env_id,
            "--algos",
            *algos,
            "--metric",
            args.report_metric,
            "--report-dir",
            args.report_dir,
            "--report-name",
            f"{args.report_name_prefix}_{args.env_id}",
        ]
        print(" ".join(report_cmd))
        subprocess.run(report_cmd, check=True, cwd=str(PROJECT_ROOT))


if __name__ == "__main__":
    main()
