from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RANDOM_BASELINE_SCRIPT = PROJECT_ROOT / "scripts" / "random_policy_baseline.py"
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "train.py"
REPORT_SCRIPT = PROJECT_ROOT / "scripts" / "generate_report.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-seed experiments")
    parser.add_argument("--algo", type=str, default="ppo", choices=["reinforce", "a2c", "ppo", "random"])
    parser.add_argument("--env-id", type=str, default="HalfCheetah-v4")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--log-dir", type=str, default="runs")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--stable-ppo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable stable PPO preset by default for algo=ppo. Use --no-stable-ppo to disable.",
    )
    parser.add_argument(
        "--fast-a2c",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable fast A2C preset by default for algo=a2c. Use --no-fast-a2c to disable.",
    )
    parser.add_argument("--fresh-runs", action="store_true")
    parser.add_argument("--auto-report", action="store_true")
    parser.add_argument("--report-dir", type=str, default="reports")
    parser.add_argument("--report-name", type=str, default="")
    parser.add_argument("--report-metric", type=str, default="avg_return_100")
    parser.add_argument("--report-run-prefix", type=str, default="seed_")
    parser.add_argument("--report-run-regex", type=str, default=r"^seed_\d+$")
    parser.add_argument("--extra-args", type=str, nargs="*", default=[])
    return parser.parse_args()


def stable_ppo_args() -> list[str]:
    # Conservative settings to reduce late-stage collapse across seeds.
    return [
        "--learning-rate",
        "2e-4",
        "--clip-coef",
        "0.15",
        "--target-kl",
        "0.06",
        "--vf-clip-coef",
        "0.2",
        "--adaptive-kl-lr",
        "--kl-lr-down",
        "0.8",
        "--kl-lr-up",
        "1.01",
        "--min-lr",
        "5e-5",
    ]


def fast_a2c_args() -> list[str]:
    # Practical defaults: faster early growth while keeping training stable.
    return [
        "--learning-rate",
        "7e-4",
        "--entropy-coef",
        "0.005",
        "--value-coef",
        "0.3",
        "--anneal-lr",
    ]


def run_one_seed(args: argparse.Namespace, seed: int) -> None:
    run_name = f"seed_{seed}"
    entry_script = RANDOM_BASELINE_SCRIPT if args.algo == "random" else TRAIN_SCRIPT
    cmd = [
        sys.executable,
        "-u",
        str(entry_script),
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
        "--log-interval",
        str(args.log_interval),
        "--log-dir",
        args.log_dir,
        "--run-name",
        run_name,
        "--device",
        args.device,
    ]
    if args.algo != "random":
        cmd.extend(["--algo", args.algo, "--normalize-adv"])
    if args.stable_ppo and args.algo == "ppo":
        cmd.extend(stable_ppo_args())
    if args.fast_a2c and args.algo == "a2c":
        cmd.extend(fast_a2c_args())
    if args.fresh_runs:
        cmd.append("--reset-log-dir")
    cmd.extend(args.extra_args)

    print(f"[multi-seed] running seed={seed}", flush=True)
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))


def generate_report(args: argparse.Namespace) -> None:
    cmd = [
        sys.executable,
        "-u",
        str(REPORT_SCRIPT),
        "--root",
        args.log_dir,
        "--env-id",
        args.env_id,
        "--algo",
        args.algo,
        "--metric",
        args.report_metric,
        "--report-dir",
        args.report_dir,
        "--run-prefix",
        args.report_run_prefix,
        "--run-regex",
        args.report_run_regex,
    ]
    if args.report_name:
        cmd.extend(["--report-name", args.report_name])

    print("[multi-seed] generating report", flush=True)
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))


def main() -> None:
    args = parse_args()
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        run_one_seed(args, seed)

    if args.auto_report:
        generate_report(args)


if __name__ == "__main__":
    main()
