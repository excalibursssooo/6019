from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot learning curves with std shading")
    parser.add_argument("--root", type=str, default="runs")
    parser.add_argument("--env-id", type=str, default="HalfCheetah-v4")
    parser.add_argument("--algo", type=str, default="ppo")
    parser.add_argument("--metric", type=str, default="avg_return_100")
    parser.add_argument("--output", type=str, default="figures/learning_curve.png")
    parser.add_argument("--run-prefix", type=str, default="seed_")
    return parser.parse_args()


def load_metrics(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    root = Path(args.root) / args.env_id / args.algo
    if not root.exists():
        raise FileNotFoundError(f"Run directory not found: {root}")

    run_dfs: list[pd.DataFrame] = []
    for run_dir in sorted(root.iterdir()):
        if not run_dir.is_dir() or not run_dir.name.startswith(args.run_prefix):
            continue
        metrics_file = run_dir / "metrics.jsonl"
        if not metrics_file.exists():
            continue
        df = load_metrics(metrics_file)
        if args.metric not in df.columns:
            continue
        run_dfs.append(df[["step", args.metric]].rename(columns={args.metric: run_dir.name}))

    if not run_dfs:
        raise RuntimeError("No valid run metrics found")

    merged = run_dfs[0]
    for df in run_dfs[1:]:
        merged = pd.merge(merged, df, on="step", how="inner")

    values = merged.drop(columns=["step"]).values
    x = merged["step"].values
    mean = values.mean(axis=1)
    std = values.std(axis=1)

    plt.figure(figsize=(8, 5))
    plt.plot(x, mean, label=f"{args.algo} mean")
    plt.fill_between(x, mean - std, mean + std, alpha=0.25, label="±1 std")
    plt.xlabel("Environment Steps")
    plt.ylabel(args.metric)
    plt.title(f"{args.env_id} - {args.algo} ({args.metric})")
    plt.legend()
    plt.grid(alpha=0.3)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print(f"Saved figure to {out}")


if __name__ == "__main__":
    main()
