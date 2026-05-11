from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class RunRecord:
    run: str
    best_return: float
    last_return: float
    drawdown: float
    tail_mean_kl: float | None
    tail_mean_clip: float | None


@dataclass
class AlgoBundle:
    algo: str
    curves: pd.DataFrame
    runs: list[RunRecord]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate cross-algorithm comparison report")
    parser.add_argument("--root", type=str, default="runs")
    parser.add_argument("--env-id", type=str, default="HalfCheetah-v4")
    parser.add_argument("--algos", type=str, nargs="+", default=["reinforce", "a2c", "ppo"])
    parser.add_argument("--metric", type=str, default="avg_return_100")
    parser.add_argument("--step-key", type=str, default="global_step")
    parser.add_argument("--run-prefix", type=str, default="seed_")
    parser.add_argument("--run-regex", type=str, default=r"^seed_\d+$")
    parser.add_argument("--tail-ratio", type=float, default=0.1)
    parser.add_argument("--smooth-window", type=int, default=7)
    parser.add_argument("--report-dir", type=str, default="reports")
    parser.add_argument("--report-name", type=str, default="")
    return parser.parse_args()


def style_plots() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.facecolor": "#f7fafc",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#e2e8f0",
            "grid.color": "#e2e8f0",
            "grid.alpha": 0.75,
            "axes.titleweight": "bold",
            "font.size": 11,
            "savefig.facecolor": "#f7fafc",
        }
    )


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < window:
        return values
    return pd.Series(values).rolling(window=window, min_periods=1, center=True).mean().to_numpy()


def load_metrics(path: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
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
    if not rows:
        raise ValueError(f"No valid data rows in {path}")
    return pd.DataFrame(rows)


def detect_step_column(df: pd.DataFrame, preferred: str) -> str:
    if preferred in df.columns:
        return preferred
    if "step" in df.columns:
        return "step"
    raise KeyError(f"Cannot find step column: {preferred} or step")


def to_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def collect_algo_bundle(args: argparse.Namespace, algo: str) -> AlgoBundle | None:
    algo_root = Path(args.root) / args.env_id / algo
    if not algo_root.exists():
        return None

    run_pattern = re.compile(args.run_regex) if args.run_regex else None
    aligned: pd.DataFrame | None = None
    run_records: list[RunRecord] = []

    for run_dir in sorted(algo_root.iterdir()):
        if not run_dir.is_dir():
            continue
        run_name = run_dir.name
        if args.run_prefix and not run_name.startswith(args.run_prefix):
            continue
        if run_pattern is not None and run_pattern.match(run_name) is None:
            continue

        metrics_path = run_dir / "metrics.jsonl"
        if not metrics_path.exists():
            continue

        df = load_metrics(metrics_path)
        if args.metric not in df.columns:
            continue

        step_col = detect_step_column(df, args.step_key)
        use_cols = [step_col, args.metric]
        if "approx_kl" in df.columns:
            use_cols.append("approx_kl")
        if "clip_frac" in df.columns:
            use_cols.append("clip_frac")

        sub = to_numeric(df[use_cols], use_cols).dropna(subset=[step_col, args.metric]).sort_values(step_col)
        if sub.empty:
            continue

        curve = sub[[step_col, args.metric]].rename(columns={step_col: "step", args.metric: run_name})
        aligned = curve if aligned is None else pd.merge(aligned, curve, on="step", how="outer")

        best_return = float(sub[args.metric].max())
        last_return = float(sub[args.metric].iloc[-1])
        k = max(1, int(len(sub) * args.tail_ratio))
        tail = sub.tail(k)

        tail_kl = float(tail["approx_kl"].mean()) if "approx_kl" in tail.columns else None
        tail_clip = float(tail["clip_frac"].mean()) if "clip_frac" in tail.columns else None

        run_records.append(
            RunRecord(
                run=run_name,
                best_return=best_return,
                last_return=last_return,
                drawdown=last_return - best_return,
                tail_mean_kl=tail_kl,
                tail_mean_clip=tail_clip,
            )
        )

    if aligned is None or not run_records:
        return None

    aligned = aligned.sort_values("step").reset_index(drop=True)
    values = aligned.drop(columns=["step"]).to_numpy(dtype=np.float64)
    curves = pd.DataFrame(
        {
            "step": aligned["step"],
            "mean": np.nanmean(values, axis=1),
            "std": np.nanstd(values, axis=1),
            "count": np.sum(~np.isnan(values), axis=1),
        }
    )
    return AlgoBundle(algo=algo, curves=curves, runs=run_records)


def build_algo_summary(bundles: list[AlgoBundle]) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for bundle in bundles:
        run_df = pd.DataFrame([r.__dict__ for r in bundle.runs])
        row: dict[str, float | str] = {
            "algo": bundle.algo,
            "n_runs": float(len(bundle.runs)),
            "final_mean": float(run_df["last_return"].mean()),
            "final_std": float(run_df["last_return"].std(ddof=0)),
            "best_mean": float(run_df["best_return"].mean()),
            "best_std": float(run_df["best_return"].std(ddof=0)),
            "drawdown_mean": float(run_df["drawdown"].mean()),
            "drawdown_std": float(run_df["drawdown"].std(ddof=0)),
        }
        if run_df["tail_mean_kl"].notna().any():
            row["tail_kl_mean"] = float(run_df["tail_mean_kl"].dropna().mean())
        if run_df["tail_mean_clip"].notna().any():
            row["tail_clip_mean"] = float(run_df["tail_mean_clip"].dropna().mean())
        rows.append(row)

    out = pd.DataFrame(rows)
    out["rank_by_final"] = out["final_mean"].rank(ascending=False, method="min").astype(int)
    return out.sort_values("rank_by_final").reset_index(drop=True)


def plot_curves(bundles: list[AlgoBundle], metric: str, out_path: Path, smooth_window: int) -> None:
    palette = {
        "reinforce": "#ef4444",
        "a2c": "#f59e0b",
        "ppo": "#0ea5e9",
        "random": "#64748b",
    }

    fig, ax = plt.subplots(figsize=(12, 6.6))
    for bundle in bundles:
        x = bundle.curves["step"].to_numpy(dtype=np.float64)
        m = smooth(bundle.curves["mean"].to_numpy(dtype=np.float64), smooth_window)
        s = smooth(bundle.curves["std"].to_numpy(dtype=np.float64), smooth_window)
        color = palette.get(bundle.algo, None)
        ax.plot(x, m, linewidth=2.5, label=f"{bundle.algo.upper()} mean", color=color)
        ax.fill_between(x, m - s, m + s, alpha=0.18, color=color)

    ax.set_title("Cross-Algorithm Learning Curve Comparison")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel(metric)
    ax.legend(ncols=3, frameon=True)
    ax.margins(x=0.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_statistics(summary: pd.DataFrame, out_path: Path) -> None:
    x = np.arange(len(summary))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))

    axes[0].bar(x, summary["final_mean"], yerr=summary["final_std"], capsize=5, color="#22c55e", alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(summary["algo"].str.upper())
    axes[0].set_title("Final Return Mean +/- Std")
    axes[0].set_ylabel("Return")

    axes[1].bar(x, summary["drawdown_mean"], yerr=summary["drawdown_std"], capsize=5, color="#6366f1", alpha=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(summary["algo"].str.upper())
    axes[1].set_title("Late-stage Drawdown Mean +/- Std")
    axes[1].set_ylabel("last - best")

    fig.suptitle("Algorithm Performance and Stability", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def markdown_table(df: pd.DataFrame, cols: list[str]) -> str:
    use_cols = [c for c in cols if c in df.columns]
    lines = [
        "| " + " | ".join(use_cols) + " |",
        "| " + " | ".join(["---"] * len(use_cols)) + " |",
    ]
    for _, row in df[use_cols].iterrows():
        vals: list[str] = []
        for c in use_cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append(f"{float(v):.3f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_markdown(report_path: Path, args: argparse.Namespace, summary: pd.DataFrame, bundles: list[AlgoBundle]) -> None:
    top = summary.iloc[0]
    lines = [
        f"# {args.env_id} - Multi-Algorithm Comparison Report",
        "",
        f"- Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Metric: {args.metric}",
        f"- Included algos: {', '.join([b.algo for b in bundles])}",
        "",
        "## Key Findings",
        "",
        f"1. Best algorithm by final mean return: {str(top['algo']).upper()} ({float(top['final_mean']):.2f}).",
        f"2. Comparison uses run filter: prefix={args.run_prefix}, regex={args.run_regex}.",
        "",
        "## Figures",
        "",
        "![Learning Curves](figures/compare_curves.png)",
        "",
        "![Statistics](figures/algo_statistics.png)",
        "",
        "## Summary Table",
        "",
        markdown_table(
            summary,
            cols=[
                "rank_by_final",
                "algo",
                "n_runs",
                "final_mean",
                "final_std",
                "best_mean",
                "drawdown_mean",
                "tail_kl_mean",
                "tail_clip_mean",
            ],
        ),
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    style_plots()

    bundles: list[AlgoBundle] = []
    for algo in args.algos:
        bundle = collect_algo_bundle(args, algo=algo)
        if bundle is not None:
            bundles.append(bundle)

    if len(bundles) < 2:
        raise RuntimeError("Need at least 2 algorithms with valid runs to build comparison report")

    summary = build_algo_summary(bundles)

    report_name = args.report_name or datetime.now().strftime("compare_%Y%m%d_%H%M%S")
    out_root = Path(args.report_dir) / args.env_id / "comparison" / report_name
    fig_dir = out_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_curves(bundles=bundles, metric=args.metric, out_path=fig_dir / "compare_curves.png", smooth_window=args.smooth_window)
    plot_statistics(summary=summary, out_path=fig_dir / "algo_statistics.png")

    summary_path = out_root / "summary.csv"
    summary_path.write_text(summary.to_csv(index=False), encoding="utf-8")

    report_path = out_root / "report.md"
    write_markdown(report_path=report_path, args=args, summary=summary, bundles=bundles)

    print(f"[report-compare] saved markdown: {report_path}")
    print(f"[report-compare] saved summary: {summary_path}")
    print(f"[report-compare] saved figures: {fig_dir}")


if __name__ == "__main__":
    main()
