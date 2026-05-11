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
class RunData:
    name: str
    df: pd.DataFrame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate experiment report with figures and summary tables")
    parser.add_argument("--root", type=str, default="runs")
    parser.add_argument("--env-id", type=str, default="HalfCheetah-v4")
    parser.add_argument("--algo", type=str, default="ppo")
    parser.add_argument("--metric", type=str, default="avg_return_100")
    parser.add_argument("--step-key", type=str, default="global_step")
    parser.add_argument("--run-prefix", type=str, default="seed_")
    parser.add_argument("--run-regex", type=str, default=r"^seed_\d+$")
    parser.add_argument("--tail-ratio", type=float, default=0.1)
    parser.add_argument("--smooth-window", type=int, default=7)
    parser.add_argument("--report-dir", type=str, default="reports")
    parser.add_argument("--report-name", type=str, default="")
    parser.add_argument("--title", type=str, default="")
    return parser.parse_args()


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
        raise ValueError(f"No valid rows in {path}")
    return pd.DataFrame(rows)


def detect_step_column(df: pd.DataFrame, preferred: str) -> str:
    if preferred in df.columns:
        return preferred
    if "step" in df.columns:
        return "step"
    raise KeyError(f"Cannot find step column. looked for: {preferred}, step")


def collect_runs(base_dir: Path, run_prefix: str, run_regex: str) -> list[RunData]:
    pattern = re.compile(run_regex) if run_regex else None
    runs: list[RunData] = []
    for run_dir in sorted(base_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        run_name = run_dir.name
        if run_prefix and not run_name.startswith(run_prefix):
            continue
        if pattern is not None and pattern.match(run_name) is None:
            continue
        metrics_path = run_dir / "metrics.jsonl"
        if not metrics_path.exists():
            continue
        try:
            df = load_metrics(metrics_path)
        except ValueError:
            continue
        runs.append(RunData(name=run_name, df=df))
    return runs


def to_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def align_metric(runs: list[RunData], metric: str, step_key: str) -> pd.DataFrame:
    merged: pd.DataFrame | None = None
    for run in runs:
        step_col = detect_step_column(run.df, step_key)
        sub = to_numeric(run.df[[step_col, metric]], [step_col, metric]).dropna()
        sub = sub.rename(columns={step_col: "step", metric: run.name})
        sub = sub.sort_values("step")
        merged = sub if merged is None else pd.merge(merged, sub, on="step", how="outer")
    if merged is None:
        raise RuntimeError("No run data available for metric alignment")
    return merged.sort_values("step").reset_index(drop=True)


def aggregate_with_std(aligned: pd.DataFrame) -> pd.DataFrame:
    values = aligned.drop(columns=["step"]).to_numpy(dtype=np.float64)
    out = pd.DataFrame({"step": aligned["step"]})
    out["mean"] = np.nanmean(values, axis=1)
    out["std"] = np.nanstd(values, axis=1)
    out["count"] = np.sum(~np.isnan(values), axis=1)
    return out


def aligned_column(runs: list[RunData], column: str, step_key: str) -> pd.DataFrame | None:
    columns: list[pd.DataFrame] = []
    for run in runs:
        if column not in run.df.columns:
            continue
        step_col = detect_step_column(run.df, step_key)
        sub = to_numeric(run.df[[step_col, column]], [step_col, column]).dropna()
        sub = sub.rename(columns={step_col: "step", column: run.name}).sort_values("step")
        columns.append(sub)
    if not columns:
        return None
    merged = columns[0]
    for df in columns[1:]:
        merged = pd.merge(merged, df, on="step", how="outer")
    return merged.sort_values("step").reset_index(drop=True)


def smooth(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(y) < window:
        return y
    return pd.Series(y).rolling(window=window, min_periods=1, center=True).mean().to_numpy()


def style_plots() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.facecolor": "#f8fafc",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#e2e8f0",
            "axes.labelcolor": "#0f172a",
            "axes.titleweight": "bold",
            "grid.color": "#e2e8f0",
            "grid.alpha": 0.7,
            "font.size": 11,
            "savefig.facecolor": "#f8fafc",
        }
    )


def plot_learning_curve(
    agg: pd.DataFrame,
    metric: str,
    title: str,
    out_path: Path,
    smooth_window: int,
) -> None:
    x = agg["step"].to_numpy(dtype=np.float64)
    mean = agg["mean"].to_numpy(dtype=np.float64)
    std = agg["std"].to_numpy(dtype=np.float64)

    mean_s = smooth(mean, smooth_window)
    upper_s = smooth(mean + std, smooth_window)
    lower_s = smooth(mean - std, smooth_window)

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(x, mean_s, color="#0f766e", linewidth=2.8, label="Mean")
    ax.fill_between(x, lower_s, upper_s, color="#14b8a6", alpha=0.22, label="±1 Std")
    ax.set_title(title)
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel(metric)
    ax.legend(frameon=True)
    ax.margins(x=0.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def build_run_summary(
    runs: list[RunData],
    metric: str,
    step_key: str,
    tail_ratio: float,
) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for run in runs:
        step_col = detect_step_column(run.df, step_key)
        needed = [step_col, metric]
        optional = ["approx_kl", "clip_frac", "value_loss", "actor_lr"]
        existing = needed + [c for c in optional if c in run.df.columns]
        df = to_numeric(run.df[existing], existing).dropna(subset=[step_col, metric])
        df = df.sort_values(step_col).reset_index(drop=True)
        if df.empty:
            continue

        k = max(1, int(len(df) * tail_ratio))
        tail_df = df.tail(k)
        best_idx = int(df[metric].idxmax())

        best_return = float(df.loc[best_idx, metric])
        best_step = float(df.loc[best_idx, step_col])
        last_return = float(df.iloc[-1][metric])
        last_step = float(df.iloc[-1][step_col])

        row: dict[str, float | str] = {
            "run": run.name,
            "best_return": best_return,
            "best_step": best_step,
            "last_return": last_return,
            "last_step": last_step,
            "drawdown": last_return - best_return,
            "tail_mean_return": float(tail_df[metric].mean()),
        }
        if "approx_kl" in tail_df.columns:
            row["tail_mean_kl"] = float(tail_df["approx_kl"].mean())
        if "clip_frac" in tail_df.columns:
            row["tail_mean_clip_frac"] = float(tail_df["clip_frac"].mean())
        if "value_loss" in tail_df.columns:
            row["tail_mean_value_loss"] = float(tail_df["value_loss"].mean())
        if "actor_lr" in tail_df.columns:
            row["tail_mean_actor_lr"] = float(tail_df["actor_lr"].mean())
        rows.append(row)

    if not rows:
        raise RuntimeError("No valid summary rows")

    out = pd.DataFrame(rows).sort_values("run").reset_index(drop=True)
    out["rank_by_last"] = out["last_return"].rank(ascending=False, method="min").astype(int)
    return out.sort_values("rank_by_last").reset_index(drop=True)


def plot_seed_performance(summary: pd.DataFrame, out_path: Path) -> None:
    ordered = summary.sort_values("last_return", ascending=False).reset_index(drop=True)
    x = np.arange(len(ordered))

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x - 0.18, ordered["best_return"], width=0.36, color="#22c55e", label="Best")
    ax.bar(x + 0.18, ordered["last_return"], width=0.36, color="#3b82f6", label="Last")
    ax.set_xticks(x)
    ax.set_xticklabels(ordered["run"], rotation=20)
    ax.set_ylabel("Return")
    ax.set_title("Per-run Best vs Final Return")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_stability(runs: list[RunData], step_key: str, out_path: Path, smooth_window: int) -> None:
    kl_aligned = aligned_column(runs, "approx_kl", step_key)
    clip_aligned = aligned_column(runs, "clip_frac", step_key)

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    if kl_aligned is not None:
        kl_agg = aggregate_with_std(kl_aligned)
        x = kl_agg["step"].to_numpy(dtype=np.float64)
        m = smooth(kl_agg["mean"].to_numpy(dtype=np.float64), smooth_window)
        s = smooth(kl_agg["std"].to_numpy(dtype=np.float64), smooth_window)
        axes[0].plot(x, m, color="#ef4444", linewidth=2.2)
        axes[0].fill_between(x, m - s, m + s, color="#f87171", alpha=0.2)
        axes[0].axhline(0.15, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.8, label="KL=0.15")
        axes[0].set_ylabel("approx_kl")
        axes[0].legend(loc="upper right")
    else:
        axes[0].text(0.5, 0.5, "No approx_kl available", transform=axes[0].transAxes, ha="center", va="center")

    if clip_aligned is not None:
        clip_agg = aggregate_with_std(clip_aligned)
        x = clip_agg["step"].to_numpy(dtype=np.float64)
        m = smooth(clip_agg["mean"].to_numpy(dtype=np.float64), smooth_window)
        s = smooth(clip_agg["std"].to_numpy(dtype=np.float64), smooth_window)
        axes[1].plot(x, m, color="#7c3aed", linewidth=2.2)
        axes[1].fill_between(x, m - s, m + s, color="#a78bfa", alpha=0.2)
        axes[1].axhline(0.60, color="#6d28d9", linestyle="--", linewidth=1.0, alpha=0.8, label="clip=0.60")
        axes[1].set_ylabel("clip_frac")
        axes[1].set_xlabel("Environment Steps")
        axes[1].legend(loc="upper right")
    else:
        axes[1].text(0.5, 0.5, "No clip_frac available", transform=axes[1].transAxes, ha="center", va="center")
        axes[1].set_xlabel("Environment Steps")

    axes[0].set_title("Stability Indicators")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def markdown_table(df: pd.DataFrame, columns: list[str], float_cols: set[str]) -> str:
    headers = [col for col in columns if col in df.columns]
    if not headers:
        return ""

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df[headers].iterrows():
        vals: list[str] = []
        for h in headers:
            v = row[h]
            if h in float_cols and isinstance(v, (float, np.floating)):
                vals.append(f"{float(v):.3f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_markdown_report(
    out_path: Path,
    title: str,
    args: argparse.Namespace,
    summary: pd.DataFrame,
    agg_metric: pd.DataFrame,
) -> None:
    best_row = summary.sort_values("best_return", ascending=False).iloc[0]
    final_row = summary.sort_values("last_return", ascending=False).iloc[0]
    worst_drawdown = summary.sort_values("drawdown").iloc[0]

    intro = [
        f"# {title}",
        "",
        f"- Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Env: {args.env_id}",
        f"- Algo: {args.algo}",
        f"- Metric: {args.metric}",
        f"- Runs: {len(summary)}",
        f"- Run filter: prefix={args.run_prefix}, regex={args.run_regex}",
        "",
        "## Key Findings",
        "",
        f"1. Best single-run peak: {best_row['run']} ({float(best_row['best_return']):.2f}).",
        f"2. Best final performance: {final_row['run']} ({float(final_row['last_return']):.2f}).",
        f"3. Largest late-stage drawdown: {worst_drawdown['run']} ({float(worst_drawdown['drawdown']):.2f}).",
        f"4. Group tail mean return (across steps): {float(agg_metric['mean'].tail(max(1, int(len(agg_metric) * args.tail_ratio))).mean()):.2f}.",
        "",
        "## Figures",
        "",
        "![Learning Curve](figures/learning_curve.png)",
        "",
        "![Seed Performance](figures/seed_performance.png)",
        "",
        "![Stability Indicators](figures/stability_indicators.png)",
        "",
        "## Per-run Summary",
        "",
    ]

    table_cols = [
        "rank_by_last",
        "run",
        "best_return",
        "last_return",
        "drawdown",
        "tail_mean_return",
        "tail_mean_kl",
        "tail_mean_clip_frac",
    ]
    table = markdown_table(
        summary,
        columns=table_cols,
        float_cols={
            "best_return",
            "last_return",
            "drawdown",
            "tail_mean_return",
            "tail_mean_kl",
            "tail_mean_clip_frac",
        },
    )

    out_path.write_text("\n".join(intro) + table + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    style_plots()

    base_dir = Path(args.root) / args.env_id / args.algo
    if not base_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {base_dir}")

    runs = collect_runs(base_dir, run_prefix=args.run_prefix, run_regex=args.run_regex)
    if not runs:
        raise RuntimeError("No runs matched the provided filter")

    aligned = align_metric(runs=runs, metric=args.metric, step_key=args.step_key)
    agg_metric = aggregate_with_std(aligned)
    summary = build_run_summary(runs=runs, metric=args.metric, step_key=args.step_key, tail_ratio=args.tail_ratio)

    report_name = args.report_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.report_dir) / args.env_id / args.algo / report_name
    fig_dir = out_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_title = args.title or f"{args.env_id} - {args.algo.upper()} ({args.metric})"
    plot_learning_curve(
        agg=agg_metric,
        metric=args.metric,
        title=plot_title,
        out_path=fig_dir / "learning_curve.png",
        smooth_window=args.smooth_window,
    )
    plot_seed_performance(summary=summary, out_path=fig_dir / "seed_performance.png")
    plot_stability(
        runs=runs,
        step_key=args.step_key,
        out_path=fig_dir / "stability_indicators.png",
        smooth_window=args.smooth_window,
    )

    summary_csv = out_root / "summary.csv"
    summary_json = out_root / "summary.json"
    report_md = out_root / "report.md"

    summary.to_csv(summary_csv, index=False)
    summary_json.write_text(summary.to_json(orient="records", indent=2), encoding="utf-8")
    write_markdown_report(report_md, title=plot_title, args=args, summary=summary, agg_metric=agg_metric)

    print(f"[report] saved markdown: {report_md}")
    print(f"[report] saved summary csv: {summary_csv}")
    print(f"[report] saved figures: {fig_dir}")


if __name__ == "__main__":
    main()
