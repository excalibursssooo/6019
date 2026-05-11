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
class AblationRow:
    study: str
    value: float
    run: str
    best_return: float
    last_return: float
    drawdown: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate ablation report for clip, lambda, and entropy sweeps")
    parser.add_argument("--root", type=str, default="runs")
    parser.add_argument("--env-id", type=str, default="HalfCheetah-v4")
    parser.add_argument("--algo", type=str, default="ppo")
    parser.add_argument("--metric", type=str, default="avg_return_100")
    parser.add_argument("--step-key", type=str, default="global_step")
    parser.add_argument("--tail-ratio", type=float, default=0.1)
    parser.add_argument("--report-dir", type=str, default="reports")
    parser.add_argument("--report-name", type=str, default="")
    parser.add_argument("--clip-prefix", type=str, default="ablate_clip_")
    parser.add_argument("--lambda-prefix", type=str, default="ablate_lambda_")
    parser.add_argument("--entropy-prefix", type=str, default="ablate_entropy_")
    return parser.parse_args()


def style_plots() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.facecolor": "#f8fafc",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#e2e8f0",
            "grid.color": "#e2e8f0",
            "grid.alpha": 0.75,
            "axes.titleweight": "bold",
            "font.size": 11,
            "savefig.facecolor": "#f8fafc",
        }
    )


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


def parse_ablation_name(name: str) -> tuple[str, float, int] | None:
    m_clip = re.match(r"^ablate_clip_([0-9]*\.?[0-9]+)_seed_(\d+)$", name)
    if m_clip is not None:
        return "clip", float(m_clip.group(1)), int(m_clip.group(2))

    m_lam = re.match(r"^ablate_lambda_([0-9]*\.?[0-9]+)_seed_(\d+)$", name)
    if m_lam is not None:
        return "lambda", float(m_lam.group(1)), int(m_lam.group(2))

    m_entropy = re.match(r"^ablate_entropy_([0-9]*\.?[0-9]+)_seed_(\d+)$", name)
    if m_entropy is not None:
        return "entropy", float(m_entropy.group(1)), int(m_entropy.group(2))

    return None


def collect_rows(args: argparse.Namespace) -> pd.DataFrame:
    algo_root = Path(args.root) / args.env_id / args.algo
    if not algo_root.exists():
        raise FileNotFoundError(f"Run directory not found: {algo_root}")

    rows: list[AblationRow] = []
    for run_dir in sorted(algo_root.iterdir()):
        if not run_dir.is_dir():
            continue

        parsed = parse_ablation_name(run_dir.name)
        if parsed is None:
            continue
        study, value, _seed = parsed

        metrics_path = run_dir / "metrics.jsonl"
        if not metrics_path.exists():
            continue

        df = load_metrics(metrics_path)
        if args.metric not in df.columns:
            continue
        step_col = detect_step_column(df, args.step_key)

        use_cols = [step_col, args.metric]
        numeric_df = df[use_cols].copy()
        for col in use_cols:
            numeric_df[col] = pd.to_numeric(numeric_df[col], errors="coerce")
        numeric_df = numeric_df.dropna(subset=[step_col, args.metric]).sort_values(step_col)
        if numeric_df.empty:
            continue

        best_return = float(numeric_df[args.metric].max())
        last_return = float(numeric_df[args.metric].iloc[-1])
        rows.append(
            AblationRow(
                study=study,
                value=value,
                run=run_dir.name,
                best_return=best_return,
                last_return=last_return,
                drawdown=last_return - best_return,
            )
        )

    if not rows:
        raise RuntimeError("No ablation runs found. Please run ablation first.")

    return pd.DataFrame([r.__dict__ for r in rows])


def summarize(df: pd.DataFrame, study: str) -> pd.DataFrame:
    sub = df[df["study"] == study].copy()
    if sub.empty:
        return pd.DataFrame()

    grouped = (
        sub.groupby("value")
        .agg(
            n_runs=("run", "count"),
            final_mean=("last_return", "mean"),
            final_std=("last_return", lambda x: float(np.std(x, ddof=0))),
            best_mean=("best_return", "mean"),
            best_std=("best_return", lambda x: float(np.std(x, ddof=0))),
            drawdown_mean=("drawdown", "mean"),
        )
        .reset_index()
        .sort_values("value")
    )
    grouped["rank_by_final"] = grouped["final_mean"].rank(ascending=False, method="min").astype(int)
    return grouped


def plot_sweep(summary: pd.DataFrame, x_label: str, color: str, out_path: Path, title: str) -> None:
    if summary.empty:
        return

    x = summary["value"].to_numpy(dtype=np.float64)
    final_mean = summary["final_mean"].to_numpy(dtype=np.float64)
    final_std = summary["final_std"].to_numpy(dtype=np.float64)
    best_mean = summary["best_mean"].to_numpy(dtype=np.float64)

    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    ax.plot(x, final_mean, marker="o", linewidth=2.5, color=color, label="Final mean")
    ax.fill_between(x, final_mean - final_std, final_mean + final_std, alpha=0.2, color=color, label="Final +/- std")
    ax.plot(x, best_mean, marker="s", linewidth=1.8, linestyle="--", color="#0f172a", label="Best mean")
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Return")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_top_configs(
    clip_summary: pd.DataFrame,
    lambda_summary: pd.DataFrame,
    entropy_summary: pd.DataFrame,
    out_path: Path,
) -> None:
    rows: list[tuple[str, float]] = []
    for _, r in clip_summary.iterrows():
        rows.append((f"clip={r['value']}", float(r["final_mean"])))
    for _, r in lambda_summary.iterrows():
        rows.append((f"lambda={r['value']}", float(r["final_mean"])))
    for _, r in entropy_summary.iterrows():
        rows.append((f"entropy={r['value']}", float(r["final_mean"])))

    if not rows:
        return

    rank_df = pd.DataFrame(rows, columns=["config", "final_mean"]).sort_values("final_mean", ascending=False).head(8)

    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    y = np.arange(len(rank_df))
    ax.barh(y, rank_df["final_mean"], color="#2563eb", alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(rank_df["config"])
    ax.invert_yaxis()
    ax.set_xlabel("Final Mean Return")
    ax.set_title("Top Ablation Configurations")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def markdown_table(df: pd.DataFrame, cols: list[str]) -> str:
    if df.empty:
        return "No data"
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


def write_report(
    path: Path,
    args: argparse.Namespace,
    clip_summary: pd.DataFrame,
    lambda_summary: pd.DataFrame,
    entropy_summary: pd.DataFrame,
) -> None:
    best_clip = clip_summary.sort_values("final_mean", ascending=False).iloc[0] if not clip_summary.empty else None
    best_lambda = lambda_summary.sort_values("final_mean", ascending=False).iloc[0] if not lambda_summary.empty else None
    best_entropy = entropy_summary.sort_values("final_mean", ascending=False).iloc[0] if not entropy_summary.empty else None

    lines = [
        f"# {args.env_id} - PPO Ablation Report",
        "",
        f"- Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Metric: {args.metric}",
        "",
        "## Key Findings",
        "",
    ]
    if best_clip is not None:
        lines.append(f"1. Best clip_coef: {float(best_clip['value']):.3f} (final mean {float(best_clip['final_mean']):.2f}).")
    if best_lambda is not None:
        lines.append(f"2. Best gae_lambda: {float(best_lambda['value']):.3f} (final mean {float(best_lambda['final_mean']):.2f}).")
    if best_entropy is not None:
        lines.append(
            f"3. Best entropy_coef: {float(best_entropy['value']):.3f} "
            f"(final mean {float(best_entropy['final_mean']):.2f})."
        )

    lines.extend(
        [
            "",
            "## Figures",
            "",
            "![Clip Sweep](figures/clip_sweep.png)",
            "",
            "![Lambda Sweep](figures/lambda_sweep.png)",
            "",
            "![Entropy Sweep](figures/entropy_sweep.png)",
            "",
            "![Top Configs](figures/top_configs.png)",
            "",
            "## Clip Summary",
            "",
            markdown_table(
                clip_summary,
                cols=["rank_by_final", "value", "n_runs", "final_mean", "final_std", "best_mean", "drawdown_mean"],
            ),
            "",
            "## Lambda Summary",
            "",
            markdown_table(
                lambda_summary,
                cols=["rank_by_final", "value", "n_runs", "final_mean", "final_std", "best_mean", "drawdown_mean"],
            ),
            "",
            "## Entropy Summary",
            "",
            markdown_table(
                entropy_summary,
                cols=["rank_by_final", "value", "n_runs", "final_mean", "final_std", "best_mean", "drawdown_mean"],
            ),
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    style_plots()

    raw_df = collect_rows(args)
    clip_summary = summarize(raw_df, study="clip")
    lambda_summary = summarize(raw_df, study="lambda")
    entropy_summary = summarize(raw_df, study="entropy")

    report_name = args.report_name or datetime.now().strftime("ablation_%Y%m%d_%H%M%S")
    out_root = Path(args.report_dir) / args.env_id / "ablation" / report_name
    fig_dir = out_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_sweep(
        summary=clip_summary,
        x_label="clip_coef",
        color="#f97316",
        out_path=fig_dir / "clip_sweep.png",
        title="clip_coef Sensitivity",
    )
    plot_sweep(
        summary=lambda_summary,
        x_label="gae_lambda",
        color="#0ea5e9",
        out_path=fig_dir / "lambda_sweep.png",
        title="gae_lambda Sensitivity",
    )
    plot_sweep(
        summary=entropy_summary,
        x_label="entropy_coef",
        color="#16a34a",
        out_path=fig_dir / "entropy_sweep.png",
        title="entropy_coef Sensitivity",
    )
    plot_top_configs(
        clip_summary=clip_summary,
        lambda_summary=lambda_summary,
        entropy_summary=entropy_summary,
        out_path=fig_dir / "top_configs.png",
    )

    (out_root / "raw_runs.csv").write_text(raw_df.to_csv(index=False), encoding="utf-8")
    (out_root / "clip_summary.csv").write_text(clip_summary.to_csv(index=False), encoding="utf-8")
    (out_root / "lambda_summary.csv").write_text(lambda_summary.to_csv(index=False), encoding="utf-8")
    (out_root / "entropy_summary.csv").write_text(entropy_summary.to_csv(index=False), encoding="utf-8")

    report_path = out_root / "report.md"
    write_report(
        report_path,
        args=args,
        clip_summary=clip_summary,
        lambda_summary=lambda_summary,
        entropy_summary=entropy_summary,
    )

    print(f"[report-ablation] saved markdown: {report_path}")
    print(f"[report-ablation] saved figures: {fig_dir}")


if __name__ == "__main__":
    main()
