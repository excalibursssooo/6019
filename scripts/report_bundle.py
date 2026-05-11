from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MULTI_SEED_REPORT_SCRIPT = PROJECT_ROOT / "scripts" / "generate_report.py"
COMPARE_REPORT_SCRIPT = PROJECT_ROOT / "scripts" / "report_compare.py"
ABLATION_REPORT_SCRIPT = PROJECT_ROOT / "scripts" / "report_ablation.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate all report types and an integration index")
    parser.add_argument("--root", type=str, default="runs")
    parser.add_argument("--env-id", type=str, default="HalfCheetah-v4")
    parser.add_argument("--metric", type=str, default="avg_return_100")
    parser.add_argument("--report-dir", type=str, default="reports")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--skip-multi-seed", action="store_true")
    parser.add_argument("--skip-compare", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    return parser.parse_args()


def run_safe(cmd: list[str]) -> tuple[bool, str]:
    try:
        subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))
        return True, "ok"
    except subprocess.CalledProcessError as exc:
        return False, f"failed ({exc.returncode})"


def write_index(index_path: Path, env_id: str, sections: list[tuple[str, bool, str, str]]) -> None:
    lines = [
        f"# {env_id} - Report Index",
        "",
        f"- Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Report Status",
        "",
        "| Report | Status | Output | Note |",
        "| --- | --- | --- | --- |",
    ]
    for name, ok, output, note in sections:
        status = "ready" if ok else "missing"
        lines.append(f"| {name} | {status} | {output} | {note} |")

    index_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")

    root = Path(args.report_dir) / args.env_id
    root.mkdir(parents=True, exist_ok=True)

    sections: list[tuple[str, bool, str, str]] = []

    if not args.skip_multi_seed:
        report_name = f"multi_seed_{tag}"
        cmd = [
            sys.executable,
            str(MULTI_SEED_REPORT_SCRIPT),
            "--root",
            args.root,
            "--env-id",
            args.env_id,
            "--algo",
            "ppo",
            "--metric",
            args.metric,
            "--run-prefix",
            "seed_",
            "--run-regex",
            r"^seed_\d+$",
            "--report-dir",
            args.report_dir,
            "--report-name",
            report_name,
        ]
        ok, note = run_safe(cmd)
        out = f"{args.report_dir}/{args.env_id}/ppo/{report_name}/report.md"
        sections.append(("PPO multi-seed", ok, out, note))

    if not args.skip_compare:
        report_name = f"comparison_{tag}"
        cmd = [
            sys.executable,
            str(COMPARE_REPORT_SCRIPT),
            "--root",
            args.root,
            "--env-id",
            args.env_id,
            "--metric",
            args.metric,
            "--report-dir",
            args.report_dir,
            "--report-name",
            report_name,
        ]
        ok, note = run_safe(cmd)
        out = f"{args.report_dir}/{args.env_id}/comparison/{report_name}/report.md"
        sections.append(("Algorithm comparison", ok, out, note))

    if not args.skip_ablation:
        report_name = f"ablation_{tag}"
        cmd = [
            sys.executable,
            str(ABLATION_REPORT_SCRIPT),
            "--root",
            args.root,
            "--env-id",
            args.env_id,
            "--metric",
            args.metric,
            "--report-dir",
            args.report_dir,
            "--report-name",
            report_name,
        ]
        ok, note = run_safe(cmd)
        out = f"{args.report_dir}/{args.env_id}/ablation/{report_name}/report.md"
        sections.append(("Ablation", ok, out, note))

    index_path = root / f"index_{tag}.md"
    write_index(index_path=index_path, env_id=args.env_id, sections=sections)
    print(f"[report-bundle] index saved: {index_path}")


if __name__ == "__main__":
    main()
